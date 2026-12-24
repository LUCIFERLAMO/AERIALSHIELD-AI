"""Phase 6: Multi-layered defensive mechanisms against adversarial evasion,
telemetry spoofing, and training-data poisoning.

Implements:
1. Input validation & RF physics consistency checks
2. Robust physics-invariant & log-compressed feature engineering
3. Adversarial training (RF, XGBoost, and Autoencoder)
4. Poisoning sanitization (OOF label-agreement & Mahalanobis outlier filtering)
5. Ensemble safeguard + confidence/uncertainty escalation
6. Model drift & score-shift monitoring (PSI / KS statistics)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.special import erfc
from scipy.stats import ks_2samp
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

from src.adversarial_security.attacks import (
    REPLAY_ATTACKS,
    SPOOFABLE_FEATURES,
    AdversarialSecurityEvaluator,
    add_backdoor_trigger,
    flip_abnormal_labels,
    implant_backdoor,
    query_evasion,
    replay_telemetry,
    spoof_telemetry,
)
from src.anomaly_detection.detector import AnomalyDetectionSuite, AutoencoderDetector
from src.config import MODELS_DIR, RESULTS_DIR, SPEED_OF_LIGHT_MPS, ensure_project_dirs, set_global_seed
from src.datasets.balancing import oversample_minority
from src.datasets.dataset_generator import TELEMETRY_FEATURES, WirelessDatasetGenerator

# The shield is adversarially trained on this spoof strength only; stronger spoofs are unseen.
TRAINING_SPOOF_STRENGTH = 0.65
# A scenario where at least this share of detected anomalies slips past the shield is a failure
FAILURE_EVASION_RATE = 0.20
EVALUATED_SPOOF_STRENGTHS = (0.75, 0.85, 0.95, 1.0)

ROBUST_EXTRA_FEATURES: List[str] = [
    "excess_path_loss_db",
    "ber_sinr_mismatch",
    "log1p_evm",
    "log1p_llr_mean",
    "snr_sinr_ratio_proxy",
]


def _expected_ber_from_sinr(sinr_db: np.ndarray, bits_per_sym: np.ndarray) -> np.ndarray:
    """Approximate AWGN Gray M-QAM BER from SINR_dB for physics consistency checks."""
    sinr_lin = np.power(10.0, np.clip(sinr_db, -30.0, 50.0) / 10.0)
    k = np.maximum(bits_per_sym, 2.0)
    m_order = np.power(2.0, k)
    ebno_lin = sinr_lin / k
    arg = np.sqrt(np.clip((3.0 * k * ebno_lin) / (2.0 * np.maximum(m_order - 1.0, 1.0)), 0.0, 100.0))
    sqrt_m = np.sqrt(m_order)
    ber = (4.0 / k) * (1.0 - 1.0 / sqrt_m) * (0.5 * erfc(arg))
    return np.clip(ber, 0.0, 0.5)


def engineer_robust_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute robust, log-compressed, and physics-invariant features."""
    out = df.copy()
    out["excess_path_loss_db"] = (
        out["tx_power_dbm"] + out["tx_gain_dbi"] + out["rx_gain_dbi"] - out["fspl_db"] - out["rx_power_dbm"]
    )
    expected_ber = _expected_ber_from_sinr(
        out["sinr_db"].to_numpy(dtype=np.float64),
        out["num_bits_per_symbol"].to_numpy(dtype=np.float64),
    )
    out["ber_sinr_mismatch"] = np.abs(out["ber"].to_numpy(dtype=np.float64) - expected_ber)
    out["log1p_evm"] = np.log1p(np.clip(out["evm_pct"].to_numpy(dtype=np.float64), 0.0, None))
    out["log1p_llr_mean"] = np.log1p(np.clip(out["llr_mean_abs"].to_numpy(dtype=np.float64), 0.0, None))
    out["snr_sinr_ratio_proxy"] = np.clip(out["snr_db"] - out["sinr_db"], -10.0, 100.0)
    return out


def validate_physical_inputs(df: pd.DataFrame) -> Tuple[np.ndarray, List[List[str]]]:
    """Check each sample against hard wireless & RF propagation invariants.

    Returns:
        violation_flags: Boolean array (True if physical inconsistency detected).
        reasons: List of human-readable violation strings per sample.
    """
    n = len(df)
    flags = np.zeros(n, dtype=bool)
    reasons: List[List[str]] = [[] for _ in range(n)]

    ber = df["ber"].to_numpy(dtype=np.float64)
    ser = df["ser"].to_numpy(dtype=np.float64)
    rssi = df["rssi_dbm"].to_numpy(dtype=np.float64)
    rx_p = df["rx_power_dbm"].to_numpy(dtype=np.float64)
    snr = df["snr_db"].to_numpy(dtype=np.float64)
    sinr = df["sinr_db"].to_numpy(dtype=np.float64)
    dist = np.maximum(df["distance_m"].to_numpy(dtype=np.float64), 1.0)
    freq_hz = np.maximum(df["carrier_freq_ghz"].to_numpy(dtype=np.float64), 0.1) * 1e9
    fspl = df["fspl_db"].to_numpy(dtype=np.float64)
    expected_fspl = 20.0 * np.log10((4.0 * np.pi * dist * freq_hz) / SPEED_OF_LIGHT_MPS)
    k = df["num_bits_per_symbol"].to_numpy(dtype=np.float64)
    expected_ber = _expected_ber_from_sinr(sinr, k)

    for i in range(n):
        if ber[i] < 0.0 or ber[i] > 0.55 or ser[i] < 0.0 or ser[i] > 1.0:
            flags[i] = True
            reasons[i].append("BER/SER out of physical bounds")
        if rssi[i] < rx_p[i] - 1.5:
            flags[i] = True
            reasons[i].append("RSSI < desired Rx power (impossible wideband energy)")
        if sinr[i] > snr[i] + 0.5:
            flags[i] = True
            reasons[i].append("SINR > thermal SNR")
        if abs(fspl[i] - expected_fspl[i]) > 2.5:
            flags[i] = True
            reasons[i].append("FSPL inconsistent with distance & frequency")
        if (sinr[i] > 20.0 and ber[i] > 0.15) or (sinr[i] < -5.0 and ber[i] < 0.05):
            flags[i] = True
            reasons[i].append("BER/SINR physical contradiction (possible spoofing)")
        elif abs(ber[i] - expected_ber[i]) > 0.25 and sinr[i] > 0.0:
            flags[i] = True
            reasons[i].append("BER/SINR mismatch (possible telemetry spoofing)")

    return flags, reasons


def sanitize_poisoned_training_data(
    x_train: np.ndarray,
    y_train: np.ndarray,
    k_neighbors: int = 9,
    min_agree_ratio: float = 0.65,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Mitigate label-flipping and trigger poisoning via k-NN label consensus + class-conditional outlier filter."""
    scaler = RobustScaler()
    x_s = scaler.fit_transform(x_train)

    # 1. k-NN neighborhood consensus: drop points whose label disagrees with majority of k neighbors
    nn_model = NearestNeighbors(n_neighbors=min(k_neighbors + 1, len(x_s)))
    nn_model.fit(x_s)
    _, indices = nn_model.kneighbors(x_s)
    neighbor_indices = indices[:, 1:]
    neighbor_labels = y_train[neighbor_indices]
    agree_ratio = np.mean(neighbor_labels == y_train[:, None], axis=1)

    # 2. Class-conditional outlier check (catches backdoor triggers injected into target class 0)
    keep_mask = agree_ratio >= min_agree_ratio
    for cls_val in (0, 1):
        cls_mask = y_train == cls_val
        if np.sum(cls_mask) > 20:
            cls_pts = x_s[cls_mask]
            med = np.median(cls_pts, axis=0)
            dists = np.linalg.norm(cls_pts - med, axis=1)
            cutoff = np.percentile(dists, 96.0)
            cls_indices = np.where(cls_mask)[0]
            keep_mask[cls_indices[dists > cutoff]] = False

    if np.sum(keep_mask) < max(50, int(0.45 * len(y_train))):
        keep_mask = agree_ratio >= 0.50

    removed = int(np.sum(~keep_mask))
    return x_train[keep_mask], y_train[keep_mask], removed


@dataclass
class DefensiveEvaluationResult:
    """Before-vs-after defense metrics against clean and adversarial scenarios."""

    scenario: str
    target_attack: str
    baseline_f1: float
    defended_f1: float
    baseline_recall: float
    defended_recall: float
    baseline_evasion_rate: float
    defended_evasion_rate: float
    baseline_fpr: float
    defended_fpr: float
    physics_flag_rate_on_attacked: float
    validation_flagged_rate: float
    low_confidence_escalated_rate: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ModelDriftMonitor:
    """Monitors incoming feature distributions & anomaly score drift using PSI and KS tests."""

    def __init__(self, x_reference: np.ndarray, baseline_scores: np.ndarray, feature_names: List[str]) -> None:
        self.x_reference = x_reference
        self.baseline_scores = baseline_scores
        self.feature_names = feature_names

    @staticmethod
    def _compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
        quantiles = np.linspace(0, 100, bins + 1)
        edges = np.unique(np.percentile(expected, quantiles))
        if len(edges) < 3:
            return 0.0
        exp_hist, _ = np.histogram(expected, bins=edges)
        act_hist, _ = np.histogram(actual, bins=edges)
        exp_pct = np.clip(exp_hist / max(1, len(expected)), 1e-4, 1.0)
        act_pct = np.clip(act_hist / max(1, len(actual)), 1e-4, 1.0)
        return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))

    def check_drift(self, x_incoming: np.ndarray, incoming_scores: np.ndarray) -> Dict[str, Any]:
        """Compute per-feature PSI/KS drift and overall alert status."""
        psi_map: Dict[str, float] = {}
        ks_pvals: Dict[str, float] = {}
        drifted_features: List[str] = []

        for idx, name in enumerate(self.feature_names):
            psi = self._compute_psi(self.x_reference[:, idx], x_incoming[:, idx])
            _, pval = ks_2samp(self.x_reference[:, idx], x_incoming[:, idx])
            psi_map[name] = round(psi, 4)
            ks_pvals[name] = round(float(pval), 6)
            if psi > 0.25:
                drifted_features.append(name)

        score_psi = self._compute_psi(self.baseline_scores, incoming_scores)
        return {
            "score_psi": round(score_psi, 4),
            "max_feature_psi": round(max(psi_map.values()) if psi_map else 0.0, 4),
            "drifted_features": drifted_features,
            "drift_alert": bool(score_psi > 0.25 or len(drifted_features) >= 3),
            "feature_psi": psi_map,
        }


class DefensiveShield:
    """Hardened ensemble + adversarial training + input validation + confidence safeguard."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.feature_columns: List[str] = list(TELEMETRY_FEATURES) + ROBUST_EXTRA_FEATURES
        self.scaler = RobustScaler()
        self.rf_hardened: Optional[RandomForestClassifier] = None
        self.xgb_hardened: Optional[XGBClassifier] = None
        self.ae_hardened: Optional[AutoencoderDetector] = None
        self.normal_centroid: Optional[np.ndarray] = None
        self.ood_threshold: float = 10.0
        self.monitor: Optional[ModelDriftMonitor] = None

    def _prepare_df(self, df: pd.DataFrame) -> pd.DataFrame:
        return engineer_robust_features(df)

    def fit(
        self,
        baseline_suite: AnomalyDetectionSuite,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
    ) -> "DefensiveShield":
        """Train adversarially hardened models with robust engineered features."""
        set_global_seed(self.seed)
        adv_eval = AdversarialSecurityEvaluator(baseline_suite, seed=self.seed)
        # Final fit on the training split only (no CV here), so balancing up front is safe
        train_balanced_df = WirelessDatasetGenerator.balance_training_split(train_df, seed=self.seed)

        # Craft adversarial training samples in original feature space using baseline suite
        base_cols = baseline_suite.selected_features
        x_tr_base = train_balanced_df[base_cols].to_numpy(dtype=np.float64)
        y_tr_base = train_balanced_df["label"].to_numpy(dtype=int)
        x_norm_ref = x_tr_base[y_tr_base == 0]

        x_adv_surr = adv_eval._surrogate_fgsm_transfer("XGBoost", x_tr_base, x_tr_base, y_tr_base, epsilon=0.7)
        x_adv_bb = adv_eval._blackbox_coordinate_evasion("RandomForest", x_tr_base, y_tr_base, x_norm_ref, epsilon=0.7)
        spoof_df = spoof_telemetry(
            train_balanced_df, train_df[train_df["label"] == 0], strength=TRAINING_SPOOF_STRENGTH
        )

        def _replace_cols(orig_df: pd.DataFrame, new_arr: np.ndarray) -> pd.DataFrame:
            copy_df = orig_df.copy()
            for j, c in enumerate(base_cols):
                copy_df[c] = new_arr[:, j]
            return copy_df

        abn_mask = y_tr_base == 1
        adv_frames = [
            train_balanced_df.copy(),
            _replace_cols(train_balanced_df, x_adv_surr)[abn_mask],
            _replace_cols(train_balanced_df, x_adv_bb)[abn_mask],
            spoof_df[abn_mask],
        ]
        aug_df = pd.concat(adv_frames, ignore_index=True)
        aug_feat_df = self._prepare_df(aug_df)
        x_aug = aug_feat_df[self.feature_columns].to_numpy(dtype=np.float64)
        y_aug = aug_feat_df["label"].to_numpy(dtype=int)

        train_clean_feat = self._prepare_df(train_df)
        x_clean_norm = train_clean_feat.loc[train_clean_feat["label"] == 0, self.feature_columns].to_numpy(dtype=np.float64)

        val_feat = self._prepare_df(val_df)
        x_val = val_feat[self.feature_columns].to_numpy(dtype=np.float64)
        y_val = val_feat["label"].to_numpy(dtype=int)

        self.scaler.fit(x_aug)
        x_norm_s = self.scaler.transform(x_clean_norm)
        self.normal_centroid = np.median(x_norm_s, axis=0)
        dists = np.linalg.norm(x_norm_s - self.normal_centroid, axis=1)
        self.ood_threshold = float(np.percentile(dists, 98.0))

        # Train hardened RF & XGBoost on clean + adversarial augmented data
        self.rf_hardened = RandomForestClassifier(
            n_estimators=240, max_depth=16, random_state=self.seed, n_jobs=-1
        )
        self.rf_hardened.fit(x_aug, y_aug)

        self.xgb_hardened = XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.08,
            eval_metric="logloss",
            random_state=self.seed,
            n_jobs=4,
        )
        self.xgb_hardened.fit(x_aug, y_aug)

        # Train hardened Autoencoder with slight normal-jitter augmentation for smoothness
        rng = np.random.default_rng(self.seed)
        stds = np.std(x_clean_norm, axis=0) + 1e-6
        x_norm_jitter = x_clean_norm + rng.normal(0.0, 0.08 * stds, size=x_clean_norm.shape)
        self.ae_hardened = AutoencoderDetector(
            input_dim=len(self.feature_columns),
            latent_dim=8,
            epochs=55,
            lr=1e-3,
            seed=self.seed,
        )
        self.ae_hardened.fit(x_clean_norm, x_val=x_val, y_val=y_val, x_adv_noise=x_norm_jitter)

        _, val_probs, _, _ = self.predict_with_safeguards(val_df)
        self.monitor = ModelDriftMonitor(
            x_reference=x_val,
            baseline_scores=val_probs,
            feature_names=self.feature_columns,
        )
        return self

    def predict_with_safeguards(
        self,
        df: pd.DataFrame,
        confidence_margin: float = 0.15,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run hardened ensemble + physics validation + OOD safeguard + confidence escalation.

        Returns:
            preds: Binary anomaly decision (1 if ensemble flags anomaly OR physics check fails).
            probs: Fused anomaly probability in [0, 1].
            phys_flags: Boolean array where physical invariants failed.
            uncertain_flags: Boolean array where |p - 0.5| < confidence_margin.
        """
        feat_df = self._prepare_df(df)
        feat_df.replace([np.inf, -np.inf], np.nan, inplace=True)
        for col, (lo, hi) in {
            "evm_pct": (0.0, 5000.0),
            "rx_power_norm": (0.0, 1000.0),
            "rx_amp_std": (0.0, 1000.0),
            "rx_iq_kurtosis": (-10.0, 100.0),
            "llr_mean_abs": (0.0, 1e5),
            "llr_std_abs": (0.0, 1e5),
            "llr_min_abs": (0.0, 1e5),
        }.items():
            if col in feat_df.columns:
                feat_df[col] = pd.to_numeric(feat_df[col], errors="coerce").fillna(0.0).clip(lo, hi)
        feat_df = self._prepare_df(feat_df)
        x = feat_df[self.feature_columns].to_numpy(dtype=np.float64)
        x = np.clip(np.nan_to_num(x, nan=0.0, posinf=1e12, neginf=-1e12), -1e12, 1e12)

        p_rf = self.rf_hardened.predict_proba(x)[:, 1]
        p_xgb = self.xgb_hardened.predict_proba(x)[:, 1]
        p_ae = self.ae_hardened.predict_proba(x)[:, 1]

        # OOD safeguard score relative to normal centroid
        x_s = self.scaler.transform(x)
        ood_dist = np.linalg.norm(x_s - self.normal_centroid, axis=1)
        p_ood = 1.0 / (1.0 + np.exp(-np.clip((ood_dist - self.ood_threshold) * 1.5, -20.0, 20.0)))

        probs = 0.40 * p_xgb + 0.35 * p_rf + 0.15 * p_ae + 0.10 * p_ood
        phys_flags, _ = validate_physical_inputs(feat_df)

        # Safeguard override: physically impossible/spoofed telemetry is escalated as anomaly
        probs_guarded = np.where(phys_flags, np.maximum(probs, 0.90), probs)
        preds = (probs_guarded >= 0.50).astype(int)
        uncertain_flags = np.abs(probs_guarded - 0.50) < confidence_margin
        return preds, probs_guarded, phys_flags, uncertain_flags

    def craft_adaptive_query_attack(
        self, df: pd.DataFrame, normal_df: pd.DataFrame, epsilon: float = 1.0, n_trials: int = 35
    ) -> pd.DataFrame:
        """Black-box attack on the shield's own score, limited to the spoofable measurements."""
        cols = list(SPOOFABLE_FEATURES)
        mask = (df["label"] == 1).to_numpy()
        victims = df[mask]
        ref = normal_df[cols].to_numpy(dtype=np.float64)
        iqr = np.percentile(ref, 75, axis=0) - np.percentile(ref, 25, axis=0)
        scales = np.where(iqr > 1e-6, iqr, np.maximum(ref.std(axis=0), 1e-6))

        def _score(x: np.ndarray) -> np.ndarray:
            return self.predict_with_safeguards(victims.assign(**{c: x[:, j] for j, c in enumerate(cols)}))[1]

        out = df.copy()
        out[cols] = out[cols].astype(np.float64)
        out.loc[mask, cols] = query_evasion(
            _score, victims[cols].to_numpy(dtype=np.float64), ref, scales, epsilon, n_trials, self.seed
        )
        return out

    def evaluate_against_attacks(
        self,
        baseline_suite: AnomalyDetectionSuite,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> Dict[str, Any]:
        """Compare baseline vs defended system on clean, evasion, spoofing, replay and poisoning.

        Replayed telemetry is taken from validation normals, which no model was trained on.
        """
        ensure_project_dirs()
        adv_eval = AdversarialSecurityEvaluator(baseline_suite, seed=self.seed)
        cols = baseline_suite.selected_features

        x_train = train_df[cols].to_numpy(dtype=np.float64)
        y_train = train_df["label"].to_numpy(dtype=int)
        x_norm_ref = x_train[y_train == 0]

        x_test = test_df[cols].to_numpy(dtype=np.float64)
        y_test = test_df["label"].to_numpy(dtype=int)

        def _df_with_perturbed(arr: np.ndarray) -> pd.DataFrame:
            out = test_df.copy()
            for j, c in enumerate(cols):
                out[c] = arr[:, j]
            return out

        target_model = "XGBoost"
        normal_train = train_df[train_df["label"] == 0]
        x_query = adv_eval._blackbox_coordinate_evasion(target_model, x_test, y_test, x_norm_ref, epsilon=1.0)
        # scenario -> (telemetry shown to both systems, undefended model)
        scenarios: Dict[str, Tuple[pd.DataFrame, str]] = {
            "Clean_Test": (test_df, target_model),
            "Surrogate_FGSM_eps1.0": (
                _df_with_perturbed(
                    adv_eval._surrogate_fgsm_transfer(target_model, x_train, x_test, y_test, epsilon=1.0)
                ),
                target_model,
            ),
            "BlackBox_Query_eps1.0": (_df_with_perturbed(x_query), target_model),
            "AE_PGD_WhiteBox_eps1.0": (
                _df_with_perturbed(
                    adv_eval._ae_pgd_evasion(baseline_suite.models["Autoencoder"], x_test, y_test, epsilon=1.0)
                ),
                "Autoencoder",
            ),
        }
        for s in EVALUATED_SPOOF_STRENGTHS:
            scenarios[f"Telemetry_Spoof_{s:.2f}"] = (spoof_telemetry(test_df, normal_train, s), target_model)
        replay_pool = val_df[val_df["label"] == 0]
        for name in REPLAY_ATTACKS:
            scenarios[name] = (replay_telemetry(test_df, replay_pool, name, self.seed), target_model)

        abnormal = y_test == 1
        normal = ~abnormal
        clean_def_pred, _, _, _ = self.predict_with_safeguards(test_df)

        def _compare(name: str, base_model: str, base_df: pd.DataFrame, def_df: pd.DataFrame):
            base_clean, _ = baseline_suite.predict_with_model(base_model, x_test)
            base_pred, _ = baseline_suite.predict_with_model(base_model, base_df[cols].to_numpy(dtype=np.float64))
            def_pred, _, phys, uncertain = self.predict_with_safeguards(def_df)

            def _evasion(clean_pred: np.ndarray, adv_pred: np.ndarray) -> float:
                detected = abnormal & (clean_pred == 1)
                return float(np.mean(adv_pred[detected] == 0)) if np.any(detected) else 0.0

            return DefensiveEvaluationResult(
                scenario=name,
                target_attack=base_model,
                baseline_f1=float(f1_score(y_test, base_pred, zero_division=0)),
                defended_f1=float(f1_score(y_test, def_pred, zero_division=0)),
                baseline_recall=float(recall_score(y_test, base_pred, zero_division=0)),
                defended_recall=float(recall_score(y_test, def_pred, zero_division=0)),
                baseline_evasion_rate=_evasion(base_clean, base_pred),
                defended_evasion_rate=_evasion(clean_def_pred, def_pred),
                baseline_fpr=float(np.mean(base_pred[normal])),
                defended_fpr=float(np.mean(def_pred[normal])),
                physics_flag_rate_on_attacked=float(np.mean(phys[abnormal])),
                validation_flagged_rate=float(np.mean(phys)),
                low_confidence_escalated_rate=float(np.mean(uncertain)),
            )

        comparisons = [_compare(name, model, df, df) for name, (df, model) in scenarios.items()]
        # Adaptive attacker: queries the shield itself instead of transferring from the baseline
        comparisons.append(
            _compare(
                "Adaptive_Query_eps1.0",
                target_model,
                _df_with_perturbed(x_query),
                self.craft_adaptive_query_attack(test_df, normal_train, epsilon=1.0),
            )
        )

        # Poisoning mitigation: poison raw rows, optionally sanitize, then oversample and fit
        rng = np.random.default_rng(self.seed)

        def _fit_xgb(x: np.ndarray, y: np.ndarray) -> XGBClassifier:
            clf = XGBClassifier(
                n_estimators=150, max_depth=5, learning_rate=0.1, eval_metric="logloss",
                random_state=self.seed, n_jobs=4,
            )
            return clf.fit(*oversample_minority(x, y, cols, self.seed))

        def _test_f1(clf: XGBClassifier) -> float:
            return float(f1_score(y_test, clf.predict(x_test), zero_division=0))

        clean_f1 = _test_f1(_fit_xgb(x_train, y_train))
        x_clean_san, y_clean_san, removed_clean = sanitize_poisoned_training_data(x_train, y_train)
        clean_san_f1 = _test_f1(_fit_xgb(x_clean_san, y_clean_san))

        y_pois = flip_abnormal_labels(y_train, 0.30, rng)
        undef_f1 = _test_f1(_fit_xgb(x_train, y_pois))
        x_san, y_san, removed = sanitize_poisoned_training_data(x_train, y_pois)
        san_f1 = _test_f1(_fit_xgb(x_san, y_san))

        x_bd, y_bd = implant_backdoor(x_train, y_train, 0.15, cols, rng)
        x_test_trig = add_backdoor_trigger(x_test[y_test == 1], cols, np.std(x_train, axis=0))
        undef_bd_bypass = float(np.mean(_fit_xgb(x_bd, y_bd).predict(x_test_trig) == 0))
        x_bd_san, y_bd_san, removed_bd = sanitize_poisoned_training_data(x_bd, y_bd)
        san_bd_bypass = float(np.mean(_fit_xgb(x_bd_san, y_bd_san).predict(x_test_trig) == 0))

        # Batch-level drift monitoring; the clean test set is the false-alarm control
        drift = {}
        for name, (df, _) in scenarios.items():
            feats = self._prepare_df(df)
            _, probs, _, _ = self.predict_with_safeguards(df)
            drift[name] = self.monitor.check_drift(feats[self.feature_columns].to_numpy(dtype=np.float64), probs)

        report = {
            "evasion_defense_comparison": [c.to_dict() for c in comparisons],
            "poisoning_mitigation": {
                "poison_rate": 0.30,
                "unpoisoned_f1": clean_f1,
                "unpoisoned_sanitized_f1": clean_san_f1,
                "unpoisoned_samples_removed": removed_clean,
                "samples_removed_by_sanitizer": removed,
                "undefended_poisoned_f1": undef_f1,
                "sanitized_defended_f1": san_f1,
                "f1_recovery": float(san_f1 - undef_f1),
                "backdoor_poison_rate": 0.15,
                "backdoor_samples_removed": removed_bd,
                "undefended_backdoor_bypass": undef_bd_bypass,
                "sanitized_backdoor_bypass": san_bd_bypass,
            },
            "defense_failures": [
                c.scenario for c in comparisons if c.defended_evasion_rate >= FAILURE_EVASION_RATE
            ],
            "drift_monitoring": drift,
        }
        (RESULTS_DIR / "phase6_defense_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        self.save()
        return report

    def save(self, path: Path | None = None) -> Path:
        ensure_project_dirs()
        out_path = path or (MODELS_DIR / "defensive_shield.joblib")
        joblib.dump(self, out_path)
        return out_path

    @classmethod
    def load(cls, path: Path | None = None) -> "DefensiveShield":
        return joblib.load(path or (MODELS_DIR / "defensive_shield.joblib"))
