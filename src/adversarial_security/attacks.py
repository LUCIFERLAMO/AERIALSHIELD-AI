"""Phase 5: Adversarial AI security experiments against wireless anomaly detectors.

Implements:
- White-box FGSM & PGD evasion against the PyTorch Autoencoder
- Differentiable MLP-surrogate & black-box coordinate evasion against RF/XGBoost/IsolationForest
- Telemetry spoofing: measured features blended toward the normal median (strength 0 to 1)
- Replay: measured features overwritten with real recorded normal telemetry
- Label-flipping and backdoor trigger data poisoning experiments
- Quantitative robustness & performance degradation analysis
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from xgboost import XGBClassifier

from src.anomaly_detection.detector import AnomalyDetectionSuite, AutoencoderDetector
from src.config import RESULTS_DIR, ensure_project_dirs, set_global_seed
from src.datasets.balancing import oversample_minority
from src.datasets.dataset_generator import TELEMETRY_FEATURES


@dataclass
class AttackResult:
    """Before-vs-after evaluation for an adversarial evasion or input-manipulation attack."""

    attack_name: str
    target_model: str
    epsilon: Optional[float]  # None for replay, which has no perturbation budget
    clean_accuracy: float
    adv_accuracy: float
    clean_f1: float
    adv_f1: float
    clean_recall: float
    adv_recall: float
    clean_precision: float
    adv_precision: float
    clean_roc_auc: float
    adv_roc_auc: float
    evasion_success_rate: float
    mean_l2_perturbation: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PoisoningResult:
    """Clean vs poisoned training evaluation on held-out test set."""

    poison_type: str
    target_model: str
    poison_rate: float
    clean_f1: float
    poisoned_f1: float
    clean_recall: float
    poisoned_recall: float
    clean_precision: float
    poisoned_precision: float
    f1_drop: float
    recall_drop: float
    backdoor_bypass_rate: Optional[float] = None
    clean_model_trigger_bypass_rate: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# Features an attacker who controls the reported telemetry can falsify. The rest
# (frequency, bandwidth, Tx power, distance, ...) is link configuration the operator knows.
SPOOFABLE_FEATURES: Tuple[str, ...] = (
    "rx_power_dbm",
    "rssi_dbm",
    "sinr_db",
    "snr_db",
    "ber",
    "ser",
    "evm_pct",
    "rx_power_norm",
    "rx_amp_std",
    "rx_iq_kurtosis",
    "llr_mean_abs",
    "llr_std_abs",
    "llr_min_abs",
    "llr_low_conf_ratio",
    "rssi_minus_rx_power_db",
    "snr_minus_sinr_db",
)
LINK_CONFIG_FEATURES: Tuple[str, ...] = tuple(f for f in TELEMETRY_FEATURES if f not in SPOOFABLE_FEATURES)

SPOOF_STRENGTHS: Tuple[float, ...] = (0.25, 0.5, 0.75, 0.85, 0.95, 1.0)
REPLAY_ATTACKS: Tuple[str, ...] = ("Replay_Random", "Replay_Matched", "Replay_Full")


def spoof_telemetry(df: pd.DataFrame, normal_df: pd.DataFrame, strength: float) -> pd.DataFrame:
    """Blend every measured feature of the abnormal rows toward the normal median."""
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be in [0, 1].")
    cols = list(SPOOFABLE_FEATURES)
    out = df.copy()
    mask = (df["label"] == 1).to_numpy()
    median = normal_df[cols].median().to_numpy(dtype=np.float64)
    current = df.loc[mask, cols].to_numpy(dtype=np.float64)
    out[cols] = out[cols].astype(np.float64)
    out.loc[mask, cols] = (1.0 - strength) * current + strength * median
    return out


def replay_telemetry(df: pd.DataFrame, normal_pool: pd.DataFrame, attack: str, seed: int = 42) -> pd.DataFrame:
    """Overwrite the abnormal rows with telemetry recorded from real normal links.

    - Replay_Random: measurements from a random normal link; the true link config stays.
    - Replay_Matched: measurements from the normal link with the most similar config.
    - Replay_Full: the whole record, config included. It *is* a normal sample, so no
      per-sample detector can flag it more often than its own false-positive rate.
    """
    if attack not in REPLAY_ATTACKS:
        raise ValueError(f"Unknown replay attack '{attack}'. Choose from {REPLAY_ATTACKS}.")
    out = df.copy()
    mask = (df["label"] == 1).to_numpy()
    if attack == "Replay_Matched":
        cfg = [c for c in LINK_CONFIG_FEATURES if normal_pool[c].std() > 0]
        scale = normal_pool[cfg].std().to_numpy(dtype=np.float64)
        victims = df.loc[mask, cfg].to_numpy(dtype=np.float64) / scale
        donors_cfg = normal_pool[cfg].to_numpy(dtype=np.float64) / scale
        donor_idx = np.linalg.norm(victims[:, None, :] - donors_cfg[None, :, :], axis=2).argmin(axis=1)
    else:
        donor_idx = np.random.default_rng(seed).integers(0, len(normal_pool), size=int(mask.sum()))
    cols = list(TELEMETRY_FEATURES if attack == "Replay_Full" else SPOOFABLE_FEATURES)
    out[cols] = out[cols].astype(np.float64)
    out.loc[mask, cols] = normal_pool[cols].to_numpy(dtype=np.float64)[donor_idx]
    return out


def query_evasion(
    score_fn: Callable[[np.ndarray], np.ndarray],
    x_abnormal: np.ndarray,
    x_normal_ref: np.ndarray,
    scales: np.ndarray,
    epsilon: float,
    n_trials: int = 35,
    seed: int = 42,
) -> np.ndarray:
    """Black-box random search that lowers score_fn inside an L-inf box of epsilon * scales."""
    rng = np.random.default_rng(seed)
    toward_normal = np.sign(np.median(x_normal_ref, axis=0) - x_abnormal)
    best_x, best_scores = x_abnormal.copy(), np.array(score_fn(x_abnormal), dtype=np.float64)
    for t in range(n_trials):
        jitter = rng.uniform(-1.0, 1.0, size=x_abnormal.shape)
        step = np.clip(0.65 * toward_normal + 0.35 * jitter, -1.0, 1.0)
        cand = x_abnormal + step * ((t + 1) / n_trials) * epsilon * scales
        cand_scores = score_fn(cand)
        improved = cand_scores < best_scores
        best_scores[improved] = cand_scores[improved]
        best_x[improved] = cand[improved]
    return best_x


TRIGGER_FEATURES = ("rx_iq_kurtosis", "llr_min_abs")


def flip_abnormal_labels(y: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    """Relabel a fraction of abnormal training rows as normal."""
    abnormal = np.where(y == 1)[0]
    n = min(len(abnormal), max(1, int(round(rate * len(abnormal)))))
    poisoned = y.copy()
    poisoned[rng.choice(abnormal, size=n, replace=False)] = 0
    return poisoned


def add_backdoor_trigger(x: np.ndarray, cols: List[str], reference_std: np.ndarray) -> np.ndarray:
    """Stamp the fixed 3.5-sigma trigger offset onto rows of x."""
    trig = [i for i, c in enumerate(cols) if c in TRIGGER_FEATURES] or [0, 1]
    stamped = x.copy()
    stamped[:, trig] += 3.5 * (reference_std[trig] + 1e-6)
    return stamped


def implant_backdoor(
    x: np.ndarray, y: np.ndarray, rate: float, cols: List[str], rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray]:
    """Stamp the trigger on a fraction of abnormal training rows and relabel them normal."""
    abnormal = np.where(y == 1)[0]
    n = min(len(abnormal), max(1, int(round(rate * len(abnormal)))))
    idx = rng.choice(abnormal, size=n, replace=False)
    x_bd, y_bd = x.copy(), y.copy()
    x_bd[idx] = add_backdoor_trigger(x[idx], cols, np.std(x, axis=0))
    y_bd[idx] = 0
    return x_bd, y_bd


class _SurrogateMLP(nn.Module):
    """Differentiable surrogate classifier trained to mimic tree-based detectors."""

    def __init__(self, input_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class AdversarialSecurityEvaluator:
    """Evaluates evasion, input spoofing, and data poisoning robustness."""

    def __init__(self, suite: AnomalyDetectionSuite, seed: int = 42) -> None:
        self.suite = suite
        self.seed = seed
        set_global_seed(seed)

    def _feature_scales(self, x_ref: np.ndarray) -> np.ndarray:
        """Per-feature IQR/std scale in raw space for bounded perturbations."""
        iqr = np.percentile(x_ref, 75, axis=0) - np.percentile(x_ref, 25, axis=0)
        std = np.std(x_ref, axis=0)
        scale = np.where(iqr > 1e-6, iqr, np.where(std > 1e-6, std, 1.0))
        return scale

    def _ae_pgd_evasion(
        self,
        ae: AutoencoderDetector,
        x_raw: np.ndarray,
        y_true: np.ndarray,
        epsilon: float = 0.5,
        steps: int = 25,
    ) -> np.ndarray:
        """White-box PGD evasion minimizing Autoencoder reconstruction MSE on anomaly samples."""
        x_adv = x_raw.copy()
        abn_mask = y_true == 1
        if not np.any(abn_mask):
            return x_adv

        x_scaled = np.clip(ae.scaler.transform(x_raw[abn_mask]), -25.0, 25.0).astype(np.float32)
        x_orig_t = torch.from_numpy(x_scaled)
        x_cur = x_orig_t.clone().detach()

        ae.model.eval()
        step_size = max(epsilon / max(steps / 2.0, 1.0), 1e-3)
        for _ in range(steps):
            x_cur.requires_grad_(True)
            loss = torch.mean(ae.model.reconstruction_error(x_cur))
            loss.backward()
            with torch.no_grad():
                # Gradient descent on reconstruction error -> make abnormal sample look normal
                x_cur = x_cur - step_size * torch.sign(x_cur.grad)
                delta = torch.clamp(x_cur - x_orig_t, min=-epsilon, max=epsilon)
                x_cur = torch.clamp(x_orig_t + delta, min=-25.0, max=25.0)
            x_cur = x_cur.detach()

        x_adv[abn_mask] = ae.scaler.inverse_transform(x_cur.numpy())
        return x_adv

    def _blackbox_coordinate_evasion(
        self,
        model_name: str,
        x_raw: np.ndarray,
        y_true: np.ndarray,
        x_normal_ref: np.ndarray,
        epsilon: float = 0.6,
        n_trials: int = 35,
    ) -> np.ndarray:
        """Black-box query-based evasion combining surrogate gradient direction + random search.

        Perturbs abnormal samples within [-epsilon * scale_j, +epsilon * scale_j] to minimize
        predicted anomaly score.
        """
        x_adv = x_raw.copy()
        abn = y_true == 1
        if np.any(abn):
            x_adv[abn] = query_evasion(
                lambda x: self.suite.predict_with_model(model_name, x)[1],
                x_raw[abn], x_normal_ref, self._feature_scales(x_normal_ref), epsilon, n_trials, self.seed,
            )
        return x_adv

    def _surrogate_fgsm_transfer(
        self,
        target_model: str,
        x_train_ref: np.ndarray,
        x_test: np.ndarray,
        y_test: np.ndarray,
        epsilon: float = 0.6,
    ) -> np.ndarray:
        """Train a differentiable MLP surrogate on target model predictions and craft FGSM evasion."""
        set_global_seed(self.seed)
        _, ref_scores = self.suite.predict_with_model(target_model, x_train_ref)
        x_ref_s = self.suite.scaler.transform(x_train_ref).astype(np.float32)

        surrogate = _SurrogateMLP(input_dim=x_ref_s.shape[1])
        opt = torch.optim.Adam(surrogate.parameters(), lr=2e-3)
        bce = nn.BCEWithLogitsLoss()
        xt = torch.from_numpy(x_ref_s)
        yt = torch.from_numpy(ref_scores.astype(np.float32))

        surrogate.train()
        for _ in range(45):
            opt.zero_grad()
            logits = surrogate(xt)
            loss = bce(logits, yt)
            loss.backward()
            opt.step()

        x_adv = x_test.copy()
        abn_mask = y_test == 1
        if not np.any(abn_mask):
            return x_adv

        surrogate.eval()
        x_abn_s = torch.from_numpy(self.suite.scaler.transform(x_test[abn_mask]).astype(np.float32))
        x_abn_s.requires_grad_(True)
        logits = surrogate(x_abn_s)
        # Minimize anomaly logit -> sign of gradient descending loss=logits.sum()
        logits.sum().backward()
        with torch.no_grad():
            x_pert_s = x_abn_s - epsilon * torch.sign(x_abn_s.grad)
        x_adv[abn_mask] = self.suite.scaler.inverse_transform(x_pert_s.numpy())
        return x_adv

    def _score_attack(
        self,
        attack_name: str,
        model_name: str,
        epsilon: Optional[float],
        x_clean: np.ndarray,
        x_adv: np.ndarray,
        y_true: np.ndarray,
    ) -> AttackResult:
        clean_pred, clean_score = self.suite.predict_with_model(model_name, x_clean)
        adv_pred, adv_score = self.suite.predict_with_model(model_name, x_adv)

        # Evasion Success Rate: originally detected anomalies (y=1 & clean_pred=1) that now bypass (adv_pred=0)
        detected_mask = (y_true == 1) & (clean_pred == 1)
        if np.any(detected_mask):
            evasion_rate = float(np.mean(adv_pred[detected_mask] == 0))
        else:
            evasion_rate = 0.0

        # Mean L2 perturbation in scaled space on abnormal samples
        c_s = self.suite.scaler.transform(x_clean[y_true == 1])
        a_s = self.suite.scaler.transform(x_adv[y_true == 1])
        l2_pert = float(np.mean(np.linalg.norm(a_s - c_s, axis=1))) if len(c_s) > 0 else 0.0

        return AttackResult(
            attack_name=attack_name,
            target_model=model_name,
            epsilon=None if epsilon is None else float(epsilon),
            clean_accuracy=float(np.mean(clean_pred == y_true)),
            adv_accuracy=float(np.mean(adv_pred == y_true)),
            clean_f1=float(f1_score(y_true, clean_pred, zero_division=0)),
            adv_f1=float(f1_score(y_true, adv_pred, zero_division=0)),
            clean_recall=float(recall_score(y_true, clean_pred, zero_division=0)),
            adv_recall=float(recall_score(y_true, adv_pred, zero_division=0)),
            clean_precision=float(precision_score(y_true, clean_pred, zero_division=0)),
            adv_precision=float(precision_score(y_true, adv_pred, zero_division=0)),
            clean_roc_auc=float(roc_auc_score(y_true, clean_score)) if len(np.unique(y_true)) > 1 else 0.0,
            adv_roc_auc=float(roc_auc_score(y_true, adv_score)) if len(np.unique(y_true)) > 1 else 0.0,
            evasion_success_rate=evasion_rate,
            mean_l2_perturbation=l2_pert,
        )

    def run_evasion_suite(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        epsilons: Tuple[float, ...] = (0.25, 0.5, 1.0),
        spoof_strengths: Tuple[float, ...] = SPOOF_STRENGTHS,
        replay_pool: Optional[pd.DataFrame] = None,
    ) -> List[AttackResult]:
        """Run evasion, spoofing and (given a pool of recorded normal rows) replay attacks."""
        cols = self.suite.selected_features
        x_train = train_df[cols].to_numpy(dtype=np.float64)
        y_train = train_df["label"].to_numpy(dtype=int)
        x_normal_ref = x_train[y_train == 0]

        x_test = test_df[cols].to_numpy(dtype=np.float64)
        y_test = test_df["label"].to_numpy(dtype=int)

        results: List[AttackResult] = []
        for eps in epsilons:
            # 1. White-box PGD on Autoencoder
            if "Autoencoder" in self.suite.models:
                x_adv_ae = self._ae_pgd_evasion(self.suite.models["Autoencoder"], x_test, y_test, epsilon=eps)
                results.append(self._score_attack("PGD_WhiteBox", "Autoencoder", eps, x_test, x_adv_ae, y_test))

            # 2. Surrogate FGSM transfer & Black-box evasion on RF, XGBoost, IsolationForest
            for m_name in ("RandomForest", "XGBoost", "IsolationForest"):
                if m_name not in self.suite.models:
                    continue
                x_adv_surr = self._surrogate_fgsm_transfer(m_name, x_train, x_test, y_test, epsilon=eps)
                results.append(self._score_attack("Surrogate_FGSM", m_name, eps, x_test, x_adv_surr, y_test))

                x_adv_bb = self._blackbox_coordinate_evasion(m_name, x_test, y_test, x_normal_ref, epsilon=eps)
                results.append(self._score_attack("BlackBox_Query", m_name, eps, x_test, x_adv_bb, y_test))

        # 3. Telemetry spoofing and replay across all models
        normal_train = train_df[train_df["label"] == 0]
        manipulated: List[Tuple[str, Optional[float], pd.DataFrame]] = [
            ("Telemetry_Spoofing", s, spoof_telemetry(test_df, normal_train, s)) for s in spoof_strengths
        ]
        if replay_pool is not None:
            pool = replay_pool[replay_pool["label"] == 0]
            manipulated += [(a, None, replay_telemetry(test_df, pool, a, self.seed)) for a in REPLAY_ATTACKS]
        for name, strength, adv_df in manipulated:
            x_adv = adv_df[cols].to_numpy(dtype=np.float64)
            for m_name in self.suite.models:
                results.append(self._score_attack(name, m_name, strength, x_test, x_adv, y_test))

        return results

    def run_poisoning_suite(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        poison_rates: Tuple[float, ...] = (0.05, 0.15, 0.30),
    ) -> List[PoisoningResult]:
        """Evaluate label-flipping and backdoor trigger poisoning on RF and XGBoost.

        Poison is injected into the raw training rows and oversampling runs afterwards, as
        it would in practice. Poisoning an already oversampled set would leave clean copies
        of the poisoned rows in training and understate the attack.
        """
        rng = np.random.default_rng(self.seed)
        cols = self.suite.selected_features
        x_train = train_df[cols].to_numpy(dtype=np.float64)
        y_train = train_df["label"].to_numpy(dtype=int)
        x_test = test_df[cols].to_numpy(dtype=np.float64)
        y_test = test_df["label"].to_numpy(dtype=int)
        x_test_trig = add_backdoor_trigger(x_test[y_test == 1], cols, np.std(x_train, axis=0))

        def _fit(model_name: str, x: np.ndarray, y: np.ndarray):
            if model_name == "RandomForest":
                clf = RandomForestClassifier(n_estimators=180, max_depth=14, random_state=self.seed, n_jobs=-1)
            else:
                clf = XGBClassifier(
                    n_estimators=150, max_depth=5, learning_rate=0.1, eval_metric="logloss",
                    random_state=self.seed, n_jobs=4,
                )
            return clf.fit(*oversample_minority(x, y, cols, self.seed))

        def _scores(clf) -> Tuple[float, float, float]:
            pred = clf.predict(x_test)
            return (
                float(f1_score(y_test, pred, zero_division=0)),
                float(recall_score(y_test, pred, zero_division=0)),
                float(precision_score(y_test, pred, zero_division=0)),
            )

        results: List[PoisoningResult] = []
        for model_name in ("RandomForest", "XGBoost"):
            clean_clf = _fit(model_name, x_train, y_train)
            clean_f1, clean_rec, clean_prec = _scores(clean_clf)
            # How often the trigger alone evades a clean model (control for the backdoor)
            clean_trigger_bypass = float(np.mean(clean_clf.predict(x_test_trig) == 0))

            for rate in poison_rates:
                flipped = _fit(model_name, x_train, flip_abnormal_labels(y_train, rate, rng))
                backdoored = _fit(model_name, *implant_backdoor(x_train, y_train, rate, cols, rng))
                for poison_type, clf in (("LabelFlip_Targeted", flipped), ("Backdoor_Trigger", backdoored)):
                    f1, rec, prec = _scores(clf)
                    is_backdoor = poison_type == "Backdoor_Trigger"
                    results.append(
                        PoisoningResult(
                            poison_type=poison_type,
                            target_model=model_name,
                            poison_rate=float(rate),
                            clean_f1=clean_f1,
                            poisoned_f1=f1,
                            clean_recall=clean_rec,
                            poisoned_recall=rec,
                            clean_precision=clean_prec,
                            poisoned_precision=prec,
                            f1_drop=clean_f1 - f1,
                            recall_drop=clean_rec - rec,
                            backdoor_bypass_rate=(
                                float(np.mean(clf.predict(x_test_trig) == 0)) if is_backdoor else None
                            ),
                            clean_model_trigger_bypass_rate=clean_trigger_bypass if is_backdoor else None,
                        )
                    )
        return results

    def run_all_and_save(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        replay_pool: Optional[pd.DataFrame] = None,
    ) -> Dict[str, Any]:
        """Execute full Phase 5 adversarial evaluation and save JSON report."""
        ensure_project_dirs()
        evasion = self.run_evasion_suite(train_df, test_df, replay_pool=replay_pool)
        poisoning = self.run_poisoning_suite(train_df, test_df)

        summary = {
            "evasion_results": [r.to_dict() for r in evasion],
            "poisoning_results": [r.to_dict() for r in poisoning],
        }
        (RESULTS_DIR / "phase5_adversarial_results.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        return summary
