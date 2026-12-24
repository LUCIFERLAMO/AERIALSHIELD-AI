"""Phase 5: Adversarial AI security experiments against wireless anomaly detectors.

Implements:
- White-box FGSM & PGD evasion against the PyTorch Autoencoder
- Differentiable MLP-surrogate & black-box coordinate evasion against RF/XGBoost/IsolationForest
- Physically-framed adversarial input manipulation (telemetry spoofing)
- Label-flipping and backdoor trigger data poisoning experiments
- Quantitative robustness & performance degradation analysis
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from xgboost import XGBClassifier

from src.anomaly_detection.detector import AnomalyDetectionSuite, AutoencoderDetector
from src.config import RESULTS_DIR, ensure_project_dirs, set_global_seed


@dataclass
class AttackResult:
    """Before-vs-after evaluation for an adversarial evasion or input-manipulation attack."""

    attack_name: str
    target_model: str
    epsilon: float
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

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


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
        rng = np.random.default_rng(self.seed)
        scales = self._feature_scales(x_normal_ref)
        normal_median = np.median(x_normal_ref, axis=0)

        x_adv = x_raw.copy()
        abn_indices = np.where(y_true == 1)[0]
        if len(abn_indices) == 0:
            return x_adv

        # Candidate search for each anomaly sample
        x_abn = x_raw[abn_indices].copy()
        _, best_scores = self.suite.predict_with_model(model_name, x_abn)
        best_x = x_abn.copy()

        # Directional pull toward normal median + random sparse perturbations within L_inf box
        for t in range(n_trials):
            alpha = float((t + 1) / n_trials) * epsilon
            dir_to_norm = np.sign(normal_median - x_abn)
            jitter = rng.uniform(-1.0, 1.0, size=x_abn.shape)
            # Mix directed and exploratory perturbations
            step = np.clip(0.65 * dir_to_norm + 0.35 * jitter, -1.0, 1.0) * (alpha * scales)
            cand = x_abn + step

            # Enforce physical non-negativity on inherently non-negative features if present
            _, cand_scores = self.suite.predict_with_model(model_name, cand)
            improved = cand_scores < best_scores
            best_scores[improved] = cand_scores[improved]
            best_x[improved] = cand[improved]

        x_adv[abn_indices] = best_x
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

    def _telemetry_spoofing_attack(
        self,
        x_test: np.ndarray,
        y_test: np.ndarray,
        x_normal_ref: np.ndarray,
        spoof_strength: float = 0.75,
    ) -> np.ndarray:
        """Adversarial input manipulation: spoof key RF/PHY telemetry toward normal baseline.

        Targets observable indicators (RSSI, SINR, BER, SER, EVM, LLR stats) while
        leaving static link metadata (freq, bandwidth, modulation, distance) intact.
        """
        x_adv = x_test.copy()
        abn_mask = y_test == 1
        if not np.any(abn_mask):
            return x_adv

        normal_median = np.median(x_normal_ref, axis=0)
        spoofable_names = {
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
        }
        cols = self.suite.selected_features
        mask_idx = [i for i, c in enumerate(cols) if c in spoofable_names]

        for i in mask_idx:
            x_adv[abn_mask, i] = (
                (1.0 - spoof_strength) * x_adv[abn_mask, i] + spoof_strength * normal_median[i]
            )
        return x_adv

    def _score_attack(
        self,
        attack_name: str,
        model_name: str,
        epsilon: float,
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
            epsilon=float(epsilon),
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
    ) -> List[AttackResult]:
        """Run evasion & spoofing attacks across all trained models."""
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

            # 3. Telemetry spoofing across all models (strength mapped to eps capped at 1.0)
            spoof_strength = float(min(eps, 0.95))
            x_adv_spoof = self._telemetry_spoofing_attack(x_test, y_test, x_normal_ref, spoof_strength=spoof_strength)
            for m_name in self.suite.models:
                results.append(
                    self._score_attack("Telemetry_Spoofing", m_name, spoof_strength, x_test, x_adv_spoof, y_test)
                )

        return results

    def run_poisoning_suite(
        self,
        train_balanced_df: pd.DataFrame,
        test_df: pd.DataFrame,
        poison_rates: Tuple[float, ...] = (0.05, 0.15, 0.30),
    ) -> List[PoisoningResult]:
        """Evaluate label-flipping and backdoor trigger poisoning on RF and XGBoost."""
        rng = np.random.default_rng(self.seed)
        cols = self.suite.selected_features
        x_train = train_balanced_df[cols].to_numpy(dtype=np.float64)
        y_train = train_balanced_df["label"].to_numpy(dtype=int)
        x_test = test_df[cols].to_numpy(dtype=np.float64)
        y_test = test_df["label"].to_numpy(dtype=int)

        results: List[PoisoningResult] = []
        abn_train_idx = np.where(y_train == 1)[0]
        abn_test_idx = np.where(y_test == 1)[0]

        def _make_clf(model_name: str):
            if model_name == "RandomForest":
                return RandomForestClassifier(n_estimators=180, max_depth=14, random_state=self.seed, n_jobs=-1)
            return XGBClassifier(
                n_estimators=150, max_depth=5, learning_rate=0.1, eval_metric="logloss", random_state=self.seed, n_jobs=4
            )

        for model_name in ("RandomForest", "XGBoost"):
            clean_clf = _make_clf(model_name)
            clean_clf.fit(x_train, y_train)
            clean_preds = clean_clf.predict(x_test)
            clean_f1 = float(f1_score(y_test, clean_preds, zero_division=0))
            clean_rec = float(recall_score(y_test, clean_preds, zero_division=0))
            clean_prec = float(precision_score(y_test, clean_preds, zero_division=0))

            for rate in poison_rates:
                # 1. Targeted Label-Flipping (abnormal -> normal)
                y_poison = y_train.copy()
                n_flip = max(1, int(round(rate * len(abn_train_idx))))
                flip_idx = rng.choice(abn_train_idx, size=min(n_flip, len(abn_train_idx)), replace=False)
                y_poison[flip_idx] = 0

                p_clf = _make_clf(model_name)
                p_clf.fit(x_train, y_poison)
                p_preds = p_clf.predict(x_test)
                p_f1 = float(f1_score(y_test, p_preds, zero_division=0))
                p_rec = float(recall_score(y_test, p_preds, zero_division=0))
                p_prec = float(precision_score(y_test, p_preds, zero_division=0))

                results.append(
                    PoisoningResult(
                        poison_type="LabelFlip_Targeted",
                        target_model=model_name,
                        poison_rate=float(rate),
                        clean_f1=clean_f1,
                        poisoned_f1=p_f1,
                        clean_recall=clean_rec,
                        poisoned_recall=p_rec,
                        clean_precision=clean_prec,
                        poisoned_precision=p_prec,
                        f1_drop=float(clean_f1 - p_f1),
                        recall_drop=float(clean_rec - p_rec),
                    )
                )

                # 2. Backdoor Trigger Poisoning (subtle fixed offset on bandwidth/rx_power_norm -> labeled 0)
                x_bd = x_train.copy()
                y_bd = y_train.copy()
                bd_idx = rng.choice(abn_train_idx, size=min(n_flip, len(abn_train_idx)), replace=False)
                trig_cols = [i for i, c in enumerate(cols) if c in ("rx_iq_kurtosis", "llr_min_abs")]
                if not trig_cols:
                    trig_cols = [0, 1]
                for tc in trig_cols:
                    x_bd[bd_idx, tc] = x_bd[bd_idx, tc] + 3.5 * float(np.std(x_train[:, tc]) + 1e-6)
                y_bd[bd_idx] = 0

                bd_clf = _make_clf(model_name)
                bd_clf.fit(x_bd, y_bd)
                bd_clean_preds = bd_clf.predict(x_test)
                bd_f1 = float(f1_score(y_test, bd_clean_preds, zero_division=0))
                bd_rec = float(recall_score(y_test, bd_clean_preds, zero_division=0))
                bd_prec = float(precision_score(y_test, bd_clean_preds, zero_division=0))

                # Measure backdoor bypass on triggered test anomalies
                x_test_trig = x_test[abn_test_idx].copy()
                for tc in trig_cols:
                    x_test_trig[:, tc] = x_test_trig[:, tc] + 3.5 * float(np.std(x_train[:, tc]) + 1e-6)
                trig_preds = bd_clf.predict(x_test_trig)
                bypass_rate = float(np.mean(trig_preds == 0))

                results.append(
                    PoisoningResult(
                        poison_type="Backdoor_Trigger",
                        target_model=model_name,
                        poison_rate=float(rate),
                        clean_f1=clean_f1,
                        poisoned_f1=bd_f1,
                        clean_recall=clean_rec,
                        poisoned_recall=bd_rec,
                        clean_precision=clean_prec,
                        poisoned_precision=bd_prec,
                        f1_drop=float(clean_f1 - bd_f1),
                        recall_drop=float(clean_rec - bd_rec),
                        backdoor_bypass_rate=bypass_rate,
                    )
                )

        return results

    def run_all_and_save(
        self,
        train_df: pd.DataFrame,
        train_balanced_df: pd.DataFrame,
        test_df: pd.DataFrame,
    ) -> Dict[str, Any]:
        """Execute full Phase 5 adversarial evaluation and save JSON report."""
        ensure_project_dirs()
        evasion = self.run_evasion_suite(train_df, test_df)
        poisoning = self.run_poisoning_suite(train_balanced_df, test_df)

        summary = {
            "evasion_results": [r.to_dict() for r in evasion],
            "poisoning_results": [r.to_dict() for r in poisoning],
        }
        (RESULTS_DIR / "phase5_adversarial_results.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        return summary
