"""Phase 4: AI anomaly detection (Random Forest, XGBoost, Isolation Forest, Autoencoder).

Includes mutual-information / tree feature selection, hyperparameter tuning,
validation-calibrated thresholds, confusion matrices, Precision, Recall, F1,
ROC-AUC, PR-AUC, and false-positive / false-negative error analysis.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from imblearn.pipeline import Pipeline
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import RobustScaler
from xgboost import XGBClassifier

from src.config import MODELS_DIR, RESULTS_DIR, ensure_project_dirs, set_global_seed
from src.datasets.balancing import make_oversampler
from src.datasets.coverage import TrainingCoverage
from src.datasets.dataset_generator import TELEMETRY_FEATURES


@dataclass
class ModelEvaluation:
    """Comprehensive classification and error-analysis metrics for one detector."""

    model_name: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float
    pr_auc: float
    tn: int
    fp: int
    fn: int
    tp: int
    fpr: float
    fnr: float
    threshold: float
    fn_by_anomaly_type: Dict[str, int]
    fp_mean_sinr_db: float | None
    fp_mean_ber: float | None
    f1_ci95: Optional[Tuple[float, float]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class WirelessAutoencoder(nn.Module):
    """Symmetric MLP Autoencoder for unsupervised wireless anomaly detection."""

    def __init__(self, input_dim: int, latent_dim: int = 8) -> None:
        super().__init__()
        h1 = max(16, input_dim)
        h2 = max(12, latent_dim + 4)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.ReLU(),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Linear(h2, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, h2),
            nn.ReLU(),
            nn.Linear(h2, h1),
            nn.ReLU(),
            nn.Linear(h1, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)

    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        recon = self.forward(x)
        return torch.mean((x - recon) ** 2, dim=-1)


class AutoencoderDetector:
    """Sklearn-compatible wrapper around PyTorch WirelessAutoencoder."""

    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 8,
        epochs: int = 60,
        lr: float = 1e-3,
        batch_size: int = 64,
        seed: int = 42,
    ) -> None:
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.seed = seed
        self.scaler = RobustScaler()
        self.model = WirelessAutoencoder(input_dim=input_dim, latent_dim=latent_dim)
        self.threshold: float = 1.0
        self.score_scale: float = 1.0
        self.loss_history: List[float] = []

    def fit(
        self,
        x_normal: np.ndarray,
        x_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        x_adv_noise: Optional[np.ndarray] = None,
    ) -> "AutoencoderDetector":
        """Train autoencoder strictly on normal data (plus optional adversarial clean samples)."""
        set_global_seed(self.seed)
        x_fit = x_normal if x_adv_noise is None else np.vstack([x_normal, x_adv_noise])
        x_scaled = np.clip(self.scaler.fit_transform(x_fit), -15.0, 15.0).astype(np.float32)

        tensor_x = torch.from_numpy(x_scaled)
        dataset = torch.utils.data.TensorDataset(tensor_x)
        loader = torch.utils.data.DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-5)
        loss_fn = nn.MSELoss()

        self.model.train()
        self.loss_history = []
        for _ in range(self.epochs):
            epoch_loss = 0.0
            for (batch_x,) in loader:
                optimizer.zero_grad()
                recon = self.model(batch_x)
                loss = loss_fn(recon, batch_x)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item()) * len(batch_x)
            self.loss_history.append(epoch_loss / max(1, len(tensor_x)))

        # Calibrate threshold using validation set if provided, else 95th percentile of normal MSE
        normal_errors = self.anomaly_score(x_normal)
        self.score_scale = float(max(np.std(normal_errors), 1e-4))
        if x_val is not None and y_val is not None and len(np.unique(y_val)) > 1:
            val_scores = self.anomaly_score(x_val)
            best_f1 = -1.0
            best_thr = float(np.percentile(normal_errors, 95))
            for q in np.linspace(50, 99.5, 60):
                thr = float(np.percentile(val_scores, q))
                preds = (val_scores >= thr).astype(int)
                score = f1_score(y_val, preds, zero_division=0)
                if score > best_f1:
                    best_f1 = score
                    best_thr = thr
            self.threshold = best_thr
        else:
            self.threshold = float(np.percentile(normal_errors, 95))
        return self

    def anomaly_score(self, x: np.ndarray) -> np.ndarray:
        """Compute per-sample MSE reconstruction error."""
        self.model.eval()
        x_scaled = np.clip(self.scaler.transform(x), -25.0, 25.0).astype(np.float32)
        with torch.no_grad():
            errs = self.model.reconstruction_error(torch.from_numpy(x_scaled))
        return errs.detach().cpu().numpy()

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Map reconstruction error around threshold into calibrated [0, 1] pseudo-probabilities."""
        scores = self.anomaly_score(x)
        z = np.clip((scores - self.threshold) / max(self.score_scale, 1e-4), -30.0, 30.0)
        p1 = 1.0 / (1.0 + np.exp(-z))
        return np.column_stack([1.0 - p1, p1])

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (self.anomaly_score(x) >= self.threshold).astype(int)


def f1_credible_interval(tn: int, fp: int, fn: int, tp: int, draws: int = 20_000) -> Tuple[float, float]:
    """95% interval for F1 from a Dirichlet posterior over the confusion matrix (Jeffreys prior).

    Unlike a bootstrap it does not collapse to zero width when a small test set has no errors.
    """
    p = np.random.default_rng(0).dirichlet(np.array([tn, fp, fn, tp]) + 0.5, size=draws)
    f1 = 2 * p[:, 3] / (2 * p[:, 3] + p[:, 1] + p[:, 2])
    return float(np.percentile(f1, 2.5)), float(np.percentile(f1, 97.5))


def evaluate_predictions(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
    df_meta: Optional[pd.DataFrame] = None,
) -> ModelEvaluation:
    """Compute full metrics plus false-positive / false-negative breakdown."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
    acc = float((tp + tn) / max(1, len(y_true)))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    roc = float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else 0.0
    pr = float(average_precision_score(y_true, y_score)) if len(np.unique(y_true)) > 1 else 0.0
    fpr = float(fp / max(1, fp + tn))
    fnr = float(fn / max(1, fn + tp))

    fn_by_type: Dict[str, int] = {}
    fp_mean_sinr: float | None = None
    fp_mean_ber: float | None = None
    if df_meta is not None:
        fn_mask = (y_true == 1) & (y_pred == 0)
        if "anomaly_type" in df_meta.columns and np.any(fn_mask):
            counts = df_meta.loc[fn_mask, "anomaly_type"].value_counts()
            fn_by_type = {str(k): int(v) for k, v in counts.items()}
        fp_mask = (y_true == 0) & (y_pred == 1)
        if np.any(fp_mask):
            if "sinr_db" in df_meta.columns:
                fp_mean_sinr = float(df_meta.loc[fp_mask, "sinr_db"].mean())
            if "ber" in df_meta.columns:
                fp_mean_ber = float(df_meta.loc[fp_mask, "ber"].mean())

    return ModelEvaluation(
        model_name=model_name,
        accuracy=acc,
        precision=prec,
        recall=rec,
        f1_score=f1,
        roc_auc=roc,
        pr_auc=pr,
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        fpr=fpr,
        fnr=fnr,
        threshold=float(threshold),
        fn_by_anomaly_type=fn_by_type,
        fp_mean_sinr_db=fp_mean_sinr,
        fp_mean_ber=fp_mean_ber,
        f1_ci95=f1_credible_interval(tn, fp, fn, tp),
    )


class AnomalyDetectionSuite:
    """Trains, tunes, evaluates, compares, and persists Phase 4 anomaly detectors."""

    def __init__(
        self,
        feature_columns: Optional[List[str]] = None,
        seed: int = 42,
    ) -> None:
        self.all_features = list(feature_columns or TELEMETRY_FEATURES)
        self.selected_features: List[str] = list(self.all_features)
        self.feature_importances: Dict[str, float] = {}
        self.seed = seed

        self.scaler = RobustScaler()
        self.models: Dict[str, Any] = {}
        self.evaluations: Dict[str, ModelEvaluation] = {}
        self.validation_evaluations: Dict[str, ModelEvaluation] = {}
        self.best_model_name: str = ""
        self.coverage: Optional[TrainingCoverage] = None
        self.tuning_summary: Dict[str, Any] = {}

    def select_features(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        top_k: Optional[int] = None,
        min_mi: float = 0.005,
    ) -> List[str]:
        """Rank features by Mutual Information on training set and select informative subset."""
        mi = mutual_info_classif(x_train, y_train, random_state=self.seed)
        ranked = sorted(zip(self.all_features, mi), key=lambda t: t[1], reverse=True)
        self.feature_importances = {name: float(score) for name, score in ranked}

        selected = [name for name, score in ranked if score >= min_mi]
        if top_k is not None:
            selected = [name for name, _ in ranked[:top_k]]
        if len(selected) < 5:
            selected = [name for name, _ in ranked[: min(10, len(ranked))]]
        self.selected_features = selected
        return self.selected_features

    def _subset_matrix(self, df: pd.DataFrame) -> np.ndarray:
        return df[self.selected_features].to_numpy(dtype=np.float64)

    def _oversampled(self, clf: Any) -> Pipeline:
        """Wrap a classifier so the minority class is oversampled only while fitting."""
        return Pipeline([("oversample", make_oversampler(self.selected_features, self.seed)), ("clf", clf)])

    @staticmethod
    def _search_summary(search: RandomizedSearchCV) -> Dict[str, Any]:
        """Best hyperparameters plus the leakage-free cross-validated F1 that chose them."""
        summary = {k.removeprefix("clf__"): v for k, v in search.best_params_.items()}
        summary["cv_f1_mean"] = float(search.best_score_)
        summary["cv_f1_std"] = float(search.cv_results_["std_test_score"][search.best_index_])
        return summary

    def fit_and_evaluate(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        tune_hyperparams: bool = True,
        save_artifacts: bool = True,
    ) -> Dict[str, ModelEvaluation]:
        """Train four detectors, select the best on validation, and report test metrics.

        `train_df` must be the raw imbalanced split. The supervised models oversample the
        minority class inside an imblearn Pipeline, i.e. separately in each CV training fold.
        """
        set_global_seed(self.seed)

        self.coverage = TrainingCoverage(train_df)

        # Feature selection strictly on training data
        x_mi = train_df[self.all_features].to_numpy(dtype=np.float64)
        y_mi = train_df["label"].to_numpy(dtype=int)
        self.select_features(x_mi, y_mi)

        x_train_raw = self._subset_matrix(train_df)
        y_train_raw = train_df["label"].to_numpy(dtype=int)
        x_train_normal = x_train_raw[y_train_raw == 0]

        x_val = self._subset_matrix(val_df)
        y_val = val_df["label"].to_numpy(dtype=int)

        # Fit scaler for models that benefit from scaled inputs (IF & AE handle or use scaled)
        self.scaler.fit(x_train_raw)
        x_train_norm_scaled = self.scaler.transform(x_train_normal)
        x_val_scaled = self.scaler.transform(x_val)

        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=self.seed)

        # 1. Random Forest (with optional hyperparameter tuning)
        if tune_hyperparams:
            rf_base = self._oversampled(RandomForestClassifier(random_state=self.seed, n_jobs=1))
            rf_search = RandomizedSearchCV(
                rf_base,
                param_distributions={
                    "clf__n_estimators": [120, 200, 300],
                    "clf__max_depth": [8, 12, 18, None],
                    "clf__min_samples_split": [2, 5, 10],
                    "clf__min_samples_leaf": [1, 2, 4],
                },
                n_iter=8,
                scoring="f1",
                cv=cv,
                random_state=self.seed,
                n_jobs=-1,
            )
            rf_search.fit(x_train_raw, y_train_raw)
            rf_model = rf_search.best_estimator_
            self.tuning_summary["RandomForest"] = self._search_summary(rf_search)
        else:
            rf_model = self._oversampled(
                RandomForestClassifier(n_estimators=200, max_depth=14, random_state=self.seed, n_jobs=-1)
            )
            rf_model.fit(x_train_raw, y_train_raw)
        self.models["RandomForest"] = rf_model

        # 2. XGBoost
        if tune_hyperparams:
            xgb_base = self._oversampled(
                XGBClassifier(eval_metric="logloss", random_state=self.seed, n_jobs=4)
            )
            xgb_search = RandomizedSearchCV(
                xgb_base,
                param_distributions={
                    "clf__n_estimators": [100, 180, 250],
                    "clf__max_depth": [3, 5, 7],
                    "clf__learning_rate": [0.05, 0.1, 0.2],
                    "clf__subsample": [0.8, 1.0],
                    "clf__colsample_bytree": [0.8, 1.0],
                },
                n_iter=8,
                scoring="f1",
                cv=cv,
                random_state=self.seed,
                n_jobs=1,
            )
            xgb_search.fit(x_train_raw, y_train_raw)
            xgb_model = xgb_search.best_estimator_
            self.tuning_summary["XGBoost"] = self._search_summary(xgb_search)
        else:
            xgb_model = self._oversampled(
                XGBClassifier(
                    n_estimators=180,
                    max_depth=5,
                    learning_rate=0.1,
                    eval_metric="logloss",
                    random_state=self.seed,
                    n_jobs=4,
                )
            )
            xgb_model.fit(x_train_raw, y_train_raw)
        self.models["XGBoost"] = xgb_model

        # 3. Isolation Forest (unsupervised, trained on normal traffic only)
        best_if = None
        best_if_f1 = -1.0
        best_if_thr = 0.0
        for contam in (0.03, 0.05, 0.10):
            iso = IsolationForest(
                n_estimators=200,
                contamination=contam,
                random_state=self.seed,
                n_jobs=-1,
            )
            iso.fit(x_train_norm_scaled)
            val_scores = -iso.decision_function(x_val_scaled)
            for q in np.linspace(55, 95, 25):
                thr = float(np.percentile(val_scores, q))
                preds = (val_scores >= thr).astype(int)
                sc = f1_score(y_val, preds, zero_division=0)
                if sc > best_if_f1:
                    best_if_f1 = sc
                    best_if = iso
                    best_if_thr = thr
                    self.tuning_summary["IsolationForest"] = {"contamination": contam, "threshold": thr}
        self.models["IsolationForest"] = {"model": best_if, "threshold": best_if_thr}

        # 4. PyTorch Autoencoder (unsupervised, trained on normal traffic only)
        ae = AutoencoderDetector(
            input_dim=len(self.selected_features),
            latent_dim=max(4, len(self.selected_features) // 3),
            epochs=55,
            lr=1e-3,
            seed=self.seed,
        )
        ae.fit(x_train_normal, x_val=x_val, y_val=y_val)
        self.models["Autoencoder"] = ae
        self.tuning_summary["Autoencoder"] = {
            "latent_dim": ae.latent_dim,
            "threshold": ae.threshold,
            "final_train_loss": ae.loss_history[-1] if ae.loss_history else None,
        }

        # Model selection uses the validation split only. The test split is scored
        # afterwards and never influences which model is reported as "best".
        self.validation_evaluations = self.evaluate_models(val_df)
        self.best_model_name = self.select_best_model(self.validation_evaluations)
        self.evaluations = self.evaluate_models(test_df)

        if save_artifacts:
            self.save()

        return self.evaluations

    def evaluate_models(self, df: pd.DataFrame) -> Dict[str, ModelEvaluation]:
        """Score every trained model on one labelled split."""
        y = df["label"].to_numpy(dtype=int)
        x = self._subset_matrix(df)
        iso = self.models["IsolationForest"]
        ae: AutoencoderDetector = self.models["Autoencoder"]
        scored = {
            "RandomForest": (self.models["RandomForest"].predict_proba(x)[:, 1], 0.5),
            "XGBoost": (self.models["XGBoost"].predict_proba(x)[:, 1], 0.5),
            "IsolationForest": (-iso["model"].decision_function(self.scaler.transform(x)), iso["threshold"]),
            "Autoencoder": (ae.anomaly_score(x), ae.threshold),
        }
        return {
            name: evaluate_predictions(name, y, (scores >= thr).astype(int), scores, thr, df)
            for name, (scores, thr) in scored.items()
        }

    @staticmethod
    def select_best_model(validation_evaluations: Dict[str, ModelEvaluation]) -> str:
        """Pick the model with the highest validation F1, breaking ties on PR-AUC, then ROC-AUC."""
        return max(
            validation_evaluations,
            key=lambda m: (
                validation_evaluations[m].f1_score,
                validation_evaluations[m].pr_auc,
                validation_evaluations[m].roc_auc,
            ),
        )

    def predict_with_model(self, model_name: str, df_or_x: pd.DataFrame | np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (binary_predictions, continuous_anomaly_scores_0_to_1) for a named model."""
        if isinstance(df_or_x, pd.DataFrame):
            # Apply identical feature sanitization/clipping used during dataset preprocessing
            df_clean = df_or_x.copy()
            df_clean.replace([np.inf, -np.inf], np.nan, inplace=True)
            bounds = {
                "ber": (0.0, 0.5),
                "ser": (0.0, 1.0),
                "llr_low_conf_ratio": (0.0, 1.0),
                "evm_pct": (0.0, 5000.0),
                "rx_power_norm": (0.0, 1000.0),
                "rx_amp_std": (0.0, 1000.0),
                "rx_iq_kurtosis": (-10.0, 100.0),
                "llr_mean_abs": (0.0, 1e5),
                "llr_std_abs": (0.0, 1e5),
                "llr_min_abs": (0.0, 1e5),
            }
            for col, (lo, hi) in bounds.items():
                if col in df_clean.columns:
                    df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce").fillna(0.0).clip(lo, hi)
            x = df_clean[self.selected_features].to_numpy(dtype=np.float64)
        else:
            x = np.asarray(df_or_x, dtype=np.float64)

        # Guarantee finite values well within float32 range required by scikit-learn trees
        x = np.nan_to_num(x, nan=0.0, posinf=1e12, neginf=-1e12)
        x = np.clip(x, -1e12, 1e12)

        if model_name in ("RandomForest", "XGBoost"):
            probs = self.models[model_name].predict_proba(x)[:, 1]
            return (probs >= 0.5).astype(int), probs
        if model_name == "IsolationForest":
            iso_obj = self.models["IsolationForest"]
            x_s = self.scaler.transform(x)
            raw_score = -iso_obj["model"].decision_function(x_s)
            preds = (raw_score >= iso_obj["threshold"]).astype(int)
            probs = 1.0 / (1.0 + np.exp(-np.clip((raw_score - iso_obj["threshold"]) * 5.0, -30.0, 30.0)))
            return preds, probs
        if model_name == "Autoencoder":
            ae: AutoencoderDetector = self.models["Autoencoder"]
            probs = ae.predict_proba(x)[:, 1]
            preds = ae.predict(x)
            return preds, probs
        raise ValueError(f"Unknown model '{model_name}'.")

    def save(self, directory: Path | None = None) -> Path:
        """Persist trained models, scaler, selected features, and evaluation report."""
        ensure_project_dirs()
        out_dir = directory or MODELS_DIR
        out_dir.mkdir(parents=True, exist_ok=True)

        bundle_path = out_dir / "anomaly_detection_suite.joblib"
        joblib.dump(self, bundle_path)

        # Also save torch weights separately for transparency
        if "Autoencoder" in self.models:
            torch.save(self.models["Autoencoder"].model.state_dict(), out_dir / "autoencoder_weights.pt")

        report = {
            "best_model": self.best_model_name,
            "best_model_selected_on": "validation split (F1, then PR-AUC, then ROC-AUC)",
            "selected_features": self.selected_features,
            "feature_importances_mi": self.feature_importances,
            "tuning_summary": self.tuning_summary,
            "validation_evaluations": {k: v.to_dict() for k, v in self.validation_evaluations.items()},
            "evaluations": {k: v.to_dict() for k, v in self.evaluations.items()},
        }
        (RESULTS_DIR / "phase4_model_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return bundle_path

    @classmethod
    def load(cls, path: Path | None = None) -> "AnomalyDetectionSuite":
        bundle_path = path or (MODELS_DIR / "anomaly_detection_suite.joblib")
        return joblib.load(bundle_path)
