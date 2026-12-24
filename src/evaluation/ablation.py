"""Feature-provenance ablation: how much of the detection result is simulator ground truth?

Retrains and retunes the full detector suite on feature sets a real receiver could
progressively justify, using the same splits, and stores the comparison.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.anomaly_detection import AnomalyDetectionSuite
from src.config import RESULTS_DIR, ensure_project_dirs
from src.datasets import TELEMETRY_FEATURES, features_from

# Scale-free amplitude spread. The ground-truth normalization cancels in this ratio, so a
# receiver can compute it from raw samples without knowing the desired-signal power.
RX_AMP_CV = "rx_amp_cv"

ABLATION_FEATURE_SETS: Dict[str, List[str]] = {
    "all_features": list(TELEMETRY_FEATURES),
    "no_ground_truth": features_from("config", "receiver", "reference") + [RX_AMP_CV],
    "receiver_only": features_from("config", "receiver") + [RX_AMP_CV],
    # Control: link settings alone should carry no label information (ROC-AUC near 0.5)
    "link_config_only": features_from("config"),
}
DEGRADED_BER = 1e-3


def add_receiver_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the receiver-computable rx_amp_cv column."""
    out = df.copy()
    out[RX_AMP_CV] = out["rx_amp_std"] / np.sqrt(np.maximum(out["rx_power_norm"], 1e-12))
    return out


def run_feature_ablation(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    seed: int = 42,
    tune_hyperparams: bool = True,
    save: bool = True,
) -> Dict[str, Any]:
    """Train all four detectors on every feature set; report validation-selected test metrics."""
    train, val, test = (add_receiver_features(d) for d in (train_df, val_df, test_df))
    y = test["label"].to_numpy()
    # Anomalies that actually damage the link, as opposed to an emitter that is merely present
    harmful = (y == 1) & (test["ber"].to_numpy() > DEGRADED_BER)

    report: Dict[str, Any] = {}
    for name, features in ABLATION_FEATURE_SETS.items():
        suite = AnomalyDetectionSuite(feature_columns=features, seed=seed)
        evals = suite.fit_and_evaluate(train, val, test, tune_hyperparams=tune_hyperparams, save_artifacts=False)
        pred, _ = suite.predict_with_model(suite.best_model_name, test)
        report[name] = {
            "features": features,
            "best_model": suite.best_model_name,
            "best_model_test": evals[suite.best_model_name].to_dict(),
            "recall_by_anomaly_type": {
                str(t): float(np.mean(pred[(test["anomaly_type"] == t).to_numpy()]))
                for t in sorted(test.loc[y == 1, "anomaly_type"].unique())
            },
            "recall_on_degraded_links": float(np.mean(pred[harmful])) if harmful.any() else None,
            "degraded_link_count": int(harmful.sum()),
            "all_models_test": {
                m: {k: getattr(e, k) for k in ("precision", "recall", "f1_score", "roc_auc", "fpr")}
                for m, e in evals.items()
            },
        }
    if save:
        ensure_project_dirs()
        (RESULTS_DIR / "feature_ablation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
