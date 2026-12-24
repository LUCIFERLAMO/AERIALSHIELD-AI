"""Unit and integration tests for Phases 4, 5, and 6 ML & security modules."""

import numpy as np
import pandas as pd

from src.adversarial_security import AdversarialSecurityEvaluator
from src.anomaly_detection import AnomalyDetectionSuite, ModelEvaluation
from src.datasets import WirelessDatasetGenerator
from src.defenses import (
    DefensiveShield,
    engineer_robust_features,
    sanitize_poisoned_training_data,
    validate_physical_inputs,
)


def test_ml_security_and_defense_pipeline_compact() -> None:
    gen = WirelessDatasetGenerator(seed=77)
    df = gen.preprocess_dataframe(gen.generate_raw_dataframe(n_normal=90, n_abnormal=45))
    train_df = df.iloc[:90].reset_index(drop=True)
    val_df = df.iloc[90:112].reset_index(drop=True)
    test_df = df.iloc[112:].reset_index(drop=True)
    train_bal = gen.balance_training_split(train_df, seed=77)

    suite = AnomalyDetectionSuite(seed=77)
    evals = suite.fit_and_evaluate(
        train_df, val_df, test_df, tune_hyperparams=False, save_artifacts=False
    )
    assert set(evals.keys()) == {"RandomForest", "XGBoost", "IsolationForest", "Autoencoder"}
    assert suite.best_model_name == suite.select_best_model(suite.validation_evaluations)
    assert evals[suite.best_model_name].f1_score >= 0.75

    # Phase 5 evasion check
    adv = AdversarialSecurityEvaluator(suite, seed=77)
    ev = adv.run_evasion_suite(train_df, test_df, epsilons=(0.75,))
    assert len(ev) >= 4

    # Phase 6 physical input validation catches spoofed RSSI < Rx power and contradictory BER/SINR
    spoof_df = test_df.iloc[:2].copy().reset_index(drop=True)
    spoof_df.loc[0, "rssi_dbm"] = spoof_df.loc[0, "rx_power_dbm"] - 10.0
    spoof_df.loc[1, "sinr_db"] = -15.0
    spoof_df.loc[1, "ber"] = 0.0001
    flags, reasons = validate_physical_inputs(spoof_df)
    assert bool(flags[0]) and bool(flags[1])
    assert len(reasons[0]) > 0

    # Robust features
    feat_df = engineer_robust_features(test_df)
    assert "ber_sinr_mismatch" in feat_df.columns

    # Sanitizer reduces poisoned samples
    cols = suite.selected_features
    x_tb = train_bal[cols].to_numpy(dtype=np.float64)
    y_tb = train_bal["label"].to_numpy(dtype=int).copy()
    abn = np.where(y_tb == 1)[0]
    y_tb[abn[: max(1, len(abn) // 3)]] = 0
    _, _, removed = sanitize_poisoned_training_data(x_tb, y_tb)
    assert removed > 0

    # DefensiveShield end-to-end
    shield = DefensiveShield(seed=77).fit(suite, train_df, val_df)
    preds, probs, _, _ = shield.predict_with_safeguards(test_df)
    assert len(preds) == len(test_df)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def _evaluation(name: str, f1: float, pr_auc: float = 0.9, roc_auc: float = 0.9) -> ModelEvaluation:
    return ModelEvaluation(
        model_name=name, accuracy=f1, precision=f1, recall=f1, f1_score=f1, roc_auc=roc_auc, pr_auc=pr_auc,
        tn=0, fp=0, fn=0, tp=0, fpr=0.0, fnr=0.0, threshold=0.5,
        fn_by_anomaly_type={}, fp_mean_sinr_db=None, fp_mean_ber=None,
    )


def test_best_model_is_chosen_on_validation_metrics() -> None:
    val = {"A": _evaluation("A", 0.90), "B": _evaluation("B", 0.80)}
    assert AnomalyDetectionSuite.select_best_model(val) == "A"
    tied = {"A": _evaluation("A", 0.90, pr_auc=0.91), "B": _evaluation("B", 0.90, pr_auc=0.95)}
    assert AnomalyDetectionSuite.select_best_model(tied) == "B"
