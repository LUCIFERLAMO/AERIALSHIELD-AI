"""End-to-end integration tests verifying saved artifacts and regenerated reports."""

import json
from pathlib import Path

import pytest

from src.config import DATA_PROCESSED_DIR, DATA_RAW_DIR, FIGURES_DIR, MODELS_DIR, RESULTS_DIR
from src.datasets import WirelessDatasetGenerator
from src.evaluation import experiments


def test_saved_pipeline_artifacts_exist_and_valid() -> None:
    assert (DATA_RAW_DIR / "wireless_dataset_raw.parquet").exists()
    assert (DATA_RAW_DIR / "wireless_dataset_raw.csv").exists()
    assert (DATA_PROCESSED_DIR / "wireless_dataset_train.parquet").exists()
    assert (DATA_PROCESSED_DIR / "wireless_dataset_test.parquet").exists()
    assert (MODELS_DIR / "anomaly_detection_suite.joblib").exists()
    assert (MODELS_DIR / "defensive_shield.joblib").exists()

    p4 = json.loads((RESULTS_DIR / "phase4_model_comparison.json").read_text(encoding="utf-8"))
    p5 = json.loads((RESULTS_DIR / "phase5_adversarial_results.json").read_text(encoding="utf-8"))
    p6 = json.loads((RESULTS_DIR / "phase6_defense_results.json").read_text(encoding="utf-8"))
    assert "RandomForest" in p4["evaluations"]
    assert len(p5["evasion_results"]) > 0
    assert len(p6["evasion_defense_comparison"]) > 0

    for fig in (
        "phase1_ber_curves.png",
        "phase2_environment_comparison.png",
        "phase3_dataset_eda.png",
        "phase4_model_comparison.png",
        "phase5_adversarial_impact.png",
        "phase6_defense_comparison.png",
        "feature_ablation.png",
    ):
        assert (FIGURES_DIR / fig).exists()


@pytest.fixture()
def output_dirs(tmp_path, monkeypatch) -> Path:
    """Redirect every module that writes results or models to a temp dir."""
    for module in (
        "src.adversarial_security.attacks",
        "src.anomaly_detection.detector",
        "src.defenses.defensive_suite",
        "src.evaluation.ablation",
        "src.evaluation.clean_links",
        "src.evaluation.experiments",
    ):
        monkeypatch.setattr(f"{module}.RESULTS_DIR", tmp_path)
    for module in ("src.anomaly_detection.detector", "src.defenses.defensive_suite"):
        monkeypatch.setattr(f"{module}.MODELS_DIR", tmp_path)
    monkeypatch.setattr("src.evaluation.experiments.DATA_PROCESSED_DIR", tmp_path)
    return tmp_path


def test_retrain_writes_consistent_phase_4_5_6_reports(output_dirs, monkeypatch) -> None:
    gen = WirelessDatasetGenerator(seed=11)
    df = gen.preprocess_dataframe(gen.generate_raw_dataframe(n_normal=120, n_abnormal=60))
    for split, part in (("train", df[:110]), ("val", df[110:145]), ("test", df[145:])):
        part.reset_index(drop=True).to_parquet(output_dirs / f"wireless_dataset_{split}.parquet")
    # The ablation and clean-link check have their own tests; stub them to keep this one fast
    monkeypatch.setattr(experiments, "run_feature_ablation", lambda *a, **k: {})
    monkeypatch.setattr(experiments, "run_clean_link_check", lambda *a, **k: {})

    experiments.retrain_security_stack(seed=11, tune_hyperparams=False)
    p4, p5, p6 = (
        json.loads((output_dirs / name).read_text(encoding="utf-8"))
        for name in ("phase4_model_comparison.json", "phase5_adversarial_results.json", "phase6_defense_results.json")
    )
    assert p4["best_model"] in p4["validation_evaluations"]
    # Phase 5 attacked exactly the models Phase 4 reports
    for r in p5["evasion_results"]:
        assert r["clean_f1"] == pytest.approx(p4["evaluations"][r["target_model"]]["f1_score"])
    spoofs = {r["epsilon"] for r in p5["evasion_results"] if r["attack_name"] == "Telemetry_Spoofing"}
    assert {0.85, 0.95, 1.0} <= spoofs
    scenarios = {r["scenario"] for r in p6["evasion_defense_comparison"]}
    assert {"Telemetry_Spoof_1.00", "Replay_Random", "Replay_Matched", "Replay_Full"} <= scenarios
