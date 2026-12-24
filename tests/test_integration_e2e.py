"""End-to-end integration tests verifying saved artifacts, reports, and dashboard."""

import json

from src.config import DATA_PROCESSED_DIR, DATA_RAW_DIR, FIGURES_DIR, MODELS_DIR, RESULTS_DIR
from src.dashboard import app as dashboard_app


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
    ):
        assert (FIGURES_DIR / fig).exists()


def test_dashboard_module_imports_cleanly() -> None:
    assert callable(dashboard_app.main)
    suite, shield = dashboard_app.load_backend_models()
    assert suite is not None
    assert shield is not None


def test_dashboard_extreme_simulation_runs_without_errors() -> None:
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app_path = Path(dashboard_app.__file__).resolve()
    at = AppTest.from_file(app_path, default_timeout=45)
    at.run()
    assert len(at.exception) == 0
    at.slider[0].set_value(28.0)
    at.slider[1].set_value(0.0)
    at.slider[3].set_value(1000.0)
    at.checkbox[1].set_value(True)
    at.slider[5].set_value(3)
    at.run()
    at.button[0].click().run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
