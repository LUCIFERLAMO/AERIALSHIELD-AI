"""Streamlit dashboard tests driven through AppTest."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.config import EXPERIMENTS_DIR
from src.dashboard import app as dashboard_app


def test_dashboard_module_imports_cleanly() -> None:
    assert callable(dashboard_app.main)
    suite, shield = dashboard_app.load_backend_models()
    assert suite is not None
    assert shield is not None


def _open_dashboard() -> AppTest:
    at = AppTest.from_file(Path(dashboard_app.__file__).resolve(), default_timeout=120).run()
    assert len(at.exception) == 0
    return at


def _button(at: AppTest, text: str):
    return next(b for b in at.button if text in b.label)


def _slider(at: AppTest, text: str):
    return next(s for s in at.slider if s.label.startswith(text))


def test_dashboard_extreme_simulation_logs_to_temp_history(isolated_experiment_history) -> None:
    real_history = EXPERIMENTS_DIR / "experiment_history.jsonl"
    before = real_history.read_bytes()
    at = _open_dashboard()
    _slider(at, "Carrier Frequency").set_value(28.0)
    _slider(at, "Tx Power").set_value(0.0)
    _slider(at, "Tx–Rx Distance").set_value(1000.0)
    next(c for c in at.checkbox if "Obstacles" in c.label).set_value(True)
    _slider(at, "Number of Interferers").set_value(3)
    at.run()
    _button(at, "Run Wireless Simulation").click().run()
    assert len(at.exception) == 0
    assert len(at.error) == 0
    assert any("Out of training range" in w.value for w in at.warning)
    assert "dashboard_simulation" in isolated_experiment_history.read_text(encoding="utf-8")
    assert real_history.read_bytes() == before


def test_dashboard_default_link_is_in_training_range() -> None:
    at = _open_dashboard()
    _button(at, "Run Wireless Simulation").click().run()
    assert len(at.exception) == 0
    assert not any("Out of training range" in w.value for w in at.warning)


def test_dashboard_retrain_regenerates_all_phases(monkeypatch) -> None:
    calls = []

    class _Suite:
        best_model_name = "XGBoost"

    monkeypatch.setattr(
        "src.evaluation.experiments.retrain_security_stack",
        lambda seed: calls.append("stack") or {"suite": _Suite()},
    )
    monkeypatch.setattr("src.evaluation.visualization.generate_model_figures", lambda: calls.append("figures"))
    at = _open_dashboard()
    _button(at, "Retrain Models").click().run()
    assert len(at.exception) == 0
    assert calls == ["stack", "figures"]
    assert any("Phase 4, 5 and 6 results regenerated" in s.value for s in at.success)
