"""Shared fixtures."""

import pytest

from src.evaluation import experiments


@pytest.fixture(autouse=True)
def isolated_experiment_history(tmp_path, monkeypatch):
    """Send experiment records to a temp file so tests never touch the real history."""
    history = tmp_path / "experiment_history.jsonl"
    monkeypatch.setattr(experiments, "HISTORY_FILE", history)
    return history
