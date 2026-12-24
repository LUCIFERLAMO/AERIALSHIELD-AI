"""Unit tests for Phase 3 dataset generation and preprocessing."""

from src.datasets import OBSERVABLE_FEATURES, WirelessDatasetGenerator


def test_dataset_generation_and_preprocessing() -> None:
    gen = WirelessDatasetGenerator(seed=99)
    raw = gen.generate_raw_dataframe(n_normal=30, n_abnormal=15)
    assert len(raw) == 45
    assert set(raw["label"].unique()) == {0, 1}

    clean = gen.preprocess_dataframe(raw)
    assert not clean[OBSERVABLE_FEATURES].isna().any().any()

    balanced = gen.balance_training_split(clean, seed=99)
    assert (balanced["label"] == 0).sum() == (balanced["label"] == 1).sum()
