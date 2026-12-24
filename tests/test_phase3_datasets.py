"""Unit tests for Phase 3 dataset generation and preprocessing."""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import EnvironmentConfig, InterfererSpec
from src.datasets import ANOMALY_TYPES, TELEMETRY_FEATURES, WirelessDatasetGenerator
from src.datasets.coverage import TrainingCoverage
from src.datasets.dataset_generator import REQUIRED_SINR_DB
from src.environment import WirelessEnvironmentSimulator


def test_dataset_generation_and_preprocessing() -> None:
    gen = WirelessDatasetGenerator(seed=99)
    raw = gen.generate_raw_dataframe(n_normal=30, n_abnormal=15)
    assert len(raw) == 45
    assert set(raw["label"].unique()) == {0, 1}

    clean = gen.preprocess_dataframe(raw)
    assert not clean[TELEMETRY_FEATURES].isna().any().any()

    balanced = gen.balance_training_split(clean, seed=99)
    assert (balanced["label"] == 0).sum() == (balanced["label"] == 1).sum()


def test_link_settings_do_not_depend_on_the_label() -> None:
    """Both classes share one link distribution, so settings alone must not reveal the label."""
    gen = WirelessDatasetGenerator(seed=5)
    rng = np.random.default_rng(5)
    normal = [gen._sample_normal_config(rng, i) for i in range(400)]
    abnormal = [gen._sample_anomaly_config(rng, ANOMALY_TYPES[1 + i % 5], i) for i in range(400)]
    for field in ("tx_power_dbm", "distance_m", "tx_gain_dbi", "rx_gain_dbi", "bandwidth_mhz"):
        a, b = ([getattr(c, field) for c in group] for group in (normal, abnormal))
        assert ks_2samp(a, b).pvalue > 0.01, field


def test_normal_links_are_planned_to_work() -> None:
    gen = WirelessDatasetGenerator(seed=6)
    rng = np.random.default_rng(6)
    for i in range(100):
        cfg = gen._sample_normal_config(rng, i)
        assert gen._planned_sinr_db(cfg) >= REQUIRED_SINR_DB[cfg.modulation]


def test_training_coverage_warns_only_outside_the_range() -> None:
    gen = WirelessDatasetGenerator(seed=7)
    train = gen.preprocess_dataframe(gen.generate_raw_dataframe(n_normal=250, n_abnormal=5))
    coverage = TrainingCoverage(train)
    assert not any(coverage.check(train[train["label"] == 0]))

    def _warnings(**kwargs) -> str:
        row = WirelessEnvironmentSimulator().simulate(EnvironmentConfig(**kwargs)).to_feature_dict()
        return "; ".join(coverage.check(pd.DataFrame([row]))[0])

    assert _warnings(distance_m=120.0) == ""
    jammer = InterfererSpec(tx_power_dbm=30.0, distance_m=20.0)
    assert _warnings(distance_m=120.0, interferers=[jammer]) == ""  # attacks are not "out of range"
    assert "Carrier frequency" in _warnings(carrier_freq_ghz=28.0)
    assert "Tx power" in _warnings(tx_power_dbm=0.0)
