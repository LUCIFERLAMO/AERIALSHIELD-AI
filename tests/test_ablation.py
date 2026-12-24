"""Feature provenance must stay complete and the ablation must exclude ground-truth features."""

import numpy as np
import pytest

from src.anomaly_detection.detector import f1_credible_interval
from src.config import EnvironmentConfig, InterfererSpec
from src.datasets import FEATURE_PROVENANCE, TELEMETRY_FEATURES, features_from
from src.environment import WirelessEnvironmentSimulator
from src.evaluation.ablation import ABLATION_FEATURE_SETS, RX_AMP_CV


def test_every_feature_has_a_provenance() -> None:
    assert set(FEATURE_PROVENANCE) == set(TELEMETRY_FEATURES)
    assert set(FEATURE_PROVENANCE.values()) == {"config", "receiver", "reference", "ground_truth"}


@pytest.mark.parametrize("name", ["no_ground_truth", "receiver_only", "link_config_only"])
def test_reduced_feature_sets_contain_no_ground_truth(name) -> None:
    assert not set(ABLATION_FEATURE_SETS[name]) & set(features_from("ground_truth"))
    if name == "receiver_only":
        assert not set(ABLATION_FEATURE_SETS[name]) & set(features_from("reference"))
        assert RX_AMP_CV in ABLATION_FEATURE_SETS[name]


def test_snr_minus_sinr_is_an_interference_oracle() -> None:
    """Documents why this feature is ground truth: it is zero exactly when no interferer exists."""
    env = WirelessEnvironmentSimulator()
    clean = env.simulate(EnvironmentConfig(seed=1)).to_feature_dict()
    jam = InterfererSpec(tx_power_dbm=10.0, distance_m=300.0)
    jammed = env.simulate(EnvironmentConfig(seed=1, interferers=[jam])).to_feature_dict()
    assert abs(clean["snr_minus_sinr_db"]) < 1e-9
    assert jammed["snr_minus_sinr_db"] > 1.0


def test_f1_interval_is_not_degenerate_without_errors() -> None:
    lo, hi = f1_credible_interval(225, 0, 0, 75)
    assert 0.9 < lo < hi <= 1.0
    assert np.isclose(f1_credible_interval(50, 5, 5, 40)[0], 0.79, atol=0.05)
