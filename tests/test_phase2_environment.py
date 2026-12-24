"""Unit tests for Phase 2 propagation, interference, and combined environment."""

import pytest

from src.config import EnvironmentConfig, InterfererSpec, ObstacleSpec
from src.environment import WirelessEnvironmentSimulator
from src.propagation import compute_fspl_db, compute_obstacle_loss_db, compute_propagation_loss


def test_fspl_increases_with_distance_and_frequency() -> None:
    pl_near = compute_fspl_db(50.0, 3.5)
    pl_far = compute_fspl_db(500.0, 3.5)
    pl_mmwave = compute_fspl_db(50.0, 28.0)

    # 10x distance => +20 dB FSPL
    assert abs((pl_far - pl_near) - 20.0) < 1e-4
    assert pl_mmwave > pl_near


def test_obstacle_attenuation_ordering() -> None:
    glass = compute_obstacle_loss_db([ObstacleSpec("glass", 1)], 3.5)
    brick = compute_obstacle_loss_db([ObstacleSpec("brick", 1)], 3.5)
    concrete = compute_obstacle_loss_db([ObstacleSpec("concrete", 1)], 3.5)
    metal = compute_obstacle_loss_db([ObstacleSpec("metal", 1)], 3.5)

    assert 0.0 < glass < brick < concrete < metal


def test_jammer_spikes_rssi_and_degrades_sinr_and_ber() -> None:
    env = WirelessEnvironmentSimulator()
    clean_cfg = EnvironmentConfig(distance_m=100.0, carrier_freq_ghz=3.5, modulation="16QAM", seed=42)
    jam_cfg = EnvironmentConfig(
        distance_m=100.0,
        carrier_freq_ghz=3.5,
        modulation="16QAM",
        interferers=[InterfererSpec("Jammer", tx_power_dbm=25.0, distance_m=45.0, waveform="awgn_barrage")],
        seed=42,
    )

    clean = env.simulate(clean_cfg)
    jammed = env.simulate(jam_cfg)

    assert jammed.interference.rssi_dbm > clean.interference.rssi_dbm + 3.0
    assert jammed.interference.sinr_db < clean.interference.sinr_db - 10.0
    assert jammed.phy.ber > clean.phy.ber


def test_invalid_propagation_args() -> None:
    with pytest.raises(ValueError):
        compute_fspl_db(-5.0, 3.5)
    with pytest.raises(ValueError):
        compute_propagation_loss(100.0, 3.5, 20.0, path_loss_exponent=1.0)


def test_extreme_parameter_boundaries_stay_finite() -> None:
    import numpy as np

    env = WirelessEnvironmentSimulator()
    # 1. Extreme high SNR (min distance, max Tx power/gain)
    high_snr = EnvironmentConfig(
        carrier_freq_ghz=0.9,
        bandwidth_mhz=10.0,
        tx_power_dbm=40.0,
        tx_gain_dbi=20.0,
        rx_gain_dbi=20.0,
        rx_noise_figure_db=2.0,
        distance_m=5.0,
        modulation="64QAM",
        seed=42,
    )
    # 2. Extreme low SINR (28 GHz, 1000 m, 5 metal walls, 3 close max-power jammers)
    extreme_jam = EnvironmentConfig(
        carrier_freq_ghz=28.0,
        bandwidth_mhz=80.0,
        tx_power_dbm=0.0,
        tx_gain_dbi=0.0,
        rx_gain_dbi=0.0,
        rx_noise_figure_db=15.0,
        distance_m=1000.0,
        is_los=False,
        shadowing_std_db=8.0,
        obstacles=[ObstacleSpec("metal", 5, 2.5)],
        interferers=[
            InterfererSpec("J1", 40.0, 5.0, 1.0, "awgn_barrage"),
            InterfererSpec("J2", 40.0, 5.0, 1.0, "pulsed_jammer", 0.1),
            InterfererSpec("J3", 40.0, 5.0, 1.0, "tone_jammer"),
        ],
        modulation="64QAM",
        seed=42,
    )
    for cfg in (high_snr, extreme_jam):
        fd = env.simulate(cfg).to_feature_dict()
        for k, v in fd.items():
            if isinstance(v, float):
                assert np.isfinite(v), f"Non-finite {k}={v}"
