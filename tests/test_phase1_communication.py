"""Unit tests for Phase 1 NVIDIA Sionna PHY simulator."""

import numpy as np
import pytest

from src.communication import SionnaPhySimulator, theoretical_awgn_ber


def test_constellation_unit_energy_and_reproducibility() -> None:
    sim1 = SionnaPhySimulator(modulation="16QAM", demapping_method="app", seed=123)
    sim2 = SionnaPhySimulator(modulation="16QAM", demapping_method="app", seed=123)

    res1 = sim1.run(ebno_db=8.0, batch_size=8, num_symbols_per_batch=256, seed=123, return_arrays=True)
    res2 = sim2.run(ebno_db=8.0, batch_size=8, num_symbols_per_batch=256, seed=123, return_arrays=True)

    assert res1.ber == res2.ber
    assert np.allclose(res1.arrays["rx_symbols"], res2.arrays["rx_symbols"])
    tx_power = float(np.mean(np.abs(res1.arrays["tx_symbols"]) ** 2))
    assert np.isclose(tx_power, 1.0, atol=0.1)


def test_qpsk_ber_matches_theory_and_decreases_with_ebno() -> None:
    sim = SionnaPhySimulator(modulation="QPSK", demapping_method="app", seed=42)
    low = sim.run(ebno_db=2.0, batch_size=32, num_symbols_per_batch=512, seed=42)
    high = sim.run(ebno_db=8.0, batch_size=32, num_symbols_per_batch=512, seed=42)

    assert high.ber < low.ber
    assert abs(low.ber - theoretical_awgn_ber(2.0, "QPSK")) < 0.015


def test_app_and_maxlog_demappers_on_64qam() -> None:
    app_sim = SionnaPhySimulator(modulation="64QAM", demapping_method="app", seed=7)
    max_sim = SionnaPhySimulator(modulation="64QAM", demapping_method="maxlog", seed=7)

    r_app = app_sim.run(ebno_db=6.0, batch_size=16, num_symbols_per_batch=512, seed=7)
    r_max = max_sim.run(ebno_db=6.0, batch_size=16, num_symbols_per_batch=512, seed=7)

    assert 0.0 <= r_app.ber <= 0.5
    assert 0.0 <= r_max.ber <= 0.5
    assert r_app.llr_mean_abs >= r_max.llr_mean_abs * 0.9


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        SionnaPhySimulator(modulation="256QAM")
    with pytest.raises(ValueError):
        SionnaPhySimulator(demapping_method="invalid")
    sim = SionnaPhySimulator()
    with pytest.raises(ValueError):
        sim.run(ebno_db=5.0, batch_size=0)
