"""Phase 2: Co-channel interference, jamming power budget, and baseband waveforms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch

from src.config import InterfererSpec
from src.propagation.channel_models import compute_obstacle_loss_db, compute_propagation_loss


@dataclass
class InterfererContribution:
    """Power contribution of a single interferer at the victim receiver."""

    name: str
    rx_interference_dbm: float
    effective_interference_mw: float
    waveform: str
    duty_cycle: float


@dataclass
class InterferenceResult:
    """Aggregate interference budget and SINR/RSSI computation."""

    total_interference_mw: float
    total_interference_dbm: float
    sinr_db: float
    rssi_dbm: float
    interference_to_signal_ratio: float
    contributions: List[InterfererContribution]


def _dbm_to_mw(dbm: float) -> float:
    return float(10.0 ** (dbm / 10.0))


def _mw_to_dbm(mw: float) -> float:
    if mw <= 1e-30:
        return -300.0
    return float(10.0 * np.log10(mw))


def compute_interference_budget(
    rx_signal_power_dbm: float,
    thermal_noise_dbm: float,
    carrier_freq_ghz: float,
    rx_gain_dbi: float,
    interferers: Iterable[InterfererSpec],
    rng: np.random.Generator | None = None,
) -> InterferenceResult:
    """Compute received interference power, SINR, and wideband RSSI."""
    contributions: List[InterfererContribution] = []
    total_i_mw = 0.0

    for idx, intf in enumerate(interferers):
        if not (0.0 <= intf.frequency_overlap <= 1.0):
            raise ValueError("Interferer frequency_overlap must be in [0, 1].")
        if not (0.0 < intf.duty_cycle <= 1.0):
            raise ValueError("Interferer duty_cycle must be in (0, 1].")

        # Interferer propagates via FSPL + any obstacles on its path to the victim Rx
        prop = compute_propagation_loss(
            distance_m=intf.distance_m,
            carrier_freq_ghz=carrier_freq_ghz,
            tx_power_dbm=intf.tx_power_dbm,
            tx_gain_dbi=0.0,
            rx_gain_dbi=rx_gain_dbi,
            is_los=(len(intf.obstacles) == 0),
            obstacles=intf.obstacles,
            rng=rng,
        )
        eff_mw = _dbm_to_mw(prop.rx_power_dbm) * float(intf.frequency_overlap) * float(intf.duty_cycle)
        total_i_mw += eff_mw
        contributions.append(
            InterfererContribution(
                name=intf.name or f"Interferer-{idx+1}",
                rx_interference_dbm=prop.rx_power_dbm,
                effective_interference_mw=eff_mw,
                waveform=intf.waveform,
                duty_cycle=intf.duty_cycle,
            )
        )

    rx_sig_mw = _dbm_to_mw(rx_signal_power_dbm)
    noise_mw = _dbm_to_mw(thermal_noise_dbm)

    sinr_lin = rx_sig_mw / max(noise_mw + total_i_mw, 1e-30)
    sinr_db = float(10.0 * np.log10(sinr_lin))
    rssi_dbm = _mw_to_dbm(rx_sig_mw + total_i_mw + noise_mw)
    total_i_dbm = _mw_to_dbm(total_i_mw)
    isr = float(total_i_mw / max(rx_sig_mw, 1e-30))

    return InterferenceResult(
        total_interference_mw=float(total_i_mw),
        total_interference_dbm=total_i_dbm,
        sinr_db=sinr_db,
        rssi_dbm=rssi_dbm,
        interference_to_signal_ratio=isr,
        contributions=contributions,
    )


def generate_baseband_interference(
    shape: Tuple[int, int],
    rx_signal_power_dbm: float,
    interferers: Iterable[InterfererSpec],
    contributions: List[InterfererContribution],
    seed: int = 42,
) -> torch.Tensor:
    """Synthesize normalized complex baseband interference matching physical power ratios.

    Desired signal has unit power (E[|x|^2] = 1). Each interferer contributes
    complex samples scaled so E[|i_k|^2] = I_k_mW / P_rx_mW.
    """
    rx_sig_mw = _dbm_to_mw(rx_signal_power_dbm)
    total_intf = torch.zeros(shape, dtype=torch.complex64)
    gen = torch.Generator().manual_seed(seed)

    for idx, (intf, contrib) in enumerate(zip(interferers, contributions)):
        if contrib.effective_interference_mw <= 0.0:
            continue

        # Target average power over whole block is contrib.effective_interference_mw / rx_sig_mw.
        # Cap ratio at 1e12 (+120 dB ISR) to keep complex64 baseband amplitudes strictly finite.
        power_ratio = float(np.clip(contrib.effective_interference_mw / max(rx_sig_mw, 1e-30), 0.0, 1e12))
        wf = intf.waveform.lower()

        if wf == "awgn_barrage":
            re = torch.randn(shape, generator=gen, dtype=torch.float32)
            im = torch.randn(shape, generator=gen, dtype=torch.float32)
            unit_sig = torch.complex(re, im) / np.sqrt(2.0)
            total_intf = total_intf + unit_sig * float(np.sqrt(power_ratio))

        elif wf == "cochannel_qam":
            # Random QPSK/16QAM-like symbols with independent phase offset
            levels = torch.tensor([-3.0, -1.0, 1.0, 3.0], dtype=torch.float32) / np.sqrt(10.0)
            re_idx = torch.randint(0, 4, shape, generator=gen)
            im_idx = torch.randint(0, 4, shape, generator=gen)
            unit_sig = torch.complex(levels[re_idx], levels[im_idx])
            phase = torch.rand(1, generator=gen).item() * 2.0 * np.pi
            rot = torch.complex(torch.tensor(np.cos(phase), dtype=torch.float32), torch.tensor(np.sin(phase), dtype=torch.float32))
            total_intf = total_intf + unit_sig * rot * float(np.sqrt(power_ratio))

        elif wf == "pulsed_jammer":
            duty = float(np.clip(intf.duty_cycle, 0.05, 1.0))
            mask = (torch.rand(shape, generator=gen) < duty).to(torch.float32)
            active_scale = float(np.sqrt(power_ratio / max(torch.mean(mask).item(), 1e-6)))
            re = torch.randn(shape, generator=gen, dtype=torch.float32)
            im = torch.randn(shape, generator=gen, dtype=torch.float32)
            unit_sig = torch.complex(re, im) / np.sqrt(2.0)
            total_intf = total_intf + unit_sig * mask * active_scale

        elif wf == "tone_jammer":
            n_sym = shape[1]
            t = torch.arange(n_sym, dtype=torch.float32).unsqueeze(0)
            omega = 0.37 + 0.13 * idx
            tone = torch.complex(torch.cos(omega * t), torch.sin(omega * t)).expand(shape)
            total_intf = total_intf + tone * float(np.sqrt(power_ratio))

        else:
            raise ValueError(f"Unsupported interference waveform '{intf.waveform}'.")

    return total_intf
