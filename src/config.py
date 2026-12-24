"""Central configuration, constants, and reproducibility utilities for AerialShield AI."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from sionna.phy import config as sionna_config

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
REPORTS_DIR = PROJECT_ROOT / "reports"
DOCS_DIR = PROJECT_ROOT / "docs"

SPEED_OF_LIGHT_MPS: float = 299_792_458.0
THERMAL_NOISE_DBM_PER_HZ: float = -173.977  # 10*log10(k_B * 290K * 1000)

MODULATION_BITS_PER_SYMBOL: Dict[str, int] = {
    "QPSK": 2,
    "16QAM": 4,
    "64QAM": 6,
}


def set_global_seed(seed: int = 42) -> None:
    """Set deterministic seeds across Python, NumPy, PyTorch, and NVIDIA Sionna."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    sionna_config.seed = seed


def ensure_project_dirs() -> None:
    """Ensure all standard project output directories exist."""
    for directory in (
        DATA_RAW_DIR,
        DATA_PROCESSED_DIR,
        MODELS_DIR,
        EXPERIMENTS_DIR,
        RESULTS_DIR,
        FIGURES_DIR,
        REPORTS_DIR,
        DOCS_DIR,
    ):
        os.makedirs(directory, exist_ok=True)


@dataclass
class SimulationConfig:
    """Configuration for Phase 1 PHY simulation."""

    modulation: str = "QPSK"
    demapping_method: str = "app"
    batch_size: int = 16
    num_symbols_per_batch: int = 512
    ebno_db: float = 10.0
    coderate: float = 1.0
    seed: int = 42


@dataclass
class ObstacleSpec:
    """Physical obstacle along a propagation path."""

    material: str = "concrete"
    count: int = 1
    thickness_factor: float = 1.0


@dataclass
class InterfererSpec:
    """Interfering transmitter or jammer specification."""

    name: str = "Interferer-1"
    tx_power_dbm: float = 20.0
    distance_m: float = 80.0
    frequency_overlap: float = 1.0  # 1.0 = co-channel, <1.0 = adjacent-channel leakage
    waveform: str = "cochannel_qam"  # cochannel_qam | awgn_barrage | pulsed_jammer | tone_jammer
    duty_cycle: float = 1.0  # For pulsed_jammer in (0, 1]
    obstacles: List[ObstacleSpec] = field(default_factory=list)


@dataclass
class EnvironmentConfig:
    """Full Phase 2 wireless environment configuration."""

    carrier_freq_ghz: float = 3.5
    bandwidth_mhz: float = 20.0
    tx_power_dbm: float = 23.0
    tx_gain_dbi: float = 2.0
    rx_gain_dbi: float = 2.0
    rx_noise_figure_db: float = 7.0
    distance_m: float = 100.0
    is_los: bool = True
    path_loss_exponent: float | None = None
    shadowing_std_db: float = 0.0
    nlos_excess_loss_db: float = 0.0
    obstacles: List[ObstacleSpec] = field(default_factory=list)
    interferers: List[InterfererSpec] = field(default_factory=list)
    modulation: str = "QPSK"
    demapping_method: str = "app"
    batch_size: int = 8
    num_symbols_per_batch: int = 512
    seed: int = 42
