"""Phase 2: Physical propagation models (FSPL, log-distance, obstacles, LoS/NLoS).

Models frequency-dependent free-space path loss, log-distance path loss with
optional log-normal shadowing, LoS/NLoS excess loss, and empirical ITU-inspired
material penetration losses.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

import numpy as np

from src.config import ObstacleSpec, SPEED_OF_LIGHT_MPS, THERMAL_NOISE_DBM_PER_HZ

# Material attenuation model: (base_loss_db, freq_slope_db_per_ghz)
# Grounded in typical ITU-R P.2040 / sub-6 GHz to mmWave penetration trends.
MATERIAL_ATTENUATION_DB: Dict[str, Tuple[float, float]] = {
    "glass": (1.8, 0.25),
    "wood": (3.2, 0.45),
    "drywall": (3.0, 0.40),
    "foliage": (4.0, 0.85),
    "brick": (7.5, 1.25),
    "concrete": (13.0, 2.00),
    "metal": (26.0, 1.50),
}


@dataclass
class PropagationResult:
    """Detailed path loss breakdown for a single wireless link."""

    distance_m: float
    carrier_freq_ghz: float
    is_los: bool
    path_loss_exponent: float
    fspl_db: float
    distance_loss_db: float
    obstacle_loss_db: float
    nlos_excess_loss_db: float
    shadowing_db: float
    total_path_loss_db: float
    rx_power_dbm: float
    thermal_noise_dbm: float
    snr_db: float


def compute_fspl_db(distance_m: float, carrier_freq_ghz: float) -> float:
    """Compute Free-Space Path Loss in dB for distance >= 1 m and frequency > 0."""
    if distance_m <= 0:
        raise ValueError("distance_m must be strictly positive.")
    if carrier_freq_ghz <= 0:
        raise ValueError("carrier_freq_ghz must be strictly positive.")

    d_eff = max(float(distance_m), 1.0)
    freq_hz = float(carrier_freq_ghz) * 1e9
    return float(20.0 * np.log10((4.0 * np.pi * d_eff * freq_hz) / SPEED_OF_LIGHT_MPS))


def compute_obstacle_loss_db(
    obstacles: Iterable[ObstacleSpec],
    carrier_freq_ghz: float,
) -> float:
    """Compute frequency-dependent attenuation across all obstacles on a path."""
    if carrier_freq_ghz <= 0:
        raise ValueError("carrier_freq_ghz must be strictly positive.")

    total_loss = 0.0
    for obs in obstacles:
        mat = obs.material.lower().strip()
        if mat not in MATERIAL_ATTENUATION_DB:
            raise ValueError(
                f"Unknown obstacle material '{obs.material}'. Supported: {list(MATERIAL_ATTENUATION_DB)}."
            )
        if obs.count < 0 or obs.thickness_factor < 0:
            raise ValueError("Obstacle count and thickness_factor must be non-negative.")
        base_db, slope_db_per_ghz = MATERIAL_ATTENUATION_DB[mat]
        per_unit_loss = base_db + slope_db_per_ghz * float(carrier_freq_ghz)
        total_loss += per_unit_loss * float(obs.count) * float(obs.thickness_factor)
    return float(total_loss)


def compute_thermal_noise_dbm(bandwidth_mhz: float, noise_figure_db: float = 7.0) -> float:
    """Compute receiver thermal noise power in dBm: -173.98 + 10*log10(B_Hz) + NF."""
    if bandwidth_mhz <= 0:
        raise ValueError("bandwidth_mhz must be strictly positive.")
    bw_hz = float(bandwidth_mhz) * 1e6
    return float(THERMAL_NOISE_DBM_PER_HZ + 10.0 * np.log10(bw_hz) + float(noise_figure_db))


def compute_propagation_loss(
    distance_m: float,
    carrier_freq_ghz: float,
    tx_power_dbm: float,
    tx_gain_dbi: float = 0.0,
    rx_gain_dbi: float = 0.0,
    bandwidth_mhz: float = 20.0,
    rx_noise_figure_db: float = 7.0,
    is_los: bool = True,
    path_loss_exponent: float | None = None,
    nlos_excess_loss_db: float = 0.0,
    shadowing_std_db: float = 0.0,
    obstacles: Iterable[ObstacleSpec] = (),
    rng: np.random.Generator | None = None,
) -> PropagationResult:
    """Evaluate complete RF link budget and SNR under LoS/NLoS and obstacle conditions."""
    obs_list = list(obstacles)
    effective_los = bool(is_los and len(obs_list) == 0)

    if path_loss_exponent is None:
        n_exp = 2.0 if effective_los else 2.8
    else:
        n_exp = float(path_loss_exponent)
        if n_exp < 1.5:
            raise ValueError("path_loss_exponent should be >= 1.5 for physically valid propagation.")

    d_eff = max(float(distance_m), 1.0)
    fspl_d0_db = compute_fspl_db(1.0, carrier_freq_ghz)
    fspl_db = compute_fspl_db(d_eff, carrier_freq_ghz)
    distance_loss_db = float(fspl_d0_db + 10.0 * n_exp * np.log10(d_eff))

    obstacle_loss_db = compute_obstacle_loss_db(obs_list, carrier_freq_ghz)
    # Apply modest diffraction excess loss in NLoS if caller requested NLoS explicitly without obstacles
    nlos_penalty = float(nlos_excess_loss_db)
    if not effective_los and nlos_penalty == 0.0 and obstacle_loss_db == 0.0:
        nlos_penalty = 8.0 + 1.0 * float(carrier_freq_ghz)

    shadowing_db = 0.0
    if shadowing_std_db > 0.0:
        generator = rng if rng is not None else np.random.default_rng()
        shadowing_db = float(generator.normal(0.0, float(shadowing_std_db)))

    total_pl_db = float(distance_loss_db + obstacle_loss_db + nlos_penalty + shadowing_db)
    rx_power_dbm = float(tx_power_dbm + tx_gain_dbi + rx_gain_dbi - total_pl_db)
    thermal_noise_dbm = compute_thermal_noise_dbm(bandwidth_mhz, rx_noise_figure_db)
    snr_db = float(rx_power_dbm - thermal_noise_dbm)

    return PropagationResult(
        distance_m=d_eff,
        carrier_freq_ghz=float(carrier_freq_ghz),
        is_los=effective_los,
        path_loss_exponent=n_exp,
        fspl_db=fspl_db,
        distance_loss_db=distance_loss_db,
        obstacle_loss_db=obstacle_loss_db,
        nlos_excess_loss_db=nlos_penalty,
        shadowing_db=shadowing_db,
        total_path_loss_db=total_pl_db,
        rx_power_dbm=rx_power_dbm,
        thermal_noise_dbm=thermal_noise_dbm,
        snr_db=snr_db,
    )
