"""Phase 2: Combined wireless environment simulator integrating RF propagation,
obstacle attenuation, interference, and NVIDIA Sionna baseband communication.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import numpy as np
import torch

from src.communication.phy_simulator import PhySimulationResult, SionnaPhySimulator
from src.config import EnvironmentConfig, MODULATION_BITS_PER_SYMBOL, set_global_seed
from src.interference.interference_model import (
    InterferenceResult,
    compute_interference_budget,
    generate_baseband_interference,
)
from src.propagation.channel_models import PropagationResult, compute_propagation_loss


@dataclass
class EnvironmentSimulationResult:
    """Complete physical + baseband link evaluation result."""

    config: EnvironmentConfig
    propagation: PropagationResult
    interference: InterferenceResult
    phy: PhySimulationResult

    def to_feature_dict(self) -> Dict[str, Any]:
        """Flatten physical, interference, and PHY features into one record."""
        num_obstacles = sum(o.count for o in self.config.obstacles)
        num_interferers = len(self.config.interferers)
        return {
            "carrier_freq_ghz": float(self.config.carrier_freq_ghz),
            "bandwidth_mhz": float(self.config.bandwidth_mhz),
            "tx_power_dbm": float(self.config.tx_power_dbm),
            "tx_gain_dbi": float(self.config.tx_gain_dbi),
            "rx_gain_dbi": float(self.config.rx_gain_dbi),
            "distance_m": float(self.propagation.distance_m),
            "is_los": int(self.propagation.is_los),
            "num_obstacles": int(num_obstacles),
            "obstacle_loss_db": float(self.propagation.obstacle_loss_db),
            "fspl_db": float(self.propagation.fspl_db),
            "total_path_loss_db": float(self.propagation.total_path_loss_db),
            "rx_power_dbm": float(self.propagation.rx_power_dbm),
            "thermal_noise_dbm": float(self.propagation.thermal_noise_dbm),
            "rssi_dbm": float(self.interference.rssi_dbm),
            "num_interferers": int(num_interferers),
            "interference_power_dbm": float(self.interference.total_interference_dbm),
            "interference_to_signal_ratio": float(self.interference.interference_to_signal_ratio),
            "snr_db": float(self.propagation.snr_db),
            "sinr_db": float(self.interference.sinr_db),
            "modulation": self.phy.modulation,
            "num_bits_per_symbol": int(self.phy.num_bits_per_symbol),
            "demapping_method": self.phy.demapping_method,
            "ber": float(self.phy.ber),
            "ser": float(self.phy.ser),
            "evm_pct": float(self.phy.evm_pct),
            "rx_power_norm": float(self.phy.rx_power_norm),
            "rx_amp_std": float(self.phy.rx_amp_std),
            "rx_iq_kurtosis": float(self.phy.rx_iq_kurtosis),
            "llr_mean_abs": float(self.phy.llr_mean_abs),
            "llr_std_abs": float(self.phy.llr_std_abs),
            "llr_min_abs": float(self.phy.llr_min_abs),
            "llr_low_conf_ratio": float(self.phy.llr_low_conf_ratio),
            "rssi_minus_rx_power_db": float(self.interference.rssi_dbm - self.propagation.rx_power_dbm),
            "snr_minus_sinr_db": float(self.propagation.snr_db - self.interference.sinr_db),
        }


class WirelessEnvironmentSimulator:
    """Combines RF propagation, obstacles, interference, and Sionna baseband PHY."""

    def __init__(self) -> None:
        self._sim_cache: Dict[tuple, SionnaPhySimulator] = {}

    def _get_phy_sim(self, modulation: str, demapping_method: str, seed: int) -> SionnaPhySimulator:
        key = (modulation.upper(), demapping_method.lower())
        if key not in self._sim_cache:
            self._sim_cache[key] = SionnaPhySimulator(
                modulation=modulation,
                demapping_method=demapping_method,
                seed=seed,
            )
        return self._sim_cache[key]

    def simulate(
        self,
        config: EnvironmentConfig,
        return_arrays: bool = False,
    ) -> EnvironmentSimulationResult:
        """Simulate one full wireless communication scenario."""
        set_global_seed(config.seed)
        rng = np.random.default_rng(config.seed)

        prop = compute_propagation_loss(
            distance_m=config.distance_m,
            carrier_freq_ghz=config.carrier_freq_ghz,
            tx_power_dbm=config.tx_power_dbm,
            tx_gain_dbi=config.tx_gain_dbi,
            rx_gain_dbi=config.rx_gain_dbi,
            bandwidth_mhz=config.bandwidth_mhz,
            rx_noise_figure_db=config.rx_noise_figure_db,
            is_los=config.is_los,
            path_loss_exponent=config.path_loss_exponent,
            nlos_excess_loss_db=config.nlos_excess_loss_db,
            shadowing_std_db=config.shadowing_std_db,
            obstacles=config.obstacles,
            rng=rng,
        )

        intf = compute_interference_budget(
            rx_signal_power_dbm=prop.rx_power_dbm,
            thermal_noise_dbm=prop.thermal_noise_dbm,
            carrier_freq_ghz=config.carrier_freq_ghz,
            rx_gain_dbi=config.rx_gain_dbi,
            interferers=config.interferers,
            rng=rng,
        )

        phy_sim = self._get_phy_sim(config.modulation, config.demapping_method, config.seed)
        k = MODULATION_BITS_PER_SYMBOL[phy_sim.modulation]
        num_bits_per_batch = config.num_symbols_per_batch * k

        bits = phy_sim.binary_source([config.batch_size, num_bits_per_batch])
        tx_symbols = phy_sim.mapper(bits)

        # Normalized thermal noise variance sigma_n^2 = 10^(-SNR_dB/10)
        sigma_n2 = float(np.clip(10.0 ** (-prop.snr_db / 10.0), 1e-12, 1e4))
        no_thermal = torch.tensor(sigma_n2, dtype=torch.float32)
        rx_awgn = phy_sim.awgn(tx_symbols, no_thermal)

        if len(config.interferers) > 0 and intf.total_interference_mw > 0.0:
            intf_bb = generate_baseband_interference(
                shape=(config.batch_size, config.num_symbols_per_batch),
                rx_signal_power_dbm=prop.rx_power_dbm,
                interferers=config.interferers,
                contributions=intf.contributions,
                seed=config.seed + 101,
            )
            rx_symbols = rx_awgn + intf_bb
        else:
            rx_symbols = rx_awgn

        # Effective noise+interference variance for demapper: 10^(-SINR_dB/10)
        no_eff = float(np.clip(10.0 ** (-intf.sinr_db / 10.0), 1e-12, 1e4))
        ebno_eff_db = float(intf.sinr_db - 10.0 * np.log10(k))

        phy_res = phy_sim.demap_and_evaluate(
            bits=bits,
            tx_symbols=tx_symbols,
            rx_symbols=rx_symbols,
            noise_var=no_eff,
            ebno_db=ebno_eff_db,
            snr_db=intf.sinr_db,
            return_arrays=return_arrays,
        )

        return EnvironmentSimulationResult(
            config=config,
            propagation=prop,
            interference=intf,
            phy=phy_res,
        )

    def run_distance_sweep(
        self,
        distances_m: List[float],
        base_config: EnvironmentConfig | None = None,
    ) -> List[Dict[str, Any]]:
        """Evaluate link metrics across a range of Tx-Rx distances."""
        cfg_base = base_config or EnvironmentConfig()
        rows: List[Dict[str, Any]] = []
        for idx, d in enumerate(distances_m):
            cfg = EnvironmentConfig(
                carrier_freq_ghz=cfg_base.carrier_freq_ghz,
                bandwidth_mhz=cfg_base.bandwidth_mhz,
                tx_power_dbm=cfg_base.tx_power_dbm,
                tx_gain_dbi=cfg_base.tx_gain_dbi,
                rx_gain_dbi=cfg_base.rx_gain_dbi,
                rx_noise_figure_db=cfg_base.rx_noise_figure_db,
                distance_m=float(d),
                is_los=cfg_base.is_los,
                path_loss_exponent=cfg_base.path_loss_exponent,
                shadowing_std_db=cfg_base.shadowing_std_db,
                nlos_excess_loss_db=cfg_base.nlos_excess_loss_db,
                obstacles=list(cfg_base.obstacles),
                interferers=list(cfg_base.interferers),
                modulation=cfg_base.modulation,
                demapping_method=cfg_base.demapping_method,
                batch_size=cfg_base.batch_size,
                num_symbols_per_batch=cfg_base.num_symbols_per_batch,
                seed=cfg_base.seed + idx,
            )
            res = self.simulate(cfg)
            rows.append(res.to_feature_dict())
        return rows
