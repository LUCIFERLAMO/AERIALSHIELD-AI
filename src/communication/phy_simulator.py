"""Phase 1: Digital wireless communication simulation using NVIDIA Sionna 2.2.1.

Implements:
- Binary data generation (BinarySource)
- QPSK, 16-QAM, and 64-QAM modulation & unit-energy constellation mapping
- AWGN channel transmission
- Exact APP and Max-Log MAP soft demapping (LLR computation)
- LLR statistical processing and hard bit decisions
- BER, SER, EVM, and theoretical AWGN validation curves
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from scipy.special import erfc
from sionna.phy import channel, mapping, utils

from src.config import MODULATION_BITS_PER_SYMBOL, SimulationConfig, set_global_seed


def theoretical_awgn_ber(ebno_db: float, modulation: str = "QPSK") -> float:
    """Compute closed-form / standard Gray-coded AWGN BER for validation.

    Args:
        ebno_db: Energy per bit to noise spectral density ratio in dB.
        modulation: One of 'QPSK', '16QAM', '64QAM'.

    Returns:
        Theoretical bit error rate in [0, 0.5].
    """
    mod = modulation.upper()
    if mod not in MODULATION_BITS_PER_SYMBOL:
        raise ValueError(f"Unsupported modulation '{modulation}'. Choose from {list(MODULATION_BITS_PER_SYMBOL)}.")

    ebno_lin = 10.0 ** (ebno_db / 10.0)
    if mod == "QPSK":
        return float(0.5 * erfc(np.sqrt(ebno_lin)))

    k = MODULATION_BITS_PER_SYMBOL[mod]
    m_order = 2**k
    sqrt_m = int(np.sqrt(m_order))
    q_val = 0.5 * erfc(np.sqrt((3.0 * k * ebno_lin) / (2.0 * (m_order - 1.0))))
    ber = (4.0 / k) * (1.0 - 1.0 / sqrt_m) * q_val
    return float(np.clip(ber, 0.0, 0.5))


@dataclass
class PhySimulationResult:
    """Structured output of a Sionna PHY link simulation run."""

    modulation: str
    demapping_method: str
    num_bits_per_symbol: int
    ebno_db: float
    snr_db: float
    noise_var: float
    num_bits: int
    num_bit_errors: int
    ber: float
    theoretical_ber: float
    num_symbols: int
    num_symbol_errors: int
    ser: float
    llr_mean_abs: float
    llr_std_abs: float
    llr_min_abs: float
    llr_low_conf_ratio: float
    evm_pct: float
    rx_power_norm: float
    rx_amp_std: float
    rx_iq_kurtosis: float
    arrays: Dict[str, np.ndarray] = field(default_factory=dict)

    def to_summary_dict(self) -> Dict[str, Any]:
        """Return JSON-serializable summary metrics without large tensor arrays."""
        return {
            "modulation": self.modulation,
            "demapping_method": self.demapping_method,
            "num_bits_per_symbol": self.num_bits_per_symbol,
            "ebno_db": float(self.ebno_db),
            "snr_db": float(self.snr_db),
            "noise_var": float(self.noise_var),
            "num_bits": int(self.num_bits),
            "num_bit_errors": int(self.num_bit_errors),
            "ber": float(self.ber),
            "theoretical_ber": float(self.theoretical_ber),
            "num_symbols": int(self.num_symbols),
            "num_symbol_errors": int(self.num_symbol_errors),
            "ser": float(self.ser),
            "llr_mean_abs": float(self.llr_mean_abs),
            "llr_std_abs": float(self.llr_std_abs),
            "llr_min_abs": float(self.llr_min_abs),
            "llr_low_conf_ratio": float(self.llr_low_conf_ratio),
            "evm_pct": float(self.evm_pct),
            "rx_power_norm": float(self.rx_power_norm),
            "rx_amp_std": float(self.rx_amp_std),
            "rx_iq_kurtosis": float(self.rx_iq_kurtosis),
        }


class SionnaPhySimulator:
    """Configurable NVIDIA Sionna 2.2.1 PHY link simulator."""

    SUPPORTED_MODULATIONS = tuple(MODULATION_BITS_PER_SYMBOL.keys())
    SUPPORTED_DEMAPPERS = ("app", "maxlog")

    def __init__(
        self,
        modulation: str = "QPSK",
        demapping_method: str = "app",
        seed: int = 42,
    ) -> None:
        self.modulation = self._validate_modulation(modulation)
        self.demapping_method = self._validate_demapper(demapping_method)
        self.num_bits_per_symbol = MODULATION_BITS_PER_SYMBOL[self.modulation]
        self.seed = seed

        set_global_seed(seed)
        self.binary_source = mapping.BinarySource()
        self.constellation = mapping.Constellation(
            constellation_type="qam",
            num_bits_per_symbol=self.num_bits_per_symbol,
            normalize=True,
        )
        self.mapper = mapping.Mapper(constellation=self.constellation)
        self.awgn = channel.AWGN()
        self.demapper = mapping.Demapper(
            demapping_method=self.demapping_method,
            constellation=self.constellation,
        )

    @classmethod
    def _validate_modulation(cls, modulation: str) -> str:
        mod = modulation.upper()
        if mod not in cls.SUPPORTED_MODULATIONS:
            raise ValueError(
                f"Unsupported modulation '{modulation}'. Supported: {cls.SUPPORTED_MODULATIONS}."
            )
        return mod

    @classmethod
    def _validate_demapper(cls, demapping_method: str) -> str:
        method = demapping_method.lower()
        if method not in cls.SUPPORTED_DEMAPPERS:
            raise ValueError(
                f"Unsupported demapping method '{demapping_method}'. Supported: {cls.SUPPORTED_DEMAPPERS}."
            )
        return method

    def run(
        self,
        ebno_db: float = 10.0,
        batch_size: int = 16,
        num_symbols_per_batch: int = 512,
        coderate: float = 1.0,
        seed: Optional[int] = None,
        return_arrays: bool = False,
        low_conf_llr_threshold: float = 2.0,
    ) -> PhySimulationResult:
        """Run an end-to-end Sionna AWGN simulation at a given Eb/N0."""
        if batch_size <= 0 or num_symbols_per_batch <= 0:
            raise ValueError("batch_size and num_symbols_per_batch must be positive integers.")
        if not (0.0 < coderate <= 1.0):
            raise ValueError("coderate must be in (0, 1].")

        if seed is not None:
            set_global_seed(seed)

        num_bits_per_batch = num_symbols_per_batch * self.num_bits_per_symbol
        bits = self.binary_source([batch_size, num_bits_per_batch])
        tx_symbols = self.mapper(bits)

        no = utils.ebnodb2no(
            float(ebno_db),
            num_bits_per_symbol=self.num_bits_per_symbol,
            coderate=float(coderate),
        )
        rx_symbols = self.awgn(tx_symbols, no)

        # Effective Es/N0 (SNR per symbol) = k * coderate * Eb/N0
        snr_db = float(ebno_db + 10.0 * np.log10(self.num_bits_per_symbol * coderate))

        return self.demap_and_evaluate(
            bits=bits,
            tx_symbols=tx_symbols,
            rx_symbols=rx_symbols,
            noise_var=no,
            ebno_db=ebno_db,
            snr_db=snr_db,
            return_arrays=return_arrays,
            low_conf_llr_threshold=low_conf_llr_threshold,
        )

    def demap_and_evaluate(
        self,
        bits: torch.Tensor,
        tx_symbols: torch.Tensor,
        rx_symbols: torch.Tensor,
        noise_var: float | torch.Tensor,
        ebno_db: float,
        snr_db: float,
        return_arrays: bool = False,
        low_conf_llr_threshold: float = 2.0,
    ) -> PhySimulationResult:
        """Demap received complex symbols, compute LLRs, hard decisions, and signal metrics."""
        no_tensor = (
            noise_var
            if isinstance(noise_var, torch.Tensor)
            else torch.tensor(float(noise_var), dtype=torch.float32)
        )
        # Keep effective noise variance in a numerically stable range for float32 demapping
        no_tensor = torch.clamp(no_tensor, min=1e-6, max=1e6)

        llrs = self.demapper(rx_symbols, no_tensor)
        llrs = torch.nan_to_num(llrs, nan=0.0, posinf=1e5, neginf=-1e5)
        bits_hat = utils.hard_decisions(llrs)

        ber = float(utils.compute_ber(bits, bits_hat).item())
        num_bits = int(bits.numel())
        num_bit_errors = int(torch.sum(bits != bits_hat).item())

        # Compute Symbol Error Rate by grouping bits per symbol
        k = self.num_bits_per_symbol
        b_sym = bits.reshape(*bits.shape[:-1], -1, k)
        b_hat_sym = bits_hat.reshape(*bits_hat.shape[:-1], -1, k)
        sym_errors_mask = torch.any(b_sym != b_hat_sym, dim=-1)
        num_symbols = int(sym_errors_mask.numel())
        num_symbol_errors = int(torch.sum(sym_errors_mask).item())
        ser = float(num_symbol_errors / max(1, num_symbols))

        # LLR statistics in float64 to prevent float32 overflow on extreme SNR
        abs_llrs_np = np.abs(llrs.detach().cpu().numpy().astype(np.float64))
        llr_mean_abs = float(np.mean(abs_llrs_np))
        llr_std_abs = float(np.std(abs_llrs_np))
        llr_min_abs = float(np.min(abs_llrs_np))
        llr_low_conf_ratio = float(np.mean(abs_llrs_np < low_conf_llr_threshold))

        # Received waveform / constellation distortion metrics in float64 (prevents 4th-moment overflow)
        tx_np = tx_symbols.detach().cpu().numpy().astype(np.complex128)
        rx_np = rx_symbols.detach().cpu().numpy().astype(np.complex128)
        err_vec = rx_np - tx_np
        tx_pow = float(np.mean(np.abs(tx_np) ** 2))
        evm_rms = float(np.sqrt(np.mean(np.abs(err_vec) ** 2) / max(tx_pow, 1e-12)))
        evm_pct = float(evm_rms * 100.0)

        rx_amp = np.abs(rx_np)
        rx_power_norm = float(np.mean(rx_amp**2))
        rx_amp_std = float(np.std(rx_amp))

        iq_flat = np.concatenate([rx_np.real.reshape(-1), rx_np.imag.reshape(-1)])
        iq_centered = iq_flat - np.mean(iq_flat)
        var = float(np.mean(iq_centered**2))
        if var > 1e-24 and np.isfinite(var):
            # Scale before 4th power to guarantee zero overflow even at extreme interference
            z = iq_centered / np.sqrt(var)
            rx_iq_kurtosis = float(np.mean(z**4) - 3.0)
        else:
            rx_iq_kurtosis = 0.0

        arrays: Dict[str, np.ndarray] = {}
        if return_arrays:
            arrays = {
                "bits": bits.detach().cpu().numpy(),
                "bits_hat": bits_hat.detach().cpu().numpy(),
                "tx_symbols": tx_symbols.detach().cpu().numpy(),
                "rx_symbols": rx_symbols.detach().cpu().numpy(),
                "llrs": llrs.detach().cpu().numpy(),
                "constellation_points": self.constellation.points.detach().cpu().numpy(),
            }

        return PhySimulationResult(
            modulation=self.modulation,
            demapping_method=self.demapping_method,
            num_bits_per_symbol=k,
            ebno_db=float(ebno_db),
            snr_db=float(snr_db),
            noise_var=float(no_tensor.item()),
            num_bits=num_bits,
            num_bit_errors=num_bit_errors,
            ber=ber,
            theoretical_ber=theoretical_awgn_ber(ebno_db, self.modulation),
            num_symbols=num_symbols,
            num_symbol_errors=num_symbol_errors,
            ser=ser,
            llr_mean_abs=llr_mean_abs,
            llr_std_abs=llr_std_abs,
            llr_min_abs=llr_min_abs,
            llr_low_conf_ratio=llr_low_conf_ratio,
            evm_pct=evm_pct,
            rx_power_norm=rx_power_norm,
            rx_amp_std=rx_amp_std,
            rx_iq_kurtosis=rx_iq_kurtosis,
            arrays=arrays,
        )

    @classmethod
    def run_ebno_sweep(
        cls,
        ebno_db_values: List[float],
        modulations: Tuple[str, ...] = ("QPSK", "16QAM", "64QAM"),
        demapping_methods: Tuple[str, ...] = ("app", "maxlog"),
        batch_size: int = 32,
        num_symbols_per_batch: int = 512,
        seed: int = 42,
    ) -> List[Dict[str, Any]]:
        """Run reproducible BER/SER sweeps across Eb/N0, modulations, and demappers."""
        records: List[Dict[str, Any]] = []
        for mod in modulations:
            for method in demapping_methods:
                sim = cls(modulation=mod, demapping_method=method, seed=seed)
                for idx, ebno in enumerate(ebno_db_values):
                    res = sim.run(
                        ebno_db=float(ebno),
                        batch_size=batch_size,
                        num_symbols_per_batch=num_symbols_per_batch,
                        seed=seed + idx,
                        return_arrays=False,
                    )
                    records.append(res.to_summary_dict())
        return records

    @classmethod
    def from_config(cls, cfg: SimulationConfig) -> "SionnaPhySimulator":
        """Instantiate simulator from a SimulationConfig object."""
        return cls(
            modulation=cfg.modulation,
            demapping_method=cfg.demapping_method,
            seed=cfg.seed,
        )
