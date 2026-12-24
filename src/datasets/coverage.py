"""Detects link configurations outside the range the detectors were trained on."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

_CHECKED: Dict[str, Tuple[str, str]] = {
    "carrier_freq_ghz": ("Carrier frequency", "GHz"),
    "bandwidth_mhz": ("Bandwidth", "MHz"),
    "tx_power_dbm": ("Tx power", "dBm"),
    "tx_gain_dbi": ("Tx antenna gain", "dBi"),
    "rx_gain_dbi": ("Rx antenna gain", "dBi"),
    "distance_m": ("Distance", "m"),
    "thermal_noise_dbm": ("Receiver noise floor", "dBm"),
}
_MODULATION = {2: "QPSK", 4: "16QAM", 6: "64QAM"}
_TOLERANCE = 0.02  # fraction of the trained span, so that sampled edges do not trigger warnings


def planned_snr_db(df: pd.DataFrame) -> pd.Series:
    """Free-space SNR from link settings alone; ignores obstacles, shadowing and interference."""
    return df["tx_power_dbm"] + df["tx_gain_dbi"] + df["rx_gain_dbi"] - df["fspl_db"] - df["thermal_noise_dbm"]


class TrainingCoverage:
    """Range of normal link settings seen in training.

    Only operator-known settings are checked. Jamming changes measurements, not settings,
    so an attack never shows up here as "out of range".
    """

    def __init__(self, train_df: pd.DataFrame) -> None:
        normal = train_df[train_df["label"] == 0]
        self.ranges = {c: self._widen(normal[c]) for c in _CHECKED}
        snr = planned_snr_db(normal)
        self.snr_ranges = {int(k): self._widen(s) for k, s in snr.groupby(normal["num_bits_per_symbol"])}

    @staticmethod
    def _widen(values: pd.Series) -> Tuple[float, float]:
        lo, hi = float(values.min()), float(values.max())
        slack = _TOLERANCE * (hi - lo) + 1e-9
        return lo - slack, hi + slack

    def check(self, df: pd.DataFrame) -> List[List[str]]:
        """Return one list of human-readable range violations per row (empty when covered)."""
        messages: List[List[str]] = [[] for _ in range(len(df))]

        def _add(values: np.ndarray, row: int, bounds: Tuple[float, float], label: str, unit: str) -> None:
            lo, hi = bounds
            if not lo <= values[row] <= hi:
                messages[row].append(f"{label} {values[row]:.4g} {unit} (trained on {lo:.4g} to {hi:.4g})")

        snr = planned_snr_db(df).to_numpy(dtype=float)
        bits = df["num_bits_per_symbol"].to_numpy(dtype=int)
        for i in range(len(df)):
            for col, (label, unit) in _CHECKED.items():
                _add(df[col].to_numpy(dtype=float), i, self.ranges[col], label, unit)
            if bits[i] in self.snr_ranges:
                _add(snr, i, self.snr_ranges[bits[i]], f"Link-budget SNR for {_MODULATION.get(bits[i], bits[i])}", "dB")
        return messages
