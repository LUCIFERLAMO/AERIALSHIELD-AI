"""False-positive check on clean links at the edges of the configuration space."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any, Dict

import numpy as np
import pandas as pd

from src.anomaly_detection import AnomalyDetectionSuite
from src.config import RESULTS_DIR, EnvironmentConfig, ensure_project_dirs
from src.datasets import WirelessDatasetGenerator
from src.defenses import DefensiveShield
from src.environment import WirelessEnvironmentSimulator

CLEAN_LINK_CASES: Dict[str, Dict[str, float]] = {
    "Dashboard default (23 dBm, 120 m, 2 dBi)": {},
    "40 dBm": {"tx_power_dbm": 40.0},
    "10 m": {"distance_m": 10.0},
    "20 dBi gains": {"tx_gain_dbi": 20.0, "rx_gain_dbi": 20.0},
    "40 dBm + 10 m + 20 dBi gains": {
        "tx_power_dbm": 40.0, "distance_m": 10.0, "tx_gain_dbi": 20.0, "rx_gain_dbi": 20.0,
    },
    "28 GHz (never trained)": {"carrier_freq_ghz": 28.0},
}


def run_clean_link_check(
    suite: AnomalyDetectionSuite, shield: DefensiveShield, seeds_per_modulation: int = 20, save: bool = True
) -> Dict[str, Any]:
    """Simulate interference-free links and report each detector's false-positive rate."""
    env = WirelessEnvironmentSimulator()
    base = EnvironmentConfig(distance_m=120.0, shadowing_std_db=1.5)
    report: Dict[str, Any] = {}
    for case, overrides in CLEAN_LINK_CASES.items():
        rows = [
            env.simulate(replace(base, modulation=mod, seed=700_000 + s, **overrides)).to_feature_dict()
            for mod in ("QPSK", "16QAM", "64QAM")
            for s in range(seeds_per_modulation)
        ]
        df = WirelessDatasetGenerator.preprocess_dataframe(pd.DataFrame(rows))
        fpr = {m: float(np.mean(suite.predict_with_model(m, df)[0])) for m in suite.models}
        fpr["DefensiveShield"] = float(np.mean(shield.predict_with_safeguards(df)[0]))
        report[case] = {
            "n": len(df),
            "mean_snr_db": float(df["snr_db"].mean()),
            "out_of_range_warning_rate": float(np.mean([bool(m) for m in suite.coverage.check(df)])),
            "false_positive_rate": fpr,
        }
    if save:
        ensure_project_dirs()
        (RESULTS_DIR / "clean_link_false_positives.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
