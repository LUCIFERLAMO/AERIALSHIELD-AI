"""Phase 3: Reproducible wireless dataset generation, preprocessing, and balancing.

Generates realistic Normal and Abnormal (jamming, co-channel interference,
severe NLoS blockage, pulsed/tone disruption) wireless communication telemetry
samples from the Phase 2 WirelessEnvironmentSimulator (backed by NVIDIA Sionna).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

from src.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    EnvironmentConfig,
    InterfererSpec,
    ObstacleSpec,
    RESULTS_DIR,
    ensure_project_dirs,
)
from src.datasets.balancing import synthesize_minority
from src.environment.wireless_env import WirelessEnvironmentSimulator
from src.interference.interference_model import compute_interference_budget
from src.propagation.channel_models import compute_propagation_loss

ANOMALY_TYPES: Tuple[str, ...] = (
    "normal",
    "barrage_jamming",
    "pulsed_jamming",
    "tone_jamming",
    "cochannel_interference",
    "severe_blockage",
)

# Link settings are drawn from the same ranges for normal and abnormal samples. If the two
# classes used different ranges, a detector could read the label from the settings alone.
TX_POWER_RANGE_DBM = (10.0, 40.0)
ANTENNA_GAIN_RANGE_DBI = (0.0, 20.0)
DISTANCE_RANGE_M = (5.0, 1000.0)  # log-uniform
CARRIER_FREQS_GHZ = (2.4, 3.5, 5.8)
BANDWIDTHS_MHZ = (10.0, 20.0, 40.0)
SYMBOLS_PER_BATCH = (128, 256, 512, 1024)

# SINR per symbol for an uncoded BER of roughly 1e-3, plus a margin for shadowing. A link is only
# sampled if it was planned to work; "normal" therefore never means an already dead link.
REQUIRED_SINR_DB: Dict[str, float] = {"QPSK": 10.0, "16QAM": 17.0, "64QAM": 23.0}
LINK_MARGIN_DB = 3.0

# Telemetry features used by the detectors. NOT all of them could be measured by a real
# receiver: see FEATURE_PROVENANCE below.
TELEMETRY_FEATURES: List[str] = [
    "carrier_freq_ghz",
    "bandwidth_mhz",
    "tx_power_dbm",
    "tx_gain_dbi",
    "rx_gain_dbi",
    "distance_m",
    "num_bits_per_symbol",
    "fspl_db",
    "rx_power_dbm",
    "thermal_noise_dbm",
    "rssi_dbm",
    "snr_db",
    "sinr_db",
    "ber",
    "ser",
    "evm_pct",
    "rx_power_norm",
    "rx_amp_std",
    "rx_iq_kurtosis",
    "llr_mean_abs",
    "llr_std_abs",
    "llr_min_abs",
    "llr_low_conf_ratio",
    "rssi_minus_rx_power_db",
    "snr_minus_sinr_db",
]

# Where each feature comes from in this simulation:
# - config:       link settings the operator already knows
# - receiver:     computable from received samples alone
# - reference:    needs known transmitted bits/symbols (pilots or test frames)
# - ground_truth: uses exact simulator values that a real receiver could only estimate:
#                 noise-free signal, noise and interference powers, or quantities scaled by them
FEATURE_PROVENANCE: Dict[str, str] = {
    "carrier_freq_ghz": "config",
    "bandwidth_mhz": "config",
    "tx_power_dbm": "config",
    "tx_gain_dbi": "config",
    "rx_gain_dbi": "config",
    "distance_m": "config",
    "num_bits_per_symbol": "config",
    "fspl_db": "config",
    "thermal_noise_dbm": "config",
    "rssi_dbm": "receiver",
    "rx_iq_kurtosis": "receiver",
    "ber": "reference",
    "ser": "reference",
    "evm_pct": "reference",
    "rx_power_dbm": "ground_truth",  # exact desired-signal power, separated from interference
    "snr_db": "ground_truth",
    "sinr_db": "ground_truth",  # uses the exact interference power
    "rssi_minus_rx_power_db": "ground_truth",  # non-zero only through interference and noise
    "snr_minus_sinr_db": "ground_truth",  # exactly 0 dB if and only if no interferer exists
    "rx_power_norm": "ground_truth",  # normalized by the exact desired-signal power
    "rx_amp_std": "ground_truth",  # same normalization
    "llr_mean_abs": "ground_truth",  # the demapper is given the exact SINR as noise variance
    "llr_std_abs": "ground_truth",
    "llr_min_abs": "ground_truth",
    "llr_low_conf_ratio": "ground_truth",
}


def features_from(*sources: str) -> List[str]:
    """Telemetry features whose provenance is one of `sources`, in canonical order."""
    return [f for f in TELEMETRY_FEATURES if FEATURE_PROVENANCE[f] in sources]


FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "carrier_freq_ghz": "RF carrier frequency in GHz (e.g. 2.4, 3.5, 5.8 GHz).",
    "bandwidth_mhz": "Channel bandwidth in MHz affecting thermal noise floor.",
    "tx_power_dbm": "Configured transmitter output power in dBm.",
    "tx_gain_dbi": "Transmit antenna gain in dBi.",
    "rx_gain_dbi": "Receive antenna gain in dBi.",
    "distance_m": "Transmitter-receiver separation distance in meters.",
    "num_bits_per_symbol": "Modulation order bits/symbol (2=QPSK, 4=16QAM, 6=64QAM).",
    "fspl_db": "Free-Space Path Loss in dB at (distance_m, carrier_freq_ghz).",
    "rx_power_dbm": "Exact desired-signal received power in dBm, taken from the simulator (not estimated).",
    "thermal_noise_dbm": "Receiver thermal noise floor in dBm (-173.98 + 10log10(B) + NF).",
    "rssi_dbm": "Wideband Received Signal Strength Indicator (signal + interference + noise) in dBm.",
    "snr_db": "Signal-to-Noise Ratio (desired signal / thermal noise) in dB.",
    "sinr_db": "Signal-to-Interference-plus-Noise Ratio in dB.",
    "ber": "Measured Bit Error Rate from Sionna PHY demapping & hard decisions.",
    "ser": "Measured Symbol Error Rate from Sionna PHY constellation symbols.",
    "evm_pct": "Error Vector Magnitude (% RMS) between received and transmitted symbols.",
    "rx_power_norm": "Normalized baseband received symbol power E[|y|^2] (baseline ~1.0 when clean).",
    "rx_amp_std": "Standard deviation of received complex symbol amplitudes |y|.",
    "rx_iq_kurtosis": "Excess kurtosis of combined I/Q baseband components (sensitive to pulsed/tone/QAM interference).",
    "llr_mean_abs": "Mean absolute Log-Likelihood Ratio |LLR| from Sionna Demapper.",
    "llr_std_abs": "Standard deviation of |LLR| across demapped bits.",
    "llr_min_abs": "Minimum |LLR| across the simulated frame (worst-case bit confidence).",
    "llr_low_conf_ratio": "Fraction of bits with |LLR| < 2.0 indicating uncertain soft decisions.",
    "rssi_minus_rx_power_db": "Wideband RSSI excess above desired Rx power (dB); spikes under interference/jamming.",
    "snr_minus_sinr_db": "SNR degradation caused by interference (SNR_dB - SINR_dB).",
}


@dataclass
class DatasetArtifacts:
    """Paths and summary statistics for generated datasets."""

    raw_csv_path: Path
    raw_parquet_path: Path
    train_parquet_path: Path
    val_parquet_path: Path
    test_parquet_path: Path
    scaler_path: Path
    stats_path: Path
    statistics: Dict[str, Any]


class WirelessDatasetGenerator:
    """Generates, preprocesses, balances, and persists labelled wireless datasets."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self.env_sim = WirelessEnvironmentSimulator()

    @staticmethod
    def _planned_sinr_db(cfg: EnvironmentConfig) -> float:
        """Link-budget SINR of a configuration before random shadowing."""
        prop = compute_propagation_loss(
            distance_m=cfg.distance_m,
            carrier_freq_ghz=cfg.carrier_freq_ghz,
            tx_power_dbm=cfg.tx_power_dbm,
            tx_gain_dbi=cfg.tx_gain_dbi,
            rx_gain_dbi=cfg.rx_gain_dbi,
            bandwidth_mhz=cfg.bandwidth_mhz,
            rx_noise_figure_db=cfg.rx_noise_figure_db,
            is_los=cfg.is_los,
            obstacles=cfg.obstacles,
        )
        return compute_interference_budget(
            prop.rx_power_dbm, prop.thermal_noise_dbm, cfg.carrier_freq_ghz, cfg.rx_gain_dbi, cfg.interferers
        ).sinr_db

    def _sample_link_config(self, rng: np.random.Generator, seed: int) -> EnvironmentConfig:
        """Draw a healthy link: random settings, mild obstacles, possibly a benign neighbor."""
        while True:
            obstacles: List[ObstacleSpec] = []
            if rng.random() < 0.25:
                mat = str(rng.choice(["glass", "wood", "drywall"]))
                obstacles = [ObstacleSpec(material=mat, count=1, thickness_factor=float(rng.uniform(0.6, 1.1)))]
            interferers: List[InterfererSpec] = []
            if rng.random() < 0.25:
                interferers = [
                    InterfererSpec(
                        name="Benign-Neighbor",
                        tx_power_dbm=float(rng.uniform(5.0, 14.0)),
                        distance_m=float(rng.uniform(250.0, 700.0)),
                        frequency_overlap=float(rng.uniform(0.05, 0.20)),
                        waveform="cochannel_qam",
                    )
                ]
            cfg = EnvironmentConfig(
                carrier_freq_ghz=float(rng.choice(CARRIER_FREQS_GHZ)),
                bandwidth_mhz=float(rng.choice(BANDWIDTHS_MHZ)),
                tx_power_dbm=float(rng.uniform(*TX_POWER_RANGE_DBM)),
                tx_gain_dbi=float(rng.uniform(*ANTENNA_GAIN_RANGE_DBI)),
                rx_gain_dbi=float(rng.uniform(*ANTENNA_GAIN_RANGE_DBI)),
                rx_noise_figure_db=7.0,
                distance_m=float(np.exp(rng.uniform(*np.log(DISTANCE_RANGE_M)))),
                is_los=not obstacles,
                shadowing_std_db=1.5,
                obstacles=obstacles,
                interferers=interferers,
                modulation=str(rng.choice(["QPSK", "16QAM", "64QAM"], p=[0.45, 0.35, 0.20])),
                demapping_method=str(rng.choice(["app", "maxlog"], p=[0.7, 0.3])),
                batch_size=8,
                num_symbols_per_batch=int(rng.choice(SYMBOLS_PER_BATCH)),
                seed=seed,
            )
            if self._planned_sinr_db(cfg) >= REQUIRED_SINR_DB[cfg.modulation] + LINK_MARGIN_DB:
                return cfg

    def _sample_normal_config(self, rng: np.random.Generator, idx: int) -> EnvironmentConfig:
        return self._sample_link_config(rng, seed=self.seed + idx)

    def _sample_anomaly_config(
        self,
        rng: np.random.Generator,
        anomaly_type: str,
        idx: int,
    ) -> EnvironmentConfig:
        """Take a healthy link from the normal distribution and add one hostile condition."""
        link = self._sample_link_config(rng, seed=self.seed + 50_000 + idx)

        def _emitter(name: str, waveform: str, power, distance, overlap, duty: float = 1.0) -> InterfererSpec:
            return InterfererSpec(
                name=name,
                tx_power_dbm=float(rng.uniform(*power)),
                distance_m=float(rng.uniform(*distance)),
                frequency_overlap=float(rng.uniform(*overlap)),
                waveform=waveform,
                duty_cycle=duty,
            )

        if anomaly_type == "barrage_jamming":
            hostile = [_emitter("Barrage-Jammer", "awgn_barrage", (18.0, 34.0), (20.0, 160.0), (0.75, 1.0))]
        elif anomaly_type == "pulsed_jamming":
            duty = float(rng.uniform(0.15, 0.65))
            hostile = [_emitter("Pulsed-Jammer", "pulsed_jammer", (20.0, 36.0), (20.0, 150.0), (0.70, 1.0), duty)]
        elif anomaly_type == "tone_jamming":
            hostile = [_emitter("Tone-Jammer", "tone_jammer", (17.0, 33.0), (20.0, 170.0), (0.80, 1.0))]
        elif anomaly_type == "cochannel_interference":
            hostile = [
                _emitter(f"Rogue-Tx-{j + 1}", "cochannel_qam", (16.0, 29.0), (25.0, 180.0), (0.65, 1.0))
                for j in range(int(rng.choice([1, 2])))
            ]
        elif anomaly_type == "severe_blockage":
            mat = str(rng.choice(["concrete", "metal", "brick"]))
            count = int(rng.choice([2, 3])) if mat != "metal" else int(rng.choice([1, 2]))
            blocker = ObstacleSpec(material=mat, count=count, thickness_factor=float(rng.uniform(1.0, 1.6)))
            return replace(
                link,
                is_los=False,
                shadowing_std_db=4.5,
                nlos_excess_loss_db=float(rng.uniform(5.0, 14.0)),
                obstacles=link.obstacles + [blocker],
            )
        else:
            raise ValueError(f"Unknown anomaly_type '{anomaly_type}'.")
        return replace(link, interferers=link.interferers + hostile)

    def generate_raw_dataframe(
        self,
        n_normal: int = 1200,
        n_abnormal: int = 400,
    ) -> pd.DataFrame:
        """Simulate n_normal normal and n_abnormal abnormal samples with metadata."""
        rng = np.random.default_rng(self.seed)
        records: List[Dict[str, Any]] = []

        for i in range(n_normal):
            cfg = self._sample_normal_config(rng, i)
            res = self.env_sim.simulate(cfg, return_arrays=False)
            row = res.to_feature_dict()
            row["sample_id"] = len(records)
            row["label"] = 0
            row["anomaly_type"] = "normal"
            records.append(row)

        attack_classes = list(ANOMALY_TYPES[1:])
        per_class = n_abnormal // len(attack_classes)
        remainder = n_abnormal % len(attack_classes)

        idx_counter = 0
        for cls_idx, atype in enumerate(attack_classes):
            count = per_class + (1 if cls_idx < remainder else 0)
            for _ in range(count):
                cfg = self._sample_anomaly_config(rng, atype, idx_counter)
                res = self.env_sim.simulate(cfg, return_arrays=False)
                row = res.to_feature_dict()
                row["sample_id"] = len(records)
                row["label"] = 1
                row["anomaly_type"] = atype
                records.append(row)
                idx_counter += 1

        df = pd.DataFrame(records)
        # Clean sentinel -300 dBm for zero-interference rows -> clamp to physical floor -150 dBm
        df["interference_power_dbm"] = df["interference_power_dbm"].clip(lower=-150.0)
        # Deterministic shuffle
        df = df.sample(frac=1.0, random_state=self.seed).reset_index(drop=True)
        return df

    @staticmethod
    def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
        """Sanitize missing/infinite values, enforce numeric dtypes, and clip extremes."""
        clean = df.copy()
        clean.replace([np.inf, -np.inf], np.nan, inplace=True)
        for col in TELEMETRY_FEATURES:
            if col not in clean.columns:
                continue
            clean[col] = pd.to_numeric(clean[col], errors="coerce")
            if clean[col].isna().any():
                med = clean[col].median()
                clean[col] = clean[col].fillna(0.0 if pd.isna(med) else med)

        # Apply consistent physical/numeric bounds across training & live inference
        bounds = {
            "ber": (0.0, 0.5),
            "ser": (0.0, 1.0),
            "llr_low_conf_ratio": (0.0, 1.0),
            "evm_pct": (0.0, 5000.0),
            "rx_power_norm": (0.0, 1000.0),
            "rx_amp_std": (0.0, 1000.0),
            "rx_iq_kurtosis": (-10.0, 100.0),
            "llr_mean_abs": (0.0, 1e5),
            "llr_std_abs": (0.0, 1e5),
            "llr_min_abs": (0.0, 1e5),
        }
        for col, (lo, hi) in bounds.items():
            if col in clean.columns:
                clean[col] = clean[col].clip(lower=lo, upper=hi)
        return clean

    @staticmethod
    def balance_training_split(
        train_df: pd.DataFrame,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Return train_df plus jittered minority copies so both labels are equally common.

        For final model fitting only. Never call this before a cross-validation split:
        use `src.datasets.balancing.make_oversampler` inside the CV pipeline instead.
        """
        x = train_df[TELEMETRY_FEATURES].to_numpy(dtype=np.float64)
        synth, source, _ = synthesize_minority(x, train_df["label"].to_numpy(), TELEMETRY_FEATURES, seed)
        if len(source) == 0:
            return train_df.copy()
        synth_df = train_df.iloc[source].copy()
        synth_df[TELEMETRY_FEATURES] = synth
        balanced = pd.concat([train_df, synth_df], ignore_index=True)
        return balanced.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    def build_and_save(
        self,
        n_normal: int = 1200,
        n_abnormal: int = 400,
        output_prefix: str = "wireless_dataset",
    ) -> DatasetArtifacts:
        """Run full Phase 3 pipeline and persist raw/processed CSV & Parquet artifacts."""
        ensure_project_dirs()
        raw_df = self.generate_raw_dataframe(n_normal=n_normal, n_abnormal=n_abnormal)
        clean_df = self.preprocess_dataframe(raw_df)

        raw_csv = DATA_RAW_DIR / f"{output_prefix}_raw.csv"
        raw_pq = DATA_RAW_DIR / f"{output_prefix}_raw.parquet"
        raw_df.to_csv(raw_csv, index=False)
        raw_df.to_parquet(raw_pq, index=False)

        # Stratified 70 / 15 / 15 split preserving anomaly_type proportions (with small-n fallback)
        strat_col_1 = clean_df["anomaly_type"] if clean_df["anomaly_type"].value_counts().min() >= 3 else clean_df["label"]
        train_df, temp_df = train_test_split(
            clean_df,
            test_size=0.30,
            stratify=strat_col_1,
            random_state=self.seed,
        )
        strat_col_2 = temp_df["anomaly_type"] if temp_df["anomaly_type"].value_counts().min() >= 2 else (
            temp_df["label"] if temp_df["label"].value_counts().min() >= 2 else None
        )
        val_df, test_df = train_test_split(
            temp_df,
            test_size=0.50,
            stratify=strat_col_2,
            random_state=self.seed,
        )

        train_df = train_df.reset_index(drop=True)
        val_df = val_df.reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)

        # Fit RobustScaler on training features only
        scaler = RobustScaler()
        scaler.fit(train_df[TELEMETRY_FEATURES].to_numpy(dtype=np.float64))
        scaler_path = DATA_PROCESSED_DIR / f"{output_prefix}_scaler.joblib"
        joblib.dump(scaler, scaler_path)

        train_pq = DATA_PROCESSED_DIR / f"{output_prefix}_train.parquet"
        val_pq = DATA_PROCESSED_DIR / f"{output_prefix}_val.parquet"
        test_pq = DATA_PROCESSED_DIR / f"{output_prefix}_test.parquet"

        train_df.to_parquet(train_pq, index=False)
        val_df.to_parquet(val_pq, index=False)
        test_df.to_parquet(test_pq, index=False)

        # Also export CSV versions for convenience & inspection
        train_df.to_csv(DATA_PROCESSED_DIR / f"{output_prefix}_train.csv", index=False)
        val_df.to_csv(DATA_PROCESSED_DIR / f"{output_prefix}_val.csv", index=False)
        test_df.to_csv(DATA_PROCESSED_DIR / f"{output_prefix}_test.csv", index=False)

        stats = {
            "total_samples": int(len(clean_df)),
            "num_features": len(TELEMETRY_FEATURES),
            "features": TELEMETRY_FEATURES,
            "feature_descriptions": FEATURE_DESCRIPTIONS,
            "feature_provenance": FEATURE_PROVENANCE,
            "label_counts": {str(k): int(v) for k, v in clean_df["label"].value_counts().items()},
            "anomaly_type_counts": {
                str(k): int(v) for k, v in clean_df["anomaly_type"].value_counts().items()
            },
            "splits": {
                "train": len(train_df),
                "val": len(val_df),
                "test": len(test_df),
            },
            "class_means_by_label": clean_df.groupby("label")[
                ["rx_power_dbm", "rssi_dbm", "snr_db", "sinr_db", "ber", "evm_pct", "llr_mean_abs"]
            ]
            .mean()
            .round(4)
            .to_dict(orient="index"),
            "feature_summary": clean_df[TELEMETRY_FEATURES].describe().round(4).to_dict(),
        }
        stats_path = RESULTS_DIR / "dataset_statistics.json"
        stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

        return DatasetArtifacts(
            raw_csv_path=raw_csv,
            raw_parquet_path=raw_pq,
            train_parquet_path=train_pq,
            val_parquet_path=val_pq,
            test_parquet_path=test_pq,
            scaler_path=scaler_path,
            stats_path=stats_path,
            statistics=stats,
        )
