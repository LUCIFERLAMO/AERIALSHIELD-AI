"""Reproducible end-to-end experiment runner and JSONL history logger."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from src.adversarial_security import AdversarialSecurityEvaluator
from src.anomaly_detection import AnomalyDetectionSuite
from src.communication import SionnaPhySimulator
from src.config import (
    DATA_PROCESSED_DIR,
    EXPERIMENTS_DIR,
    EnvironmentConfig,
    InterfererSpec,
    ObstacleSpec,
    RESULTS_DIR,
    ensure_project_dirs,
)
from src.datasets import WirelessDatasetGenerator
from src.defenses import DefensiveShield
from src.environment import WirelessEnvironmentSimulator
from src.evaluation.visualization import generate_all_figures

HISTORY_FILE = EXPERIMENTS_DIR / "experiment_history.jsonl"


def append_experiment_record(
    experiment_type: str,
    config: Dict[str, Any],
    metrics: Dict[str, Any],
    notes: str = "",
) -> Dict[str, Any]:
    """Append a timestamped experiment run record to experiment_history.jsonl."""
    ensure_project_dirs()
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_type": experiment_type,
        "config": config,
        "metrics": metrics,
        "notes": notes,
    }
    with HISTORY_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    return record


def load_experiment_history(limit: int = 200) -> List[Dict[str, Any]]:
    """Read historical experiment records from disk (newest first)."""
    if not HISTORY_FILE.exists():
        return []
    rows: List[Dict[str, Any]] = []
    for line in HISTORY_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return list(reversed(rows[-limit:]))


def run_phase1_and_phase2_benchmarks(seed: int = 42) -> tuple[list[dict], pd.DataFrame]:
    """Execute Phase 1 Eb/N0 sweep and Phase 2 environmental comparison sweeps."""
    ensure_project_dirs()
    phy_rows = SionnaPhySimulator.run_ebno_sweep(
        ebno_db_values=[0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0],
        modulations=("QPSK", "16QAM", "64QAM"),
        demapping_methods=("app", "maxlog"),
        batch_size=32,
        num_symbols_per_batch=512,
        seed=seed,
    )
    pd.DataFrame(phy_rows).to_csv(RESULTS_DIR / "phase1_phy_ber_sweep.csv", index=False)

    env_sim = WirelessEnvironmentSimulator()
    distances = [25.0, 50.0, 100.0, 200.0, 350.0, 500.0]
    env_scenarios = {
        "LoS_3.5GHz_Clean": EnvironmentConfig(carrier_freq_ghz=3.5, modulation="16QAM", seed=seed),
        "NLoS_Brick_3.5GHz": EnvironmentConfig(
            carrier_freq_ghz=3.5, is_los=False, obstacles=[ObstacleSpec("brick", 1)], modulation="16QAM", seed=seed
        ),
        "NLoS_Concrete_3.5GHz": EnvironmentConfig(
            carrier_freq_ghz=3.5, is_los=False, obstacles=[ObstacleSpec("concrete", 1)], modulation="16QAM", seed=seed
        ),
        "LoS_28GHz_mmWave": EnvironmentConfig(carrier_freq_ghz=28.0, modulation="16QAM", seed=seed),
        "LoS_3.5GHz_Jammer": EnvironmentConfig(
            carrier_freq_ghz=3.5,
            modulation="16QAM",
            interferers=[InterfererSpec("Barrage-Jammer", tx_power_dbm=20.0, distance_m=80.0, waveform="awgn_barrage")],
            seed=seed,
        ),
    }

    env_rows: List[Dict[str, Any]] = []
    for scen_name, base_cfg in env_scenarios.items():
        rows = env_sim.run_distance_sweep(distances, base_cfg)
        for r in rows:
            r["scenario"] = scen_name
            env_rows.append(r)

    env_df = pd.DataFrame(env_rows)
    env_df.to_csv(RESULTS_DIR / "phase2_environment_sweep.csv", index=False)
    return phy_rows, env_df


def run_full_pipeline(
    n_normal: int = 1500,
    n_abnormal: int = 500,
    seed: int = 42,
    regenerate_dataset: bool = True,
) -> Dict[str, Any]:
    """Execute Phases 1 through 6 end-to-end, save artifacts, figures, and history."""
    ensure_project_dirs()
    phy_rows, env_df = run_phase1_and_phase2_benchmarks(seed=seed)

    if regenerate_dataset or not (DATA_PROCESSED_DIR / "wireless_dataset_train.parquet").exists():
        ds_gen = WirelessDatasetGenerator(seed=seed)
        ds_artifacts = ds_gen.build_and_save(n_normal=n_normal, n_abnormal=n_abnormal)
        ds_stats = ds_artifacts.statistics
    else:
        ds_stats = json.loads((RESULTS_DIR / "dataset_statistics.json").read_text(encoding="utf-8"))

    train_df = pd.read_parquet(DATA_PROCESSED_DIR / "wireless_dataset_train.parquet")
    train_bal_df = pd.read_parquet(DATA_PROCESSED_DIR / "wireless_dataset_train_balanced.parquet")
    val_df = pd.read_parquet(DATA_PROCESSED_DIR / "wireless_dataset_val.parquet")
    test_df = pd.read_parquet(DATA_PROCESSED_DIR / "wireless_dataset_test.parquet")

    suite = AnomalyDetectionSuite(seed=seed)
    evals = suite.fit_and_evaluate(train_df, val_df, test_df, train_balanced_df=train_bal_df)

    adv_eval = AdversarialSecurityEvaluator(suite, seed=seed)
    adv_summary = adv_eval.run_all_and_save(train_df, train_bal_df, test_df)

    shield = DefensiveShield(seed=seed)
    shield.fit(suite, train_df, train_bal_df, val_df)
    def_summary = shield.evaluate_against_attacks(suite, train_df, train_bal_df, test_df)

    fig_paths = generate_all_figures(phy_rows, env_df)

    append_experiment_record(
        experiment_type="full_pipeline",
        config={"n_normal": n_normal, "n_abnormal": n_abnormal, "seed": seed},
        metrics={
            "best_baseline_model": suite.best_model_name,
            "best_baseline_f1": evals[suite.best_model_name].f1_score,
            "defended_clean_f1": def_summary["evasion_defense_comparison"][0]["defended_f1"],
            "defended_spoof_f1": next(
                r["defended_f1"] for r in def_summary["evasion_defense_comparison"] if "Spoof" in r["scenario"]
            ),
            "poison_recovery_f1": def_summary["poisoning_mitigation"]["sanitized_defended_f1"],
        },
        notes="Automated Phases 1-6 pipeline run",
    )

    return {
        "phy_rows_count": len(phy_rows),
        "env_rows_count": len(env_df),
        "dataset_stats": ds_stats,
        "best_model": suite.best_model_name,
        "phase4_evaluations": {k: v.to_dict() for k, v in evals.items()},
        "phase5_summary": adv_summary,
        "phase6_summary": def_summary,
        "figures": [str(p) for p in fig_paths],
    }
