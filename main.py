"""AerialShield AI — Unified CLI entrypoint for simulation, ML security, and dashboard."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

from src.config import PROJECT_ROOT
from src.evaluation.experiments import run_full_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AerialShield AI: Wireless Simulation, Anomaly Detection & Adversarial Security Platform"
    )
    parser.add_argument(
        "--mode",
        choices=["pipeline", "dashboard"],
        default="pipeline",
        help="Run end-to-end Phases 1-6 pipeline or launch the Phase 7 Streamlit dashboard.",
    )
    parser.add_argument("--n-normal", type=int, default=1500, help="Normal samples for dataset generation.")
    parser.add_argument("--n-abnormal", type=int, default=500, help="Abnormal samples for dataset generation.")
    parser.add_argument("--seed", type=int, default=42, help="Global reproducibility seed.")
    parser.add_argument(
        "--skip-regen",
        action="store_true",
        help="Reuse existing processed datasets if present.",
    )
    parser.add_argument("--port", type=int, default=8501, help="Streamlit dashboard port.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "dashboard":
        app_path = Path(PROJECT_ROOT) / "src" / "dashboard" / "app.py"
        cmd = [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app_path),
            "--server.port",
            str(args.port),
            "--server.headless",
            "true",
        ]
        raise SystemExit(subprocess.call(cmd))

    summary = run_full_pipeline(
        n_normal=args.n_normal,
        n_abnormal=args.n_abnormal,
        seed=args.seed,
        regenerate_dataset=not args.skip_regen,
    )
    print(json.dumps(
        {
            "best_model": summary["best_model"],
            "phy_rows_count": summary["phy_rows_count"],
            "env_rows_count": summary["env_rows_count"],
            "figures": summary["figures"],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
