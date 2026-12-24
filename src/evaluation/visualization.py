"""Publication-grade Matplotlib/Seaborn figures for Phases 1-6."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import DATA_PROCESSED_DIR, FIGURES_DIR, RESULTS_DIR, ensure_project_dirs

sns.set_theme(style="whitegrid", context="notebook")


def plot_phase1_ber_curves(phy_rows: List[Dict], out_path: Path | None = None) -> Path:
    ensure_project_dirs()
    df = pd.DataFrame(phy_rows)
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    colors = {"QPSK": "#1f77b4", "16QAM": "#ff7f0e", "64QAM": "#2ca02c"}

    for mod, grp in df.groupby("modulation"):
        app_df = grp[grp["demapping_method"] == "app"].sort_values("ebno_db")
        max_df = grp[grp["demapping_method"] == "maxlog"].sort_values("ebno_db")
        c = colors.get(mod, "#333333")
        ax.semilogy(app_df["ebno_db"], np.clip(app_df["ber"], 1e-6, 1.0), "o-", color=c, label=f"{mod} (Sionna APP)")
        ax.semilogy(max_df["ebno_db"], np.clip(max_df["ber"], 1e-6, 1.0), "s--", color=c, alpha=0.7, label=f"{mod} (Sionna Max-Log)")
        ax.semilogy(app_df["ebno_db"], np.clip(app_df["theoretical_ber"], 1e-6, 1.0), ":", color=c, alpha=0.9, label=f"{mod} (Theory)")

    ax.set_title("Phase 1: NVIDIA Sionna AWGN BER vs Eb/N0 (APP vs Max-Log & Theory)")
    ax.set_xlabel("Eb/N0 (dB)")
    ax.set_ylabel("Bit Error Rate (BER)")
    ax.set_ylim(1e-5, 0.6)
    ax.grid(True, which="both", linestyle="--", alpha=0.5)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    target = out_path or (FIGURES_DIR / "phase1_ber_curves.png")
    fig.savefig(target, dpi=180)
    plt.close(fig)
    return target


def plot_phase2_environment(env_df: pd.DataFrame, out_path: Path | None = None) -> Path:
    ensure_project_dirs()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    for scen, grp in env_df.groupby("scenario"):
        grp = grp.sort_values("distance_m")
        axes[0].semilogy(grp["distance_m"], np.clip(grp["ber"], 1e-5, 0.6), "o-", label=scen)
        axes[1].plot(grp["distance_m"], grp["sinr_db"], "s-", label=scen)

    axes[0].set_title("Phase 2: BER vs Distance Across Environments")
    axes[0].set_xlabel("Distance (m)")
    axes[0].set_ylabel("BER")
    axes[0].grid(True, which="both", alpha=0.4)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Phase 2: Effective SINR vs Distance Across Environments")
    axes[1].set_xlabel("Distance (m)")
    axes[1].set_ylabel("SINR (dB)")
    axes[1].grid(True, alpha=0.4)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    target = out_path or (FIGURES_DIR / "phase2_environment_comparison.png")
    fig.savefig(target, dpi=180)
    plt.close(fig)
    return target


def plot_phase3_dataset_eda(df: pd.DataFrame, out_path: Path | None = None) -> Path:
    ensure_project_dirs()
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9))

    counts = df["anomaly_type"].value_counts()
    sns.barplot(x=counts.values, y=counts.index, ax=axes[0, 0], palette="viridis", hue=counts.index, legend=False)
    axes[0, 0].set_title("Class & Anomaly Type Distribution")
    axes[0, 0].set_xlabel("Sample Count")

    sns.boxplot(data=df, x="anomaly_type", y="sinr_db", ax=axes[0, 1], palette="Set2", hue="anomaly_type", legend=False)
    axes[0, 1].set_title("SINR (dB) by Wireless Condition")
    axes[0, 1].tick_params(axis="x", rotation=25)

    sns.scatterplot(
        data=df.sample(min(800, len(df)), random_state=42),
        x="rssi_dbm",
        y="sinr_db",
        hue="anomaly_type",
        alpha=0.75,
        ax=axes[1, 0],
    )
    axes[1, 0].set_title("RSSI vs SINR Separability (Jamming vs Blockage vs Normal)")
    axes[1, 0].legend(fontsize=7, loc="lower left")

    corr_cols = ["rx_power_dbm", "rssi_dbm", "snr_db", "sinr_db", "ber", "evm_pct", "llr_mean_abs", "rx_iq_kurtosis", "label"]
    corr = df[corr_cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=axes[1, 1], annot_kws={"size": 7})
    axes[1, 1].set_title("Feature Correlation Matrix")

    fig.tight_layout()
    target = out_path or (FIGURES_DIR / "phase3_dataset_eda.png")
    fig.savefig(target, dpi=180)
    plt.close(fig)
    return target


def plot_phase4_models(phase4_json: Dict, out_path: Path | None = None) -> Path:
    ensure_project_dirs()
    evals = phase4_json["evaluations"]
    df = pd.DataFrame(evals.values())
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    melted = df.melt(
        id_vars="model_name",
        value_vars=["precision", "recall", "f1_score", "roc_auc"],
        var_name="metric",
        value_name="score",
    )
    sns.barplot(data=melted, x="model_name", y="score", hue="metric", ax=axes[0])
    axes[0].set_ylim(0, 1.08)
    axes[0].set_title("Phase 4: Anomaly Detector Comparison (Held-out Test)")
    axes[0].tick_params(axis="x", rotation=15)

    mi = phase4_json.get("feature_importances_mi", {})
    top_mi = sorted(mi.items(), key=lambda t: t[1], reverse=True)[:10]
    if top_mi:
        names, vals = zip(*top_mi)
        sns.barplot(x=list(vals), y=list(names), ax=axes[1], palette="magma", hue=list(names), legend=False)
        axes[1].set_title("Top 10 Features by Mutual Information")
        axes[1].set_xlabel("Mutual Information Score")

    fig.tight_layout()
    target = out_path or (FIGURES_DIR / "phase4_model_comparison.png")
    fig.savefig(target, dpi=180)
    plt.close(fig)
    return target


def plot_phase5_adversarial(phase5_json: Dict, out_path: Path | None = None) -> Path:
    ensure_project_dirs()
    ev_df = pd.DataFrame(phase5_json["evasion_results"])
    po_df = pd.DataFrame(phase5_json["poisoning_results"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    sns.barplot(
        data=ev_df[(ev_df["epsilon"] == ev_df["epsilon"].max()) | ev_df["epsilon"].isna()],
        x="target_model",
        y="evasion_success_rate",
        hue="attack_name",
        ax=axes[0],
    )
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Phase 5: Evasion Success Rate (eps = spoof strength = 1.0, and replay)")
    axes[0].set_ylabel("Evasion Success Rate")
    axes[0].set_xlabel("")
    axes[0].legend(title=None, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=4, fontsize=9)

    sns.lineplot(
        data=po_df,
        x="poison_rate",
        y="poisoned_recall",
        hue="target_model",
        style="poison_type",
        markers=True,
        ax=axes[1],
    )
    axes[1].set_ylim(0.5, 1.05)
    axes[1].set_title("Phase 5: Clean-Test Recall Under Training Poisoning")
    axes[1].set_xlabel("Poisoning Rate")
    axes[1].set_ylabel("Test Recall")

    fig.tight_layout()
    target = out_path or (FIGURES_DIR / "phase5_adversarial_impact.png")
    fig.savefig(target, dpi=180)
    plt.close(fig)
    return target


def plot_phase6_defenses(phase6_json: Dict, out_path: Path | None = None) -> Path:
    ensure_project_dirs()
    df = pd.DataFrame(phase6_json["evasion_defense_comparison"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=True)
    panels = (
        (axes[0], "f1", "F1-score (higher is better)"),
        (axes[1], "evasion_rate", "Evasion rate (lower is better)"),
    )
    for ax, metric, title in panels:
        melted = df.melt(
            id_vars="scenario",
            value_vars=[f"baseline_{metric}", f"defended_{metric}"],
            var_name="system",
            value_name=metric,
        )
        melted["system"] = melted["system"].map(
            {f"baseline_{metric}": "Undefended", f"defended_{metric}": "DefensiveShield"}
        )
        sns.barplot(data=melted, y="scenario", x=metric, hue="system", ax=ax, palette=["#ff7f0e", "#1f77b4"])
        ax.set_xlim(0, 1.12)
        for bars in ax.containers:
            ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
        ax.set_title(f"Phase 6: {title}")
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.get_legend().remove()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))

    fig.tight_layout()
    target = out_path or (FIGURES_DIR / "phase6_defense_comparison.png")
    fig.savefig(target, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return target


def plot_feature_ablation(report: Dict, out_path: Path | None = None) -> Path:
    """Test F1 (with 95% interval) and ROC-AUC per feature set."""
    ensure_project_dirs()
    names = list(report)
    best = [report[n]["best_model_test"] for n in names]
    f1 = np.array([b["f1_score"] for b in best])
    ci = np.array([b["f1_ci95"] for b in best])
    err = np.clip(np.vstack([f1 - ci[:, 0], ci[:, 1] - f1]), 0.0, None)
    pos = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(pos - 0.2, f1, 0.4, yerr=err, capsize=4, color="#1f77b4", label="F1 (95% interval)")
    ax.bar(pos + 0.2, [b["roc_auc"] for b in best], 0.4, color="#9ecae1", label="ROC-AUC")
    ax.axhline(0.5, color="grey", linestyle="--", linewidth=1, label="ROC-AUC of a random guess")
    ax.set_xticks(pos, [f"{n}\n({len(report[n]['features'])} features)" for n in names])
    ax.set_ylim(0, 1.08)
    ax.set_title("Detection without simulator ground truth (best model by validation F1)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    fig.tight_layout()
    target = out_path or (FIGURES_DIR / "feature_ablation.png")
    fig.savefig(target, dpi=180)
    plt.close(fig)
    return target


def generate_model_figures() -> List[Path]:
    """Redraw every figure that depends on the dataset or the trained models."""

    def _load(name: str) -> Dict:
        return json.loads((RESULTS_DIR / name).read_text(encoding="utf-8"))

    return [
        plot_phase3_dataset_eda(pd.read_parquet(DATA_PROCESSED_DIR / "wireless_dataset_train.parquet")),
        plot_phase4_models(_load("phase4_model_comparison.json")),
        plot_phase5_adversarial(_load("phase5_adversarial_results.json")),
        plot_phase6_defenses(_load("phase6_defense_results.json")),
        plot_feature_ablation(_load("feature_ablation.json")),
    ]


def generate_all_figures(phy_rows: List[Dict], env_df: pd.DataFrame) -> List[Path]:
    """Generate and save all figures from live simulation outputs & JSON artifacts."""
    paths = [plot_phase1_ber_curves(phy_rows), plot_phase2_environment(env_df), *generate_model_figures()]
    return paths
