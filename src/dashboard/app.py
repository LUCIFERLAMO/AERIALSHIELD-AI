"""Phase 7: Integrated Streamlit Dashboard for AerialShield AI.

Connects directly to the live NVIDIA Sionna PHY simulator, Phase 2 wireless
environment simulator, Phase 3 dataset generator, Phase 4 AI detectors,
Phase 5 adversarial evaluator, Phase 6 defensive shield, and experiment history.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

# Ensure project root is on sys.path when launched via `streamlit run src/dashboard/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.adversarial_security import AdversarialSecurityEvaluator
from src.anomaly_detection import AnomalyDetectionSuite
from src.config import (
    DATA_PROCESSED_DIR,
    EnvironmentConfig,
    FIGURES_DIR,
    InterfererSpec,
    MODELS_DIR,
    ObstacleSpec,
    RESULTS_DIR,
)
from src.dashboard.charts import (
    make_confusion_matrix_figure,
    make_constellation_figure,
    make_distance_sweep_figure,
    make_llr_histogram,
)
from src.datasets import TELEMETRY_FEATURES, WirelessDatasetGenerator
from src.defenses import DefensiveShield, validate_physical_inputs
from src.environment import WirelessEnvironmentSimulator
from src.evaluation.experiments import (
    append_experiment_record,
    load_experiment_history,
    retrain_security_stack,
)
from src.evaluation.visualization import generate_model_figures
from src.propagation import MATERIAL_ATTENUATION_DB

st.set_page_config(
    page_title="AerialShield AI — Wireless Security & Simulation Platform",
    page_icon="📡",
    layout="wide",
)


@st.cache_resource
def load_backend_models():
    suite_path = MODELS_DIR / "anomaly_detection_suite.joblib"
    shield_path = MODELS_DIR / "defensive_shield.joblib"
    suite = AnomalyDetectionSuite.load(suite_path) if suite_path.exists() else None
    shield = DefensiveShield.load(shield_path) if shield_path.exists() else None
    return suite, shield


def load_json_if_exists(path: Path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def main() -> None:
    st.title("📡 AerialShield AI — Wireless Communication & Adversarial AI Security")
    st.caption(
        "Integrated NVIDIA Sionna PHY + RF Environment Simulator + ML Anomaly Detection + Adversarial Security + Defensive Shield"
    )

    suite, shield = load_backend_models()

    tabs = st.tabs(
        [
            "1. Wireless & Environment Sim",
            "2. Dataset & EDA",
            "3. AI Anomaly Detection",
            "4. Adversarial Testing",
            "5. Defensive Mechanisms",
            "6. Experiment History",
        ]
    )

    # =========================================================================
    # TAB 1: Wireless & Environment Simulation + Live AI Inspection
    # =========================================================================
    with tabs[0]:
        st.subheader("Configure Wireless Link, Obstacles & Interference")
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("**Transmitter & PHY**")
            modulation = st.selectbox("Modulation", ["QPSK", "16QAM", "64QAM"], index=1)
            demapping_method = st.selectbox("Demapper", ["app", "maxlog"], index=0)
            carrier_freq_ghz = st.slider("Carrier Frequency (GHz)", 0.9, 28.0, 3.5, 0.1)
            bandwidth_mhz = st.selectbox("Bandwidth (MHz)", [10.0, 20.0, 40.0, 80.0], index=1)
            tx_power_dbm = st.slider("Tx Power (dBm)", 0.0, 40.0, 23.0, 1.0)
            num_symbols = st.slider("Symbols per Batch", 128, 1024, 512, 64)

        with c2:
            st.markdown("**Receiver, Distance & Obstacles**")
            tx_gain_dbi = st.number_input("Tx Gain (dBi)", 0.0, 20.0, 2.0, 0.5)
            rx_gain_dbi = st.number_input("Rx Gain (dBi)", 0.0, 20.0, 2.0, 0.5)
            rx_nf_db = st.number_input("Rx Noise Figure (dB)", 2.0, 15.0, 7.0, 0.5)
            distance_m = st.slider("Tx–Rx Distance (m)", 5.0, 1000.0, 120.0, 5.0)
            is_los = st.checkbox("Line-of-Sight (LoS)", value=True)
            shadowing_std = st.slider("Log-Normal Shadowing Std (dB)", 0.0, 8.0, 1.5, 0.5)

            use_obstacle = st.checkbox("Add Physical Obstacles", value=False)
            obstacles = []
            if use_obstacle:
                obs_mat = st.selectbox("Obstacle Material", list(MATERIAL_ATTENUATION_DB.keys()), index=5)
                obs_cnt = st.slider("Obstacle Count", 1, 5, 1)
                obs_thick = st.slider("Thickness Factor", 0.5, 2.5, 1.0, 0.1)
                obstacles.append(ObstacleSpec(material=obs_mat, count=obs_cnt, thickness_factor=obs_thick))

        with c3:
            st.markdown("**Interference & Jamming**")
            num_intf = st.slider("Number of Interferers", 0, 3, 0)
            interferers = []
            for j in range(num_intf):
                with st.expander(f"Interferer #{j + 1}", expanded=(j == 0)):
                    wf = st.selectbox(
                        f"Waveform #{j + 1}",
                        ["awgn_barrage", "cochannel_qam", "pulsed_jammer", "tone_jammer"],
                        key=f"wf_{j}",
                    )
                    ipwr = st.slider(f"Tx Power (dBm) #{j + 1}", 0.0, 40.0, 22.0, 1.0, key=f"ip_{j}")
                    idist = st.slider(f"Distance to Rx (m) #{j + 1}", 5.0, 600.0, 80.0, 5.0, key=f"id_{j}")
                    ioverlap = st.slider(f"Freq Overlap #{j + 1}", 0.05, 1.0, 1.0, 0.05, key=f"io_{j}")
                    iduty = 1.0
                    if wf == "pulsed_jammer":
                        iduty = st.slider(f"Duty Cycle #{j + 1}", 0.1, 1.0, 0.4, 0.05, key=f"idu_{j}")
                    interferers.append(
                        InterfererSpec(
                            name=f"Interferer-{j+1}",
                            tx_power_dbm=ipwr,
                            distance_m=idist,
                            frequency_overlap=ioverlap,
                            waveform=wf,
                            duty_cycle=iduty,
                        )
                    )
            sim_seed = st.number_input("Random Seed", 1, 99999, 42, 1)

        if st.button("🚀 Run Wireless Simulation & AI Inspection", type="primary"):
            cfg = EnvironmentConfig(
                carrier_freq_ghz=carrier_freq_ghz,
                bandwidth_mhz=bandwidth_mhz,
                tx_power_dbm=tx_power_dbm,
                tx_gain_dbi=tx_gain_dbi,
                rx_gain_dbi=rx_gain_dbi,
                rx_noise_figure_db=rx_nf_db,
                distance_m=distance_m,
                is_los=is_los,
                shadowing_std_db=shadowing_std,
                obstacles=obstacles,
                interferers=interferers,
                modulation=modulation,
                demapping_method=demapping_method,
                batch_size=8,
                num_symbols_per_batch=num_symbols,
                seed=int(sim_seed),
            )
            env_sim = WirelessEnvironmentSimulator()
            res = env_sim.simulate(cfg, return_arrays=True)
            feat_dict = res.to_feature_dict()
            feat_dict["interference_power_dbm"] = max(-150.0, feat_dict["interference_power_dbm"])
            st.session_state["last_sim_res"] = res
            st.session_state["last_feat_dict"] = feat_dict
            st.session_state["last_sweep"] = env_sim.run_distance_sweep(
                [25.0, 50.0, 100.0, 200.0, 350.0, 500.0], cfg
            )

            append_experiment_record(
                experiment_type="dashboard_simulation",
                config={
                    "modulation": modulation,
                    "freq_ghz": carrier_freq_ghz,
                    "distance_m": distance_m,
                    "obstacles": len(obstacles),
                    "interferers": len(interferers),
                },
                metrics={
                    "rx_power_dbm": round(feat_dict["rx_power_dbm"], 3),
                    "rssi_dbm": round(feat_dict["rssi_dbm"], 3),
                    "snr_db": round(feat_dict["snr_db"], 3),
                    "sinr_db": round(feat_dict["sinr_db"], 3),
                    "ber": round(feat_dict["ber"], 6),
                    "evm_pct": round(feat_dict["evm_pct"], 2),
                },
                notes="Live dashboard simulation run",
            )

        if "last_sim_res" in st.session_state:
            res = st.session_state["last_sim_res"]
            feat_dict = st.session_state["last_feat_dict"]

            m1, m2, m3, m4, m5, m6 = st.columns(6)
            m1.metric("Rx Power", f"{feat_dict['rx_power_dbm']:.1f} dBm")
            m2.metric("RSSI", f"{feat_dict['rssi_dbm']:.1f} dBm")
            m3.metric("SNR", f"{feat_dict['snr_db']:.1f} dB")
            m4.metric("SINR", f"{feat_dict['sinr_db']:.1f} dB")
            m5.metric("BER", f"{feat_dict['ber']:.5f}")
            m6.metric("EVM", f"{feat_dict['evm_pct']:.1f}%")

            g1, g2 = st.columns(2)
            with g1:
                st.plotly_chart(
                    make_constellation_figure(
                        res.phy.arrays["rx_symbols"],
                        res.phy.arrays["constellation_points"],
                        res.phy.modulation,
                    ),
                    width="stretch",
                )
            with g2:
                st.plotly_chart(make_llr_histogram(res.phy.arrays["llrs"]), width="stretch")

            st.plotly_chart(make_distance_sweep_figure(st.session_state["last_sweep"]), width="stretch")

            # Live AI Anomaly Detection & Defensive Shield verdict
            if suite is not None:
                st.markdown("### 🛡️ Live AI Anomaly Detection Verdict")
                row_df = WirelessDatasetGenerator.preprocess_dataframe(pd.DataFrame([feat_dict]))
                out_of_range = suite.coverage.check(row_df)[0]
                if out_of_range:
                    st.warning(
                        "**Out of training range.** The detectors never saw a link like this, so the verdicts "
                        "below are extrapolation and may be false alarms: " + "; ".join(out_of_range)
                    )
                det_rows = []
                for m_name in suite.models:
                    p, prob = suite.predict_with_model(m_name, row_df)
                    det_rows.append(
                        {
                            "Model": m_name,
                            "Prediction": "ANOMALY" if int(p[0]) == 1 else "NORMAL",
                            "Anomaly Score": round(float(prob[0]), 4),
                        }
                    )
                if shield is not None:
                    sp, sprob, pflag, uflag = shield.predict_with_safeguards(row_df)
                    det_rows.append(
                        {
                            "Model": "DefensiveShield (Hardened)",
                            "Prediction": "ANOMALY" if int(sp[0]) == 1 else "NORMAL",
                            "Anomaly Score": round(float(sprob[0]), 4),
                        }
                    )
                    st.info(
                        f"Physical Validation Flag: **{bool(pflag[0])}** | Low-Confidence Escalation: **{bool(uflag[0])}**"
                    )
                st.dataframe(pd.DataFrame(det_rows), width="stretch")

    # =========================================================================
    # TAB 2: Dataset Generation & EDA
    # =========================================================================
    with tabs[1]:
        st.subheader("Phase 3 — Labelled Wireless Dataset Generator & Statistics")
        dc1, dc2, dc3 = st.columns(3)
        n_norm = dc1.number_input("Normal Samples", 100, 5000, 1500, 100)
        n_abn = dc2.number_input("Abnormal Samples", 50, 2000, 500, 50)
        ds_seed = dc3.number_input("Dataset Seed", 1, 99999, 42, 1)

        if st.button("📦 Generate & Save New Dataset (CSV + Parquet)"):
            with st.spinner("Simulating Sionna wireless samples..."):
                ds_gen = WirelessDatasetGenerator(seed=int(ds_seed))
                artifacts = ds_gen.build_and_save(n_normal=int(n_norm), n_abnormal=int(n_abn))
                st.success(f"Saved dataset to {artifacts.raw_parquet_path} and {artifacts.train_parquet_path}")
                append_experiment_record(
                    "dataset_generation",
                    {"n_normal": int(n_norm), "n_abnormal": int(n_abn), "seed": int(ds_seed)},
                    artifacts.statistics["anomaly_type_counts"],
                    "Generated via dashboard",
                )
                st.session_state["models_stale"] = True

        ds_stats = load_json_if_exists(RESULTS_DIR / "dataset_statistics.json")
        if ds_stats:
            s1, s2, s3 = st.columns(3)
            s1.metric("Total Samples", ds_stats["total_samples"])
            s2.metric("Telemetry Features", ds_stats["num_features"])
            s3.metric("Train / Val / Test", f"{ds_stats['splits']['train']} / {ds_stats['splits']['val']} / {ds_stats['splits']['test']}")

            st.markdown("**Anomaly Class Breakdown**")
            cnt_df = pd.DataFrame(
                [{"Class": k, "Count": v} for k, v in ds_stats["anomaly_type_counts"].items()]
            )
            st.plotly_chart(px.bar(cnt_df, x="Class", y="Count", color="Class", template="plotly_dark"), width="stretch")

            train_pq = DATA_PROCESSED_DIR / "wireless_dataset_train.parquet"
            if train_pq.exists():
                sample_df = pd.read_parquet(train_pq).head(300)
                st.markdown("**Sample Telemetry Preview**")
                st.dataframe(sample_df[TELEMETRY_FEATURES[:10] + ["label", "anomaly_type"]].head(25), width="stretch")

    # =========================================================================
    # TAB 3: AI Anomaly Detection & Performance Metrics
    # =========================================================================
    with tabs[2]:
        st.subheader("Phase 4 — Model Training, Evaluation & Comparison")
        if st.button("🧠 Retrain Models & Regenerate Phase 4–6 Results"):
            with st.spinner("Retraining all models and rerunning Phases 4, 5 and 6 (takes several minutes)..."):
                stack = retrain_security_stack(seed=42)
                generate_model_figures()
            st.cache_resource.clear()
            for stale in ("live_adv_df", "models_stale"):
                st.session_state.pop(stale, None)
            st.session_state["retrain_message"] = (
                "Models, DefensiveShield and all Phase 4, 5 and 6 results regenerated. "
                f"Best model on validation: {stack['suite'].best_model_name}"
            )
            st.rerun()  # reload the cached models everywhere on the page
        if "retrain_message" in st.session_state:
            st.success(st.session_state.pop("retrain_message"))
        if st.session_state.get("models_stale"):
            st.warning("The dataset changed after these models were trained. Retrain to update the results.")

        p4 = load_json_if_exists(RESULTS_DIR / "phase4_model_comparison.json")
        if p4:
            evals_df = pd.DataFrame(p4["evaluations"].values())
            st.dataframe(
                evals_df[
                    ["model_name", "accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc", "fpr", "fnr"]
                ],
                width="stretch",
            )
            col_a, col_b = st.columns(2)
            with col_a:
                melted = evals_df.melt(
                    id_vars="model_name",
                    value_vars=["precision", "recall", "f1_score", "roc_auc"],
                    var_name="Metric",
                    value_name="Score",
                )
                st.plotly_chart(
                    px.bar(melted, x="model_name", y="Score", color="Metric", barmode="group", template="plotly_dark", title="Model Performance Comparison"),
                    width="stretch",
                )
            with col_b:
                sel_m = st.selectbox("Inspect Confusion Matrix", list(p4["evaluations"].keys()))
                st.plotly_chart(make_confusion_matrix_figure(p4["evaluations"][sel_m]), width="stretch")

            st.caption(
                f"Table shows held-out test metrics. Best model **{p4['best_model']}** was chosen on validation F1."
            )
            ablation = load_json_if_exists(RESULTS_DIR / "feature_ablation.json")
            if ablation:
                st.markdown("**Detection without simulator ground truth**")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Feature set": name,
                                "Features": len(r["features"]),
                                "Best model": r["best_model"],
                                "F1": r["best_model_test"]["f1_score"],
                                "Recall": r["best_model_test"]["recall"],
                                "ROC-AUC": r["best_model_test"]["roc_auc"],
                                "False-positive rate": r["best_model_test"]["fpr"],
                            }
                            for name, r in ablation.items()
                        ]
                    ),
                    width="stretch",
                )

            mi = p4.get("feature_importances_mi", {})
            if mi:
                mi_df = pd.DataFrame([{"Feature": k, "MI_Score": v} for k, v in sorted(mi.items(), key=lambda t: t[1], reverse=True)[:12]])
                st.plotly_chart(
                    px.bar(mi_df, x="MI_Score", y="Feature", orientation="h", template="plotly_dark", title="Top 12 Selected Features (Mutual Information)"),
                    width="stretch",
                )

    # =========================================================================
    # TAB 4: Adversarial Testing
    # =========================================================================
    with tabs[3]:
        st.subheader("Phase 5 — Adversarial AI Security & Attack Simulation")
        if suite is not None:
            ac1, ac2 = st.columns(2)
            atk_eps = ac1.slider("Perturbation Budget / Spoof Strength (ε)", 0.1, 1.5, 0.75, 0.05)
            if ac2.button("⚔️ Run Live Adversarial Evasion Benchmark"):
                train_df = pd.read_parquet(DATA_PROCESSED_DIR / "wireless_dataset_train.parquet")
                test_df = pd.read_parquet(DATA_PROCESSED_DIR / "wireless_dataset_test.parquet")
                with st.spinner("Crafting FGSM, PGD, Black-Box Query, and Telemetry Spoofing attacks..."):
                    adv_eval = AdversarialSecurityEvaluator(suite, seed=42)
                    ev_res = adv_eval.run_evasion_suite(
                        train_df,
                        test_df,
                        epsilons=(float(atk_eps),),
                        spoof_strengths=(min(float(atk_eps), 1.0),),
                        replay_pool=pd.read_parquet(DATA_PROCESSED_DIR / "wireless_dataset_val.parquet"),
                    )
                    st.session_state["live_adv_df"] = pd.DataFrame([r.to_dict() for r in ev_res])
                    append_experiment_record(
                        "adversarial_evasion",
                        {"epsilon": float(atk_eps)},
                        {"max_evasion_rate": float(st.session_state["live_adv_df"]["evasion_success_rate"].max())},
                        "Live dashboard adversarial run",
                    )

        if "live_adv_df" in st.session_state:
            st.markdown("**Live Attack Results (Selected ε)**")
            st.dataframe(st.session_state["live_adv_df"], width="stretch")

        p5 = load_json_if_exists(RESULTS_DIR / "phase5_adversarial_results.json")
        if p5:
            ev_df = pd.DataFrame(p5["evasion_results"])
            po_df = pd.DataFrame(p5["poisoning_results"])
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(
                    px.line(
                        ev_df[ev_df["epsilon"].notna()],
                        x="epsilon",
                        y="evasion_success_rate",
                        color="target_model",
                        line_dash="attack_name",
                        markers=True,
                        template="plotly_dark",
                        title="Evasion Success Rate vs Perturbation Budget (ε)",
                    ),
                    width="stretch",
                )
            with col2:
                st.plotly_chart(
                    px.line(
                        po_df,
                        x="poison_rate",
                        y="poisoned_recall",
                        color="target_model",
                        line_dash="poison_type",
                        markers=True,
                        template="plotly_dark",
                        title="Clean-Test Recall Degradation Under Data Poisoning",
                    ),
                    width="stretch",
                )

    # =========================================================================
    # TAB 5: Defensive Mechanisms
    # =========================================================================
    with tabs[4]:
        st.subheader("Phase 6 — Defensive Mechanisms & Robustness Verification")
        p6 = load_json_if_exists(RESULTS_DIR / "phase6_defense_results.json")
        if p6:
            def_df = pd.DataFrame(p6["evasion_defense_comparison"])
            st.dataframe(def_df, width="stretch")
            if p6["defense_failures"]:
                st.warning(
                    "The shield does not hold against: **" + ", ".join(p6["defense_failures"]) + "** "
                    "(20% or more of the detected anomalies get past it)."
                )

            melted_d = def_df.melt(
                id_vars="scenario",
                value_vars=["baseline_f1", "defended_f1"],
                var_name="System",
                value_name="F1_Score",
            )
            st.plotly_chart(
                px.bar(
                    melted_d,
                    x="scenario",
                    y="F1_Score",
                    color="System",
                    barmode="group",
                    template="plotly_dark",
                    title="F1-Score Recovery: Undefended Baseline vs DefensiveShield",
                ),
                width="stretch",
            )

            pm = p6["poisoning_mitigation"]
            d1, d2, d3 = st.columns(3)
            d1.metric("Label-Flip F1 (Undefended -> Sanitized)", f"{pm['undefended_poisoned_f1']:.3f} -> {pm['sanitized_defended_f1']:.3f}")
            d2.metric("Backdoor Bypass (Undefended -> Sanitized)", f"{pm['undefended_backdoor_bypass']*100:.1f}% -> {pm['sanitized_backdoor_bypass']*100:.1f}%")
            alerts = [name for name, d in p6["drift_monitoring"].items() if d["drift_alert"] and name != "Clean_Test"]
            d3.metric("Batch Drift Alerts", f"{len(alerts)} of {len(p6['drift_monitoring']) - 1} attacks")

        st.markdown("**Interactive Physical Input Validation Tester**")
        sample_source = st.session_state.get("last_feat_dict")
        if sample_source is None:
            test_pq = DATA_PROCESSED_DIR / "wireless_dataset_test.parquet"
            if test_pq.exists():
                sample_source = pd.read_parquet(test_pq).iloc[0].to_dict()
        if sample_source is not None:
            with st.form("phys_val_form"):
                base = dict(sample_source)
                vc1, vc2, vc3 = st.columns(3)
                test_rssi = vc1.number_input("Reported RSSI (dBm)", value=float(base["rssi_dbm"]))
                test_sinr = vc2.number_input("Reported SINR (dB)", value=float(base["sinr_db"]))
                test_ber = vc3.number_input("Reported BER", value=float(base["ber"]), format="%.5f")
                submitted = st.form_submit_button("Validate Telemetry Consistency")
            if submitted:
                base["rssi_dbm"] = test_rssi
                base["sinr_db"] = test_sinr
                base["ber"] = test_ber
                flags, reasons = validate_physical_inputs(pd.DataFrame([base]))
                if flags[0]:
                    st.error(f"Physical Validation FAILED: {'; '.join(reasons[0])}")
                else:
                    st.success("Physical Validation PASSED: Telemetry obeys RF link invariants.")

    # =========================================================================
    # TAB 6: Historical Experiment Results & Reports
    # =========================================================================
    with tabs[5]:
        st.subheader("Historical Experiment Results & Saved Figures")
        hist = load_experiment_history()
        if hist:
            hist_rows = []
            for h in hist:
                hist_rows.append(
                    {
                        "Timestamp (UTC)": h["timestamp_utc"],
                        "Type": h["experiment_type"],
                        "Config": json.dumps(h["config"]),
                        "Metrics": json.dumps(h["metrics"]),
                        "Notes": h.get("notes", ""),
                    }
                )
            st.dataframe(pd.DataFrame(hist_rows), width="stretch")
        else:
            st.info("No experiments logged yet.")

        st.markdown("**Saved Research Figures**")
        figs = sorted(FIGURES_DIR.glob("*.png"))
        if figs:
            cols = st.columns(2)
            for idx, fp in enumerate(figs):
                cols[idx % 2].image(str(fp), caption=fp.name, width="stretch")


if __name__ == "__main__":
    main()
