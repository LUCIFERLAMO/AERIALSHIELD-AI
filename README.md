# AerialShield AI

**AI-Powered Wireless Communication Simulation, Anomaly Detection, and Adversarial Security Research Platform**

AerialShield AI is an end-to-end cybersecurity and wireless communications research system built with **NVIDIA Sionna 2.2.1**, **PyTorch**, **scikit-learn**, **XGBoost**, and **Streamlit**. It couples a physical-layer digital link simulator with realistic RF propagation, obstacle attenuation, and multi-transmitter jamming/interference models to generate labelled telemetry datasets, train and benchmark AI anomaly detectors, evaluate adversarial attacks (evasion, telemetry spoofing, label-flipping, and backdoor poisoning), and validate multi-layered defensive mechanisms through an integrated interactive dashboard.

---

## Architecture Overview

```mermaid
flowchart LR
    P1["Phase 1: Sionna PHY<br/>QPSK/16QAM/64QAM, AWGN, APP/Max-Log LLR"] --> P2["Phase 2: RF Environment<br/>FSPL, Obstacles, LoS/NLoS, Interference, SINR"]
    P2 --> P3["Phase 3: Dataset Pipeline<br/>2,000 Samples, Stratified Splits, Balancing, CSV/Parquet"]
    P3 --> P4["Phase 4: Anomaly Detection<br/>RF, XGBoost, Isolation Forest, PyTorch Autoencoder"]
    P4 --> P5["Phase 5: Adversarial Security<br/>PGD, Surrogate FGSM, Black-Box Query, Spoofing, Poisoning"]
    P5 --> P6["Phase 6: Defensive Shield<br/>Adv. Training, Physics Checks, Robust Features, PSI/KS Monitor"]
    P6 --> P7["Phase 7: Streamlit Dashboard<br/>Live Config, Plots, AI Verdict, Attack/Defense Lab, History"]
```

---

## Project Structure

```text
air_shield_project/
├── main.py                         # Unified CLI entrypoint (pipeline or dashboard)
├── requirements.txt                # Reproducible Python dependencies
├── README.md                       # Project overview & quickstart
├── src/
│   ├── config.py                   # Central configs, physical constants, seeding
│   ├── communication/              # Phase 1: NVIDIA Sionna PHY link simulator
│   ├── propagation/                # Phase 2: FSPL, log-distance, obstacle losses
│   ├── interference/               # Phase 2: Multi-jammer power & I/Q waveforms
│   ├── environment/                # Phase 2: Combined RF environment + Sionna link
│   ├── datasets/                   # Phase 3: Labelled dataset generation & balancing
│   ├── anomaly_detection/          # Phase 4: RF, XGBoost, Isolation Forest, Autoencoder
│   ├── adversarial_security/       # Phase 5: Evasion, spoofing, & poisoning attacks
│   ├── defenses/                   # Phase 6: Hardened ensemble, validation, sanitizer, drift
│   ├── evaluation/                 # End-to-end experiment runner, history, figures
│   └── dashboard/                  # Phase 7: Integrated Streamlit application
├── data/
│   ├── raw/                        # Raw simulated CSV & Parquet datasets
│   └── processed/                  # Stratified train/val/test & balanced splits + scaler
├── models/                         # Saved joblib bundles & PyTorch AE weights
├── experiments/                    # Timestamped JSONL experiment history
├── results/                        # JSON evaluation metrics, CSV sweeps, & figures
├── reports/                        # Technical research & security findings report
├── docs/                           # Architecture, API, & feature documentation
└── tests/                          # Unit & end-to-end pytest suite
```

---

## Key Verified Results

- **Phase 1 (Sionna PHY Validation)**: Simulated BER matches closed-form AWGN theory across QPSK, 16-QAM, and 64-QAM (e.g., QPSK at $E_b/N_0 = 4.0\text{ dB}$: simulated `0.01190` vs theory `0.01250`; 16-QAM at $8.0\text{ dB}$: `0.00935` vs `0.00925`).
- **Phase 2 (Environment Physics)**: Free-space path loss, material-dependent obstacle losses (`glass < wood < brick < concrete < metal`), and barrage/pulsed/tone/co-channel interferers produce realistic RSSI spikes alongside SINR/BER collapse.
- **Phase 3 (Dataset)**: 2,000 simulated samples (1,500 normal, 500 abnormal across 5 anomaly classes), 23 observable receiver/link features, zero-leakage `RobustScaler`, and balanced training split saved in CSV and Parquet.
- **Phase 4 (Clean Anomaly Detection)**:
  - Random Forest: `F1 = 1.0000`, `ROC-AUC = 1.0000`
  - XGBoost: `F1 = 0.9868`, `ROC-AUC = 1.0000`
  - Isolation Forest (unsupervised): `F1 = 0.8451`, `ROC-AUC = 0.9784`
  - PyTorch Autoencoder (unsupervised): `F1 = 0.8383`, `ROC-AUC = 0.9767`
- **Phase 5 (Adversarial Vulnerability)**:
  - `Surrogate_FGSM` ($\epsilon = 1.0$) collapsed baseline XGBoost F1 from `0.987` to `0.026` (`98.7%` evasion) and Random Forest from `1.000` to `0.125` (`93.3%` evasion).
  - `Telemetry_Spoofing` (`0.95`) caused `100.0%` evasion on XGBoost and `77.3%` on Random Forest.
  - `Backdoor_Trigger` poisoning at just `5%` achieved `96.0%–100.0%` test bypass while preserving clean F1.
- **Phase 6 (Defensive Shield Recovery)**:
  - Against `Surrogate_FGSM` ($\epsilon = 1.0$): F1 recovered from `0.026` to `0.987` (`0.0%` evasion).
  - Against `Telemetry_Spoof` (`0.75`): F1 recovered from `0.000` to `0.966` (`4.0%` evasion).
  - Against `AE_PGD_WhiteBox` ($\epsilon = 1.0$): F1 recovered from `0.732` to `0.987` (`0.0%` evasion).
  - Training data sanitization recovered `30%` label-flip F1 from `0.908` to `0.980` (`+0.072`).

---

## Installation & Execution

### 1. Environment Setup (Python 3.12 / >=3.11)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Run Full Phases 1–6 Pipeline
```powershell
.\.venv\Scripts\python.exe main.py --mode pipeline --n-normal 1500 --n-abnormal 500 --seed 42
```

### 3. Launch Integrated Streamlit Dashboard (Phase 7)
```powershell
.\.venv\Scripts\python.exe main.py --mode dashboard --port 8501
```

### 4. Run Automated Test Suite (Phase 8)
```powershell
.\.venv\Scripts\python.exe -m pytest -v tests/
```

---

## Documentation & Reports

- [System Architecture](docs/architecture.md)
- [API Reference](docs/api_reference.md)
- [Dataset & Feature Specification](docs/features.md)
- [MSc Research & Security Findings Report](reports/research_report.md)
