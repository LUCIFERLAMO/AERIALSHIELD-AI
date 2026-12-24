# AerialShield AI

[![tests](https://github.com/LUCIFERLAMO/AERIALSHIELD-AI/actions/workflows/tests.yml/badge.svg)](https://github.com/LUCIFERLAMO/AERIALSHIELD-AI/actions/workflows/tests.yml)

**Wireless link simulation, anomaly detection and adversarial security testing in one pipeline**

AerialShield AI simulates radio links with **NVIDIA Sionna**, trains models to spot jamming, interference and blockage, attacks those models, and then measures how well a layered defense holds up, **including where it fails**. It is built with PyTorch, scikit-learn, XGBoost and Streamlit.

> Everything here is simulated. No result was measured on radio hardware.

---

## Key Results

Test set: 300 simulated links (225 normal, 75 abnormal). Full tables are in the [research report](reports/research_report.md).

**Detection depends on which measurements you allow**

| Measurements available | F1 |
| :--- | :---: |
| All 25 features, 11 of them exact simulator values | 1.000 (95% interval 0.976 to 1.000) |
| Only what a receiver with pilot signals can measure | 0.980 |
| Only what a receiver can measure without pilots | **0.826** |

**The defense stops some attacks and fails against others**

*Evasion* is the share of caught anomalies that slip through once attacked. Lower is better.

| Attack | Undefended | DefensiveShield |
| :--- | :---: | :---: |
| Small perturbations (FGSM, ε = 1.0) | 10.7% | 0.0% |
| Spoofing, strength 0.75 | 32.0% | 0.0% |
| Spoofing, strength 0.85 | 33.3% | 16.0% |
| Spoofing, strength 0.95 | 36.0% | **24.0%** |
| Spoofing, strength 1.00 | 100.0% | **89.3%** |
| Replay of real normal telemetry | 100.0% | **88.0% to 100.0%** |

![Undefended model and DefensiveShield under each attack](results/figures/phase6_defense_comparison.png)

---

## How AerialShield AI Works

```mermaid
flowchart LR
    A["1. Sionna PHY Link\nQPSK / 16-QAM / 64-QAM\nAPP & Max-Log Demapping"] --> B["2. RF Environment\nFSPL, Obstacles, LoS/NLoS\nCo-channel & Jammer I/Q"]
    B --> C["3. Telemetry & Datasets\n25 Telemetry Features\nStratified CSV & Parquet"]
    C --> D["4. AI Anomaly Detectors\nRandom Forest, XGBoost\nIsolation Forest, Autoencoder"]
    D --> E["5. Adversarial Security Lab\nPGD, Surrogate FGSM, Query\nSpoofing, Replay & Poisoning"]
    E --> F["6. Defensive Shield\nAdv. Training, Physics Checks\nOOD Gate & PSI/KS Monitor"]
    F --> G["7. Streamlit Dashboard\nLive Sim, AI Verdict, Plots\n& Experiment History"]
```

---

## Package & Architecture Linkage

Each Python package under `src/` owns one layer of the pipeline and passes structured data cleanly to the next:

```mermaid
flowchart TD
    CFG["src/config.py\nGlobal Seeds & Link Configs"] --> COMM["src/communication/\nSionnaPhySimulator"]
    CFG --> PROP["src/propagation/\nFSPL & Material Penetration"]
    CFG --> INTF["src/interference/\nJammer Power & Baseband I/Q"]

    COMM --> ENV["src/environment/\nWirelessEnvironmentSimulator"]
    PROP --> ENV
    INTF --> ENV

    ENV --> DS["src/datasets/\nWirelessDatasetGenerator"]
    DS --> DET["src/anomaly_detection/\nAnomalyDetectionSuite"]
    DET --> ADV["src/adversarial_security/\nAdversarialSecurityEvaluator"]
    DET --> DEF["src/defenses/\nDefensiveShield & Drift Monitor"]
    ADV --> DEF

    ENV --> DASH["src/dashboard/app.py\nIntegrated Streamlit UI"]
    DET --> DASH
    ADV --> DASH
    DEF --> DASH
    EVAL["src/evaluation/\nPipeline Runner, Figures & History"] --> DASH
```

---

## Inside the Signal-to-Security Flow

```mermaid
sequenceDiagram
    participant User as User / Dashboard
    participant Env as WirelessEnvironmentSimulator
    participant Phy as NVIDIA Sionna PHY
    participant Det as AI Anomaly Detectors
    participant Def as DefensiveShield

    User->>Env: Configure Tx/Rx, Distance, Obstacles, Jammers
    Env->>Env: Compute FSPL, Rx Power, RSSI, SNR & SINR
    Env->>Phy: Generate Bits, Map Symbols, Add Noise + Interference
    Phy-->>Env: Return BER, SER, EVM, I/Q Stats & LLR Metrics
    Env-->>User: Constellation Plot, LLR Histogram & Distance Sweep
    Env->>Det: Pass 25 Telemetry Features
    Det-->>User: Baseline Predictions (RF, XGBoost, IsoForest, Autoencoder)
    Env->>Def: Engineer Robust Features + Check RF Physics Invariants
    Def-->>User: Hardened Verdict, Low-Confidence Flag & Range Warning
```

---

## Adversarial Attacks vs. Defensive Shield

```mermaid
flowchart LR
    subgraph Attacks["Phase 5: Threat Vectors"]
        A1["PGD & Surrogate FGSM Evasion"]
        A2["Black-Box Query Evasion"]
        A3["Telemetry Spoofing"]
        A5["Replay of Real Normal Telemetry"]
        A4["Label-Flip & Backdoor Poisoning"]
    end

    subgraph Defenses["Phase 6: DefensiveShield"]
        D1["Adversarial Training Augmentation"]
        D2["RF Physics Invariant Validator"]
        D3["Robust Log-Compressed Features"]
        D4["OOD Centroid Gate & Confidence Band"]
        D5["k-NN Sanitizer & PSI/KS Drift Monitor"]
    end

    A1 --> D1
    A1 --> D2
    A2 --> D1
    A2 --> D3
    A3 -->|"works up to about 0.85"| D1
    A4 --> D5
    A5 -->|"batch alert only"| D5
    A5 -.->|"not stopped per sample"| V
    D1 --> V["Hardened Anomaly Verdict"]
    D2 --> V
    D3 --> V
    D4 --> V
    D5 --> V
```

The physics checks catch impossible telemetry, but they flagged **0%** of spoofed and replayed rows, because that telemetry is physically consistent.

---

## Known Limitations

- **Replay is not solved.** A copied normal record looks normal. Stopping it needs signed, time-stamped telemetry or checks across time.
- **Strong spoofing gets through** from strength 0.95.
- **11 of the 25 features are exact simulator values**, such as SINR. They are listed in [docs/features.md](docs/features.md).
- **Links outside the training ranges are unreliable.** At 28 GHz, clean links are often flagged as anomalies. The dashboard shows a warning.
- **One simulated dataset and one seed**, with a flat-fading channel and no hardware validation.

---

## How to Use

### Option 1: One-Click (Windows)
- **Launch the Dashboard**: Double-click [`run_dashboard.bat`](run_dashboard.bat), then open **http://localhost:8501** in your browser.
- **Run Automated Tests**: Double-click [`run_tests.bat`](run_tests.bat).

### Option 2: Command Line (PowerShell)

On Linux, use the setup steps in [CONTRIBUTING.md](CONTRIBUTING.md#set-up-the-project), then run the commands below with `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`.

1. **First-time setup** (Python 3.12 or newer):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. **Launch the Interactive Dashboard**:
   ```powershell
   .\.venv\Scripts\python.exe main.py --mode dashboard --port 8501
   ```

3. **Run the Full End-to-End Pipeline (Phases 1–6)**. It takes about 7 minutes on a laptop CPU and overwrites `data/`, `models/` and `results/`:
   ```powershell
   .\.venv\Scripts\python.exe main.py --mode pipeline --n-normal 1500 --n-abnormal 500 --seed 42
   ```

4. **Run the Automated Test Suite**:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest -v tests/
   ```

---

## Project Structure

```text
AERIALSHIELD-AI/
├── .github/workflows/tests.yml     # Runs the tests on every push & PR
├── main.py                         # CLI entrypoint (pipeline or dashboard)
├── run_dashboard.bat               # One-click dashboard launcher
├── run_tests.bat                   # One-click test runner
├── requirements.txt                # Pinned dependencies
├── src/
│   ├── config.py                   # Central configuration & seeding
│   ├── communication/              # Phase 1: NVIDIA Sionna PHY simulator
│   ├── propagation/                # Phase 2: FSPL, obstacles, LoS/NLoS
│   ├── interference/               # Phase 2: Multi-jammer & I/Q models
│   ├── environment/                # Phase 2: Combined RF + Sionna link
│   ├── datasets/                   # Phase 3: Dataset generation & balancing
│   ├── anomaly_detection/          # Phase 4: RF, XGBoost, IsoForest, AE
│   ├── adversarial_security/       # Phase 5: Evasion, spoofing, replay & poisoning
│   ├── defenses/                   # Phase 6: Hardened shield & drift monitor
│   ├── evaluation/                 # Experiment runner, figures & history
│   └── dashboard/                  # Phase 7: Streamlit UI & Plotly charts
├── data/                           # Raw & processed CSV/Parquet datasets
├── models/                         # Saved trained models & AE weights
├── experiments/                    # Timestamped JSONL experiment history
├── results/                        # Metrics JSONs, CSV sweeps & PNG figures
├── reports/                        # Technical research & findings report
├── docs/                           # Architecture, API & feature docs
└── tests/                          # Unit & integration pytest suite
```

---

## Documentation & Reports

- [System Architecture](docs/architecture.md)
- [API Reference](docs/api_reference.md)
- [Dataset & Feature Specification](docs/features.md)
- [Research Methodology & Security Findings Report](reports/research_report.md)

---

## Contributing & License

Contributions, issues, and feature requests are welcome! See [CONTRIBUTING.md](CONTRIBUTING.md) to get started.

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.
