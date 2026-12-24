# AerialShield AI

**AI-Powered Wireless Communication Simulation, Anomaly Detection, and Adversarial Security Platform**

AerialShield AI is a modular cybersecurity and wireless communications research platform built with **NVIDIA Sionna**, **PyTorch**, **scikit-learn**, **XGBoost**, and **Streamlit**. It links physical-layer digital wireless simulation with RF environment modeling, automated dataset curation, AI anomaly detection, adversarial attack testing, and multi-layered defenses inside one interactive application.

---

## How AerialShield AI Works

```mermaid
flowchart LR
    A["1. Sionna PHY Link\nQPSK / 16-QAM / 64-QAM\nAPP & Max-Log Demapping"] --> B["2. RF Environment\nFSPL, Obstacles, LoS/NLoS\nCo-channel & Jammer I/Q"]
    B --> C["3. Telemetry & Datasets\n23 Observable Features\nStratified CSV & Parquet"]
    C --> D["4. AI Anomaly Detectors\nRandom Forest, XGBoost\nIsolation Forest, Autoencoder"]
    D --> E["5. Adversarial Security Lab\nPGD, Surrogate FGSM, Query\nSpoofing & Data Poisoning"]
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
    Env->>Det: Pass 23 Sanitized Observable Telemetry Features
    Det-->>User: Baseline Predictions (RF, XGBoost, IsoForest, Autoencoder)
    Env->>Def: Engineer Robust Features + Check RF Physics Invariants
    Def-->>User: Hardened Verdict, Confidence Escalation & Drift Alerts
```

---

## Adversarial Attacks vs. Defensive Shield

```mermaid
flowchart LR
    subgraph Attacks["Phase 5: Threat Vectors"]
        A1["PGD & Surrogate FGSM Evasion"]
        A2["Black-Box Query Evasion"]
        A3["Telemetry Spoofing"]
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
    A2 --> D3
    A3 --> D2
    A4 --> D5
    D1 --> V["Hardened Anomaly Verdict"]
    D2 --> V
    D3 --> V
    D4 --> V
    D5 --> V
```

---

## How to Use

### Option 1: One-Click (Windows)
- **Launch the Dashboard**: Double-click [`run_dashboard.bat`](run_dashboard.bat), then open **http://localhost:8501** in your browser.
- **Run Automated Tests**: Double-click [`run_tests.bat`](run_tests.bat).

### Option 2: Command Line (PowerShell)

1. **First-time setup** (if cloning fresh):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. **Launch the Interactive Dashboard**:
   ```powershell
   .\.venv\Scripts\python.exe main.py --mode dashboard --port 8501
   ```

3. **Run the Full End-to-End Pipeline (Phases 1–6)**:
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
air_shield_project/
├── main.py                         # CLI entrypoint (pipeline or dashboard)
├── run_dashboard.bat               # One-click dashboard launcher
├── run_tests.bat                   # One-click test runner
├── requirements.txt                # Project dependencies
├── src/
│   ├── config.py                   # Central configuration & seeding
│   ├── communication/              # Phase 1: NVIDIA Sionna PHY simulator
│   ├── propagation/                # Phase 2: FSPL, obstacles, LoS/NLoS
│   ├── interference/               # Phase 2: Multi-jammer & I/Q models
│   ├── environment/                # Phase 2: Combined RF + Sionna link
│   ├── datasets/                   # Phase 3: Dataset generation & balancing
│   ├── anomaly_detection/          # Phase 4: RF, XGBoost, IsoForest, AE
│   ├── adversarial_security/       # Phase 5: Evasion, spoofing & poisoning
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
