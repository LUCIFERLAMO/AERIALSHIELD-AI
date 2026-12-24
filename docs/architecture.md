# AerialShield AI — System Architecture

## 1. Design Principles

1. **Strict Separation of Concerns**: Physical-layer simulation (`communication/`), RF propagation (`propagation/`, `interference/`, `environment/`), dataset curation (`datasets/`), ML detection (`anomaly_detection/`), offensive evaluation (`adversarial_security/`), defenses (`defenses/`), and UI (`dashboard/`) are decoupled into independent Python packages.
2. **Physical Grounding & Zero Oracle Leakage**: Supervised and unsupervised ML detectors consume only observable receiver/channel telemetry (`OBSERVABLE_FEATURES`), never ground-truth scenario tags (`num_interferers`, `obstacle_loss_db`, `is_los`, `anomaly_type`).
3. **Reproducibility**: Central `set_global_seed()` synchronizes Python `random`, `numpy`, `torch`, and `sionna.phy.config.seed`.

## 2. Module Dataflow

```mermaid
flowchart TD
    CFG["EnvironmentConfig<br/>(Tx/Rx, Freq, Obstacles, Interferers, Mod)"] --> PROP["propagation/channel_models.py<br/>FSPL + Log-Distance + Material Loss -> Rx Power & SNR"]
    CFG --> INTF["interference/interference_model.py<br/>Co-channel & Jammer Power -> RSSI & SINR"]
    PROP --> ENV["environment/wireless_env.py"]
    INTF --> ENV
    PHY["communication/phy_simulator.py<br/>Sionna BinarySource -> Mapper -> AWGN -> Demapper"] --> ENV
    ENV -->|"Observable Telemetry"| DS["datasets/dataset_generator.py<br/>Stratified Splits, Balancing, RobustScaler"]
    DS --> DET["anomaly_detection/detector.py<br/>RF, XGBoost, IsolationForest, Autoencoder"]
    DET --> ADV["adversarial_security/attacks.py<br/>PGD, Surrogate FGSM, Query Evasion, Spoof, Poison"]
    ADV --> DEF["defenses/defensive_suite.py<br/>Adv. Training, Physics Invariants, OOD Gate, PSI/KS"]
    ENV --> UI["dashboard/app.py (Streamlit)"]
    DET --> UI
    ADV --> UI
    DEF --> UI
```

## 3. Baseband & Link-Budget Normalization

- Desired transmitted symbols from Sionna `Mapper` are unit-energy normalized ($\mathbb{E}[|x|^2] = 1$).
- Thermal noise power over receiver bandwidth $B$ (Hz) with noise figure $NF$ (dB) is $N_{\text{thermal}} = -173.977 + 10\log_{10}(B) + NF\text{ (dBm)}$.
- Normalized thermal noise variance in Sionna baseband is $\sigma_n^2 = 10^{-\text{SNR}_{\text{dB}}/10}$.
- Each interferer $k$ adds complex baseband interference scaled by $\sqrt{I_{k,\text{mW}} / P_{\text{rx, mW}}}$, yielding wideband $\text{RSSI} = 10\log_{10}(P_{\text{rx,mW}} + I_{\text{mW}} + N_{\text{mW}})$ and effective demapper noise variance $N_{\text{eff}} = 10^{-\text{SINR}_{\text{dB}}/10}$.
