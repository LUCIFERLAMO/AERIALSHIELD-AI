# AerialShield AI: Research Methodology, Experimental Results & Security Findings

## 1. Research Objective & Scope

AerialShield AI investigates two coupled research questions in AI-enabled wireless security:
1. Can machine learning and deep learning models reliably detect physical-layer wireless anomalies (jamming, co-channel interference, severe NLoS blockage) from simulated NVIDIA Sionna PHY and RF link telemetry?
2. How vulnerable are those detectors to adversarial evasion, telemetry spoofing, and training-data poisoning—and how effectively do physics-informed defenses restore robustness?

> **Simulation Disclaimer**: All wireless measurements in this project are generated through controlled software simulation using NVIDIA Sionna 2.2.1 and analytical RF propagation models. They do not represent physical SDR or field-test hardware measurements.

---

## 2. Methodology Across Phases 1–6

- **Phase 1 (Baseband PHY)**: End-to-end digital link in NVIDIA Sionna (`BinarySource` -> `Mapper` -> `AWGN` -> `Demapper` [`app`/`maxlog`] -> `hard_decisions` -> `compute_ber`) across QPSK, 16-QAM, and 64-QAM.
- **Phase 2 (Environment Physics)**: Combines FSPL, log-distance attenuation, material-dependent obstacle penetration (`glass`, `wood`, `drywall`, `foliage`, `brick`, `concrete`, `metal`), LoS/NLoS excess loss, and multi-waveform interferers (`awgn_barrage`, `cochannel_qam`, `pulsed_jammer`, `tone_jammer`) feeding normalized baseband interference into Sionna.
- **Phase 3 (Dataset Engineering)**: Generates 2,000 samples (75% normal, 25% abnormal across 5 classes), splits into stratified `1400 / 300 / 300` train/val/test sets, fits `RobustScaler` strictly on `train`, and constructs a balanced training split (`2,100` rows) via controlled minority oversampling.
- **Phase 4 (Detection Benchmarking)**: Evaluates two supervised tree ensembles (`RandomForest`, `XGBoost` tuned via `RandomizedSearchCV`) and two normal-only unsupervised detectors (`IsolationForest`, PyTorch `WirelessAutoencoder`).
- **Phase 5 (Adversarial Threat Model)**: Evaluates white-box PGD (Autoencoder), MLP surrogate FGSM transfer, black-box coordinate query evasion, physically-framed telemetry spoofing, targeted label-flipping (`5%–30%`), and backdoor trigger poisoning (`5%–30%`).
- **Phase 6 (Multi-Layered Defense)**: Integrates adversarial training augmentation, RF physics invariant checks (`validate_physical_inputs`), log-compressed/invariant feature engineering, k-NN/outlier training sanitization, OOD centroid gating, confidence abstention, and PSI/KS drift monitoring.

---

## 3. Experimental Results

### 3.1 Phase 1 Validation Against Theory

| Modulation | Demapper | $E_b/N_0$ (dB) | Simulated BER | Theoretical AWGN BER |
| :--- | :--- | :---: | :---: | :---: |
| QPSK | APP | 0.0 | 0.08124 | 0.07865 |
| QPSK | APP | 4.0 | 0.01190 | 0.01250 |
| QPSK | APP | 8.0 | 0.00015 | 0.00019 |
| 16-QAM | APP | 4.0 | 0.05800 | 0.05862 |
| 16-QAM | APP | 8.0 | 0.00935 | 0.00925 |
| 64-QAM | APP | 8.0 | 0.05232 | 0.05232 |
| 64-QAM | Max-Log | 0.0 | 0.20034 | 0.17295 |

### 3.2 Phase 4 Clean Test Performance (n = 300: 225 Normal, 75 Abnormal)

| Model | Supervision | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | FP / FN |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | Supervised | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | 0 / 0 |
| **XGBoost** | Supervised | 0.9933 | 0.9740 | 1.0000 | 0.9868 | 1.0000 | 1.0000 | 2 / 0 |
| **Isolation Forest** | Unsupervised | 0.9267 | 0.8955 | 0.8000 | 0.8451 | 0.9784 | 0.9207 | 7 / 15 |
| **Autoencoder (PyTorch)** | Unsupervised | 0.9100 | 0.7609 | 0.9333 | 0.8383 | 0.9767 | 0.9456 | 22 / 5 |

**Error Analysis**: Unsupervised models struggled mainly on mild/intermittent interference (`pulsed_jamming`: 6 FN in Isolation Forest, `barrage_jamming`: 5 FN) and high-order 64-QAM boundary normal links (22 FP in Autoencoder). Supervised Random Forest and XGBoost achieved near-perfect separation on clean test data using top MI features (`snr_minus_sinr_db`, `llr_mean_abs`, `rx_power_norm`, `sinr_db`, `rssi_minus_rx_power_db`).

### 3.3 Phase 5 & Phase 6 Security Evaluation (Before vs After Defense)

| Scenario | Undefended Model | Undefended F1 | Undefended Evasion | **Defended F1** | **Defended Evasion** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Clean Test | XGBoost | 0.987 | 0.0% | **0.987** | **0.0%** |
| Surrogate FGSM ($\epsilon=1.0$) | XGBoost | 0.026 | 98.7% | **0.987** | **0.0%** |
| Black-Box Query ($\epsilon=1.0$) | XGBoost | 0.973 | 2.7% | **0.987** | **0.0%** |
| Telemetry Spoofing (`0.75`) | XGBoost | 0.000 | 100.0% | **0.966** | **4.0%** |
| AE PGD White-Box ($\epsilon=1.0$) | Autoencoder | 0.732 | 20.0% | **0.987** | **0.0%** |

**Poisoning Findings**:
- **Targeted Label-Flipping (30%)**: Undefended XGBoost F1 dropped to `0.9078`; k-NN + outlier training sanitization removed 541 suspect samples and restored F1 to **`0.9801`** (`+0.0723` recovery).
- **Backdoor Trigger Poisoning (15%)**: A coordinated 3.5-sigma trigger cluster injected into 15% of abnormal training rows preserved clean F1 (`0.987`) while causing `100%` bypass on triggered test samples—demonstrating that local k-NN neighborhood consensus alone is insufficient when backdoor poison forms its own dense cluster.
- **Drift Monitoring**: On the `Telemetry_Spoof_0.75` batch, PSI drift monitoring triggered `drift_alert = True` (`max_feature_psi = 1.6217` on `snr_sinr_ratio_proxy`, `1.5944` on `snr_minus_sinr_db`, and `0.8129` on `llr_mean_abs`).

---

## 4. Limitations & Future Work

1. **Channel & Mobility Scope**: Current Phase 2 simulation uses flat-fading AWGN + baseband interference rather than frequency-selective 3GPP TR 38.901 MIMO/OFDM channels or Doppler mobility (`sionna.phy.channel.tr38901`), which is a natural next extension.
2. **Coordinated Backdoor Clustering**: Future work should add spectral-signature or clustering-based backdoor scrubbing (e.g., DBSCAN/HDBSCAN activation clustering) to neutralize dense backdoor trigger cohorts in training data.
3. **Hardware-in-the-Loop Validation**: Validating the trained detector on real USRP/SDR I/Q captures (e.g. POWDER or local SDR recordings) would bridge the sim-to-real gap.
