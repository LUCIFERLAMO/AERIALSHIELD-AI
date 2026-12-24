# AerialShield AI: Research Methodology, Results & Security Findings

## 1. Research Questions & Scope

1. Can machine-learning models detect physical-layer wireless anomalies (jamming, co-channel interference, severe blockage) from simulated link telemetry?
2. How vulnerable are those detectors to evasion, telemetry spoofing, replay and training-data poisoning, and how much does a layered defense help?

> **Simulation only.** Every measurement comes from NVIDIA Sionna 2.2.1 and analytical RF propagation models. Nothing here was measured on radio hardware.

**Short answers**

- On simulated links the best detector separates the test set completely (F1 1.000, 95% interval 0.976 to 1.000, n = 300). Much of that depends on exact simulator values. With receiver-only measurements, F1 is **0.826**.
- The defense stops small-perturbation evasion and spoofing up to strength 0.75. It **fails against strong spoofing and against replay of real normal telemetry**, where 88% to 100% of attacks get through.

---

## 2. Methodology

- **Phase 1, baseband link**: Sionna `BinarySource` → `Mapper` → `AWGN` → `Demapper` (`app` or `maxlog`) → BER, for QPSK, 16-QAM and 64-QAM.
- **Phase 2, RF environment**: free-space and log-distance path loss, material-dependent obstacles, LoS/NLoS loss, and four interferer waveforms (`awgn_barrage`, `cochannel_qam`, `pulsed_jammer`, `tone_jammer`) added at baseband.
- **Phase 3, dataset**: 2,000 links (1,500 normal, 500 abnormal in 5 classes), split 1,400 / 300 / 300 with stratification. Normal and abnormal links draw their settings from the **same** distribution (Tx power 10 to 40 dBm, gains 0 to 20 dBi, distance 5 to 1000 m), so the settings alone do not reveal the label.
- **Phase 4, detection**: Random Forest and XGBoost trained with labels; Isolation Forest and a PyTorch autoencoder trained on normal links only.
  - The minority class is oversampled **inside each cross-validation training fold**, never before a split.
  - The reported model is chosen on the **validation** split (F1, then PR-AUC, then ROC-AUC). The test split is used only for the final numbers.
- **Phase 5, attacks**: surrogate FGSM transfer, black-box query search, white-box PGD on the autoencoder, telemetry spoofing, replay, label flipping and backdoor poisoning.
- **Phase 6, defense**: adversarial training, RF physics checks, robust features, a hardened ensemble with an out-of-distribution score, training-data sanitizing, and PSI/KS drift monitoring.

### 2.1 Threat model for spoofing and replay

The attacker controls the 16 *measured* values a node reports. The 9 link settings (frequency, power, distance and so on) are known to the operator and stay true, except in the whole-record replay.

- **Spoofing, strength *s***: each measured value moves a fraction *s* of the way to the normal median. At 1.0 every spoofed row carries the same median values.
- **Replay, random**: measured values are copied from a random real normal link.
- **Replay, most similar**: measured values are copied from the normal link whose settings are closest to the victim's.
- **Replay, whole record**: the settings are copied too, so the row *is* a normal sample. No per-sample detector can catch it more often than its own false-positive rate.

Replayed rows come from the validation split's normal links. Those rows were used to pick the model and set thresholds, but not to train it. The shield is trained on spoofing at strength 0.65 only, so every strength tested here is unseen.

### 2.2 Where the features come from

An earlier version of this report claimed "zero oracle leakage". That was wrong. Scenario tags were never given to the models, but **11 of the 25 features are exact simulator values** that a real receiver could only estimate:

| Source | Count | Features |
| :--- | :---: | :--- |
| Simulator ground truth | 11 | `rx_power_dbm`, `snr_db`, `sinr_db`, `rx_power_norm`, `rx_amp_std`, `llr_mean_abs`, `llr_std_abs`, `llr_min_abs`, `llr_low_conf_ratio`, `rssi_minus_rx_power_db`, `snr_minus_sinr_db` |
| Needs known transmitted bits (pilots) | 3 | `ber`, `ser`, `evm_pct` |
| Receiver alone | 2 | `rssi_dbm`, `rx_iq_kurtosis` |
| Link settings | 9 | `carrier_freq_ghz`, `bandwidth_mhz`, `tx_power_dbm`, `tx_gain_dbi`, `rx_gain_dbi`, `distance_m`, `num_bits_per_symbol`, `fspl_db`, `thermal_noise_dbm` |

`snr_minus_sinr_db` is the clearest case: it is exactly 0 dB if and only if there is no interferer. The LLR features count as ground truth because the demapper is given the exact SINR. Section 3.3 measures detection without these features.

---

## 3. Results

All numbers come from `python main.py --mode pipeline --n-normal 1500 --n-abnormal 500 --seed 42` and are stored in `results/`.

### 3.1 The simulated link matches theory

| Modulation | Demapper | $E_b/N_0$ (dB) | Simulated BER | Theoretical AWGN BER |
| :--- | :--- | :---: | :---: | :---: |
| QPSK | APP | 0.0 | 0.08124 | 0.07865 |
| QPSK | APP | 4.0 | 0.01260 | 0.01250 |
| QPSK | APP | 8.0 | 0.00037 | 0.00019 |
| 16-QAM | APP | 4.0 | 0.05826 | 0.05862 |
| 16-QAM | APP | 8.0 | 0.00966 | 0.00925 |
| 64-QAM | APP | 8.0 | 0.05272 | 0.05232 |
| 64-QAM | Max-Log | 0.0 | 0.20034 | 0.17295 |

Max-Log is an approximation, so its BER sits above the theoretical optimum at low $E_b/N_0$.

### 3.2 Clean detection (test n = 300: 225 normal, 75 abnormal)

| Model | Trained on | Val F1 | Accuracy | Precision | Recall | F1 | F1 95% interval | ROC-AUC | PR-AUC | FP / FN |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Forest (selected) | labels | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.976 to 1.000 | 1.000 | 1.000 | 0 / 0 |
| XGBoost | labels | 1.000 | 0.997 | 0.987 | 1.000 | 0.993 | 0.963 to 0.998 | 1.000 | 1.000 | 1 / 0 |
| Isolation Forest | normal only | 0.987 | 0.980 | 0.973 | 0.947 | 0.959 | 0.912 to 0.981 | 0.997 | 0.990 | 2 / 4 |
| Autoencoder (PyTorch) | normal only | 0.895 | 0.927 | 0.835 | 0.880 | 0.857 | 0.786 to 0.906 | 0.980 | 0.947 | 13 / 9 |

- Random Forest and XGBoost tie on validation F1, and Random Forest wins on the tie-break. Cross-validated F1 on the training split is 0.979 ± 0.009 (Random Forest) and 0.977 ± 0.002 (XGBoost), which is a more cautious estimate than the perfect test score.
- With 75 abnormal test rows, a perfect score still allows a true F1 as low as about 0.976.

### 3.3 Detection without simulator ground truth

For each feature set, the model is again chosen on validation and scored once on test.

| Feature set | Features | Best model | Precision | Recall | F1 | F1 95% interval | ROC-AUC | FP / FN |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| All 25 features | 25 | Random Forest | 1.000 | 1.000 | **1.000** | 0.976 to 1.000 | 1.000 | 0 / 0 |
| Without simulator ground truth | 15 | Random Forest | 0.974 | 0.987 | **0.980** | 0.942 to 0.993 | 1.000 | 2 / 1 |
| Receiver only (no pilots) | 12 | XGBoost | 0.800 | 0.853 | **0.826** | 0.750 to 0.881 | 0.963 | 16 / 11 |
| Link settings only (control) | 9 | Autoencoder (PyTorch) | 0.223 | 0.360 | **0.276** | 0.198 to 0.360 | 0.474 | 94 / 48 |

- Dropping the ground-truth features costs little (F1 0.980), as long as the receiver has pilots to measure BER, SER and EVM.
- With receiver-only measurements, F1 falls to **0.826**, with 16 false alarms and 11 misses. This is the most realistic estimate for a passive monitor.
- Link settings alone score at chance (ROC-AUC 0.474), which confirms that the settings do not leak the label.

![Feature ablation](../results/figures/feature_ablation.png)

### 3.4 False positives on clean links

Each row is 60 interference-free links, 20 per modulation, with seeds not used in training.

| Clean link | Mean SNR (dB) | RF | XGBoost | Isolation Forest | Autoencoder | Shield | Range warning |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Dashboard default (23 dBm, 120 m, 2 dBi) | 36.1 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| 40 dBm | 53.1 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| 10 m | 57.7 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| 20 dBi gains | 72.1 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| 40 dBm + 10 m + 20 dBi gains | 110.7 | 0.0% | 0.0% | 33.3% | 0.0% | 0.0% | 100.0% |
| 28 GHz (never trained) | 18.1 | 55.0% | 43.3% | 78.3% | 100.0% | 48.3% | 100.0% |

- Before the training ranges were widened, clean links at high power, short range or high gain were often flagged. At 40 dBm, 10 m and 20 dBi together, the autoencoder flagged 100% and Isolation Forest 67% (n = 24), because the SNR was 111 dB and no normal training link was above 56.5 dB.
- The three settings are now covered one at a time. The combined corner still lies outside the trained SNR range, and Isolation Forest still flags a third of those links.
- 28 GHz was never trained, and every detector is unreliable there. In both cases the dashboard shows an "out of training range" warning, and it did so for 100% of these links.

### 3.5 Attacks before and after the defense

*Evasion* is the share of anomalies the system caught without the attack and misses with it. The undefended model is XGBoost, except for the PGD row, which uses the autoencoder.

| Attack | Undefended F1 | Undefended evasion | Shield F1 | Shield evasion | Caught by physics checks |
| :--- | :---: | :---: | :---: | :---: | :---: |
| No attack | 0.993 | 0.0% | 1.000 | 0.0% | n/a |
| Surrogate FGSM (ε = 1.0) | 0.937 | 10.7% | 1.000 | 0.0% | 100.0% |
| Black-box query (ε = 1.0) | 0.993 | 0.0% | 1.000 | 0.0% | 62.7% |
| White-box PGD on the autoencoder (ε = 1.0) | 0.743 | 21.2% | 1.000 | 0.0% | 100.0% |
| Telemetry spoofing, strength 0.75 | 0.803 | 32.0% | 1.000 | 0.0% | 0.0% |
| Telemetry spoofing, strength 0.85 | 0.794 | 33.3% | 0.913 | 16.0% | 0.0% |
| Telemetry spoofing, strength 0.95 **(fails)** | 0.774 | 36.0% | 0.864 | 24.0% | 0.0% |
| Telemetry spoofing, strength 1.00 **(fails)** | 0.000 | 100.0% | 0.193 | 89.3% | 0.0% |
| Replay, random normal link **(fails)** | 0.000 | 100.0% | 0.214 | 88.0% | 0.0% |
| Replay, most similar normal link **(fails)** | 0.000 | 100.0% | 0.026 | 98.7% | 0.0% |
| Replay, whole record **(fails)** | 0.000 | 100.0% | 0.000 | 100.0% | 0.0% |
| Adaptive query on the shield (ε = 1.0) | 0.993 | 0.0% | 1.000 | 0.0% | 22.7% |

![Undefended model and shield under each attack](../results/figures/phase6_defense_comparison.png)

### 3.6 Where the shield fails

A scenario counts as a failure when at least 20% of caught anomalies slip past the shield. Five do:

1. **Spoofing at strength 0.95 and 1.00** (24.0% and 89.3% evasion). The defense degrades from 0.85 upward and collapses once the measurements equal the normal median.
2. **Replay, random link** (88.0%). The rows it still catches are probably those whose replayed measurements do not fit the link's known settings.
3. **Replay, most similar link** (98.7%). Matching the settings removes almost all of that protection.
4. **Replay, whole record** (100%). This cannot be solved by looking at one sample at a time.

**The physics checks caught 0% of spoofed and replayed rows.** An earlier version credited them with stopping spoofing. Blending toward normal values, or copying real ones, keeps the telemetry physically consistent. What stops moderate spoofing is adversarial training. The physics checks do flag every FGSM and PGD row, mostly because those attacks push BER or SER outside their possible range. That also means these two attacks are easier to spot than a real one would be. The hardened models catch all of those rows even with the physics checks switched off.

Fixing replay needs information beyond the telemetry values: signed and time-stamped reports, a challenge-response exchange, or checks across time and across nodes.

The adaptive query attack found no evasion, but it is a weak attack: a 35-query random search. It is not evidence that the shield resists a determined adaptive attacker.

### 3.7 Poisoning (XGBoost)

| Attack on the training data | Without sanitizing | With sanitizing | Rows removed |
| :--- | :---: | :---: | :---: |
| None (clean data) | F1 0.993 | F1 0.955 | 77 |
| 30% of abnormal labels flipped | F1 0.944 | F1 0.993 | 178 |
| 15% backdoor trigger | 100% bypass | 22.7% bypass | 75 |

Sanitizing has a cost: on clean data it removes useful rows and lowers F1. Use it when poisoning is suspected, not by default. About one in five triggered anomalies still gets through after sanitizing.

### 3.8 Drift monitoring

The PSI/KS monitor raised an alert for all ten fixed attacks and stayed quiet on the clean batch. The adaptive query attack was not checked for drift. This works on whole batches in which every anomaly is attacked. It does not say which sample was falsified, and a small number of replayed rows in a large batch was not tested.

---

## 4. What Changed From the First Version

| Issue in the first version | Fix | Effect on the numbers |
| :--- | :--- | :--- |
| Best model chosen by test score | Chosen on validation | Same model (Random Forest) |
| Oversampling before cross-validation | Oversampling inside each training fold | On the first dataset, cross-validated F1 fell from 0.9995 to 0.9943 (Random Forest) and from 0.9990 to 0.9943 (XGBoost) |
| Attack scaler fitted on oversampled data | Fitted on the raw training split | FGSM evasion on the first dataset fell from 98.7% to 1.3%. The earlier headline came from stretched perturbation budgets, not from a weak model |
| Spoofing tested up to strength 0.75 only | Added 0.85, 0.95, 1.00 and three replay attacks | Exposed the failures in Section 3.6 |
| "Zero oracle leakage" claim | Feature sources listed, ablation added | Receiver-only F1 is 0.826 |
| Normal and abnormal links had different ranges | Both classes share one sampling distribution | On the first dataset, link settings alone reached ROC-AUC 0.75. They are now at chance |
| Narrow normal ranges | Wider ranges plus a dashboard warning | See Section 3.4 |

"First dataset" figures were measured while making the fixes. That dataset is in the git history at commit `9d5dc80`. It differs from the current one, so its scores should not be compared directly with Section 3.

---

## 5. Limitations & Future Work

1. **One simulated dataset, one seed.** The intervals cover test-set sampling only, not a new dataset or a new training run.
2. **Ideal measurements.** Estimated SNR and LLR values from a real receiver would be noisier than the simulator's. The receiver-only result shows how much this can matter.
3. **Channel model.** Flat-fading AWGN with baseband interference. 3GPP TR 38.901 MIMO/OFDM channels and mobility are natural next steps.
4. **Replay is unsolved.** Authenticated, time-stamped telemetry or sequence-level detection is needed.
5. **Backdoors are only partly removed.** Spectral-signature or activation-clustering methods may do better.
6. **No hardware validation.** Testing on real SDR captures would show how large the gap between simulation and reality is.
