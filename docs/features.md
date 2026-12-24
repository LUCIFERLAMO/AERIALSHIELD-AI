# AerialShield AI — Dataset & Feature Documentation

## Dataset Splits (`data/processed/`)

- **Total samples**: 2,000 (`1,500` Normal `label=0`, `500` Abnormal `label=1`).
- **Abnormal subclasses** (100 samples each):
  - `barrage_jamming`
  - `pulsed_jamming`
  - `tone_jamming`
  - `cochannel_interference`
  - `severe_blockage`
- **Stratified Splits**:
  - `train` (imbalanced): 1,400 samples (70%). Oversampling (1% std jitter) happens in memory, inside each CV training fold.
  - `val`: 300 samples (15%)
  - `test`: 300 samples (15%)

## How Links Are Sampled

Both classes draw link settings from the **same** distribution, so settings alone do not reveal the label:

| Setting | Range |
| :--- | :--- |
| Tx power | 10 to 40 dBm |
| Tx and Rx antenna gain | 0 to 20 dBi each |
| Distance | 5 to 1000 m (log-uniform) |
| Carrier frequency | 2.4, 3.5, 5.8 GHz |
| Bandwidth | 10, 20, 40 MHz |
| Frame size | 8 x {128, 256, 512, 1024} symbols |

A link is kept only if its planned SINR meets the modulation's requirement (10 / 17 / 23 dB for QPSK / 16QAM / 64QAM) plus a 3 dB margin. An abnormal sample is such a healthy link plus one hostile condition.

## Telemetry Features (25 Base Features)

**Source** says where the value comes from in this simulation:

- **config**: a link setting the operator already knows
- **receiver**: computable from received samples alone
- **reference**: needs known transmitted bits or symbols (pilots or test frames)
- **ground truth**: an exact simulator value that a real receiver could only estimate

| Feature | Source | Units / Range | Description |
| :--- | :--- | :--- | :--- |
| `carrier_freq_ghz` | config | GHz | RF carrier frequency (2.4, 3.5, 5.8 GHz) |
| `bandwidth_mhz` | config | MHz | Channel bandwidth (10, 20, 40 MHz) |
| `tx_power_dbm` | config | dBm | Configured transmitter output power |
| `tx_gain_dbi` | config | dBi | Transmit antenna gain |
| `rx_gain_dbi` | config | dBi | Receive antenna gain |
| `distance_m` | config | m | Tx–Rx separation distance |
| `num_bits_per_symbol` | config | {2, 4, 6} | Modulation order (QPSK=2, 16QAM=4, 64QAM=6) |
| `fspl_db` | config | dB | Free-Space Path Loss |
| `rx_power_dbm` | ground truth | dBm | Exact desired-signal received power |
| `thermal_noise_dbm` | config | dBm | Receiver thermal noise floor |
| `rssi_dbm` | receiver | dBm | Wideband RSSI (desired + interference + noise) |
| `snr_db` | ground truth | dB | Thermal Signal-to-Noise Ratio |
| `sinr_db` | ground truth | dB | Signal-to-Interference-plus-Noise Ratio |
| `ber` | reference | [0, 0.5] | Measured Sionna Bit Error Rate |
| `ser` | reference | [0, 1] | Measured Sionna Symbol Error Rate |
| `evm_pct` | reference | % | Error Vector Magnitude (% RMS) |
| `rx_power_norm` | ground truth | linear | Normalized baseband received energy $E[|y|^2]$ |
| `rx_amp_std` | ground truth | linear | Std. deviation of received symbol amplitudes |
| `rx_iq_kurtosis` | receiver | linear | Excess kurtosis of I/Q baseband samples |
| `llr_mean_abs` | ground truth | linear | Mean $|LLR|$ from Sionna Demapper |
| `llr_std_abs` | ground truth | linear | Standard deviation of $|LLR|$ |
| `llr_min_abs` | ground truth | linear | Minimum $|LLR|$ across frame |
| `llr_low_conf_ratio` | ground truth | [0, 1] | Fraction of bits with $|LLR| < 2.0$ |
| `rssi_minus_rx_power_db` | ground truth | dB | Excess wideband power above desired signal |
| `snr_minus_sinr_db` | ground truth | dB | Interference-induced SNR degradation |

Five of the six features with the highest mutual information with the label are ground truth. `snr_minus_sinr_db`, for example, is exactly 0 dB if and only if there is no interferer. The LLR features count as ground truth because the demapper is given the exact SINR as its noise variance. The ablation also uses `rx_amp_cv` = `rx_amp_std / sqrt(rx_power_norm)`: the ground-truth scaling cancels, so a receiver can compute it.

## Phase 6 Robust Engineered Features (5 Additional Features)

- `excess_path_loss_db`: Gap between free-space ceiling and observed `rx_power_dbm`.
- `ber_sinr_mismatch`: $|\text{BER}_{\text{observed}} - \text{BER}_{\text{AWGN}}(\text{SINR}, k)|$.
- `log1p_evm`: $\log(1 + \text{EVM}_{\%})$ to bound gradient/outlier sensitivity.
- `log1p_llr_mean`: $\log(1 + |\text{LLR}|_{\text{mean}})$.
- `snr_sinr_ratio_proxy`: Bounded difference $\text{SNR}_{\text{dB}} - \text{SINR}_{\text{dB}}$.
