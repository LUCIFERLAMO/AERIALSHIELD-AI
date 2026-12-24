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
  - `train` (raw imbalanced): 1,400 samples (70%)
  - `train_balanced` (minority-oversampled with 1% std continuous jitter): 2,100 samples (1,050 Normal / 1,050 Abnormal)
  - `val`: 300 samples (15%)
  - `test`: 300 samples (15%)

## Observable Features (23 Base Features)

| Feature | Units / Range | Description |
| :--- | :--- | :--- |
| `carrier_freq_ghz` | GHz | RF carrier frequency (2.4, 3.5, 5.8 GHz) |
| `bandwidth_mhz` | MHz | Channel bandwidth (10, 20, 40 MHz) |
| `tx_power_dbm` | dBm | Configured transmitter output power |
| `distance_m` | m | Tx–Rx separation distance |
| `num_bits_per_symbol` | {2, 4, 6} | Modulation order (QPSK=2, 16QAM=4, 64QAM=6) |
| `fspl_db` | dB | Free-Space Path Loss |
| `rx_power_dbm` | dBm | Desired signal received power (pilot-estimated) |
| `thermal_noise_dbm` | dBm | Receiver thermal noise floor |
| `rssi_dbm` | dBm | Wideband RSSI (desired + interference + noise) |
| `snr_db` | dB | Thermal Signal-to-Noise Ratio |
| `sinr_db` | dB | Signal-to-Interference-plus-Noise Ratio |
| `ber` | [0, 0.5] | Measured Sionna Bit Error Rate |
| `ser` | [0, 1] | Measured Sionna Symbol Error Rate |
| `evm_pct` | % | Error Vector Magnitude (% RMS) |
| `rx_power_norm` | linear | Normalized baseband received energy $E[|y|^2]$ |
| `rx_amp_std` | linear | Std. deviation of received symbol amplitudes |
| `rx_iq_kurtosis` | linear | Excess kurtosis of I/Q baseband samples |
| `llr_mean_abs` | linear | Mean $|LLR|$ from Sionna Demapper |
| `llr_std_abs` | linear | Standard deviation of $|LLR|$ |
| `llr_min_abs` | linear | Minimum $|LLR|$ across frame |
| `llr_low_conf_ratio` | [0, 1] | Fraction of bits with $|LLR| < 2.0$ |
| `rssi_minus_rx_power_db` | dB | Excess wideband power above desired signal |
| `snr_minus_sinr_db` | dB | Interference-induced SNR degradation |

## Phase 6 Robust Engineered Features (5 Additional Features)

- `excess_path_loss_db`: Gap between free-space ceiling and observed `rx_power_dbm`.
- `ber_sinr_mismatch`: $|\text{BER}_{\text{observed}} - \text{BER}_{\text{AWGN}}(\text{SINR}, k)|$.
- `log1p_evm`: $\log(1 + \text{EVM}_{\%})$ to bound gradient/outlier sensitivity.
- `log1p_llr_mean`: $\log(1 + |\text{LLR}|_{\text{mean}})$.
- `snr_sinr_ratio_proxy`: Bounded difference $\text{SNR}_{\text{dB}} - \text{SINR}_{\text{dB}}$.
