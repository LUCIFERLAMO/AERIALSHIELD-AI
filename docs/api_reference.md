# AerialShield AI — API Reference

## Phase 1: `src.communication`
- `SionnaPhySimulator(modulation="QPSK", demapping_method="app", seed=42)`
  - `.run(ebno_db, batch_size, num_symbols_per_batch, coderate=1.0, seed=None, return_arrays=False) -> PhySimulationResult`
  - `.demap_and_evaluate(bits, tx_symbols, rx_symbols, noise_var, ebno_db, snr_db, return_arrays=False) -> PhySimulationResult`
  - `.run_ebno_sweep(ebno_db_values, modulations, demapping_methods, ...) -> List[Dict]`
- `theoretical_awgn_ber(ebno_db, modulation="QPSK") -> float`

## Phase 2: `src.propagation`, `src.interference`, `src.environment`
- `compute_fspl_db(distance_m, carrier_freq_ghz) -> float`
- `compute_obstacle_loss_db(obstacles, carrier_freq_ghz) -> float`
- `compute_propagation_loss(...) -> PropagationResult`
- `compute_interference_budget(...) -> InterferenceResult`
- `WirelessEnvironmentSimulator().simulate(config: EnvironmentConfig, return_arrays=False) -> EnvironmentSimulationResult`
- `WirelessEnvironmentSimulator().run_distance_sweep(distances_m, base_config) -> List[Dict]`

## Phase 3: `src.datasets`
- `WirelessDatasetGenerator(seed=42)`
  - `.generate_raw_dataframe(n_normal=1200, n_abnormal=400) -> pd.DataFrame`
  - `.preprocess_dataframe(df) -> pd.DataFrame`
  - `.balance_training_split(train_df, seed=42) -> pd.DataFrame` (final model fitting only, never before a CV split)
  - `.build_and_save(n_normal=1200, n_abnormal=400) -> DatasetArtifacts`
- `TELEMETRY_FEATURES`, `FEATURE_PROVENANCE`, `features_from(*sources) -> List[str]`
- `balancing.make_oversampler(feature_names, seed=42)`: sampler step for an imblearn `Pipeline`
- `coverage.TrainingCoverage(train_df).check(df) -> List[List[str]]`: out-of-training-range messages per row

## Phase 4: `src.anomaly_detection`
- `AnomalyDetectionSuite(feature_columns=None, seed=42)`
  - `.fit_and_evaluate(train_df, val_df, test_df, tune_hyperparams=True, save_artifacts=True) -> Dict[str, ModelEvaluation]`
  - `.validation_evaluations`, `.best_model_name` (selected on validation), `.evaluations` (test), `.coverage`
  - `.predict_with_model(model_name, df_or_x) -> Tuple[np.ndarray, np.ndarray]`
  - `.save()` / `.load()`

## Phase 5: `src.adversarial_security`
- `AdversarialSecurityEvaluator(suite, seed=42)`
  - `.run_evasion_suite(train_df, test_df, epsilons=(0.25, 0.5, 1.0), spoof_strengths=(0.25, ..., 1.0), replay_pool=None) -> List[AttackResult]`
  - `.run_poisoning_suite(train_df, test_df, poison_rates=(0.05, 0.15, 0.30)) -> List[PoisoningResult]`
  - `.run_all_and_save(train_df, test_df, replay_pool=None) -> Dict`
- `spoof_telemetry(df, normal_df, strength) -> pd.DataFrame`
- `replay_telemetry(df, normal_pool, attack, seed=42) -> pd.DataFrame` with `attack` in `REPLAY_ATTACKS`

## Phase 6: `src.defenses`
- `validate_physical_inputs(df) -> Tuple[np.ndarray, List[List[str]]]`
- `engineer_robust_features(df) -> pd.DataFrame`
- `sanitize_poisoned_training_data(x_train, y_train, k_neighbors=9, min_agree_ratio=0.65) -> Tuple[np.ndarray, np.ndarray, int]`
- `DefensiveShield(seed=42)`
  - `.fit(baseline_suite, train_df, val_df) -> DefensiveShield`
  - `.predict_with_safeguards(df, confidence_margin=0.15) -> Tuple[preds, probs, phys_flags, uncertain_flags]`
  - `.craft_adaptive_query_attack(df, normal_df, epsilon=1.0) -> pd.DataFrame`
  - `.evaluate_against_attacks(baseline_suite, train_df, val_df, test_df) -> Dict`
- `ModelDriftMonitor(x_reference, baseline_scores, feature_names).check_drift(x_incoming, incoming_scores) -> Dict`

## Evaluation: `src.evaluation`
- `experiments.run_full_pipeline(n_normal=1500, n_abnormal=500, seed=42, regenerate_dataset=True) -> Dict`
- `experiments.retrain_security_stack(seed=42) -> Dict`: retrains on the saved dataset and rewrites the Phase 4, 5 and 6 reports; used by the pipeline and the dashboard
- `ablation.run_feature_ablation(train_df, val_df, test_df) -> Dict`
- `clean_links.run_clean_link_check(suite, shield) -> Dict`
