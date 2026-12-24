"""Phase 6: Defensive mechanisms for robust wireless AI anomaly detection."""

from .defensive_suite import (
    DefensiveEvaluationResult,
    DefensiveShield,
    ModelDriftMonitor,
    engineer_robust_features,
    sanitize_poisoned_training_data,
    validate_physical_inputs,
)

__all__ = [
    "DefensiveEvaluationResult",
    "DefensiveShield",
    "ModelDriftMonitor",
    "engineer_robust_features",
    "sanitize_poisoned_training_data",
    "validate_physical_inputs",
]
