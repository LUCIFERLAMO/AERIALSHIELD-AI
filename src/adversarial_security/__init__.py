"""Phase 5: Adversarial AI security attacks and robustness evaluation."""

from .attacks import (
    REPLAY_ATTACKS,
    SPOOF_STRENGTHS,
    AdversarialSecurityEvaluator,
    AttackResult,
    PoisoningResult,
    replay_telemetry,
    spoof_telemetry,
)

__all__ = [
    "AdversarialSecurityEvaluator",
    "AttackResult",
    "PoisoningResult",
    "REPLAY_ATTACKS",
    "SPOOF_STRENGTHS",
    "replay_telemetry",
    "spoof_telemetry",
]
