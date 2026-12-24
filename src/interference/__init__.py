"""Phase 2: Multi-transmitter interference and jamming waveform models."""

from .interference_model import (
    InterferenceResult,
    compute_interference_budget,
    generate_baseband_interference,
)

__all__ = [
    "InterferenceResult",
    "compute_interference_budget",
    "generate_baseband_interference",
]
