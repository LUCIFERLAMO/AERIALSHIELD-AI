"""Leakage-safe minority oversampling.

Oversampling creates near-duplicates. If it runs before a cross-validation split,
copies of one sample land in both the training and the validation fold and the CV
score is inflated. Use `make_oversampler` inside an imblearn Pipeline so that only
the training part of each fold is oversampled; validation rows are never touched.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
from imblearn import FunctionSampler

DISCRETE_FEATURES = frozenset({"carrier_freq_ghz", "bandwidth_mhz", "num_bits_per_symbol"})
_UPPER_BOUNDS = {"ber": 0.5, "ser": 1.0, "llr_low_conf_ratio": 1.0}


def synthesize_minority(
    x: np.ndarray,
    y: np.ndarray,
    feature_names: Sequence[str],
    seed: int = 42,
    jitter: float = 0.01,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Return (synthetic rows, source row indices, minority label) needed to balance x/y.

    Continuous features get Gaussian jitter of `jitter` x their standard deviation in x.
    """
    y = np.asarray(y, dtype=int)
    n1 = int(np.sum(y == 1))
    n0 = len(y) - n1
    minority = 1 if n1 < n0 else 0
    if min(n0, n1) == 0 or n0 == n1:
        return np.empty((0, x.shape[1])), np.empty(0, dtype=int), minority

    rng = np.random.default_rng(seed)
    source = rng.choice(np.where(y == minority)[0], size=abs(n0 - n1), replace=True)
    synth = np.array(x[source], dtype=np.float64)
    stds = np.std(x, axis=0)
    for j, name in enumerate(feature_names):
        if name in DISCRETE_FEATURES:
            continue
        synth[:, j] += rng.normal(0.0, jitter * max(float(stds[j]), 1e-6), size=len(synth))
        if name in _UPPER_BOUNDS:
            synth[:, j] = np.clip(synth[:, j], 0.0, _UPPER_BOUNDS[name])
    return synth, source, minority


def oversample_minority(
    x: np.ndarray, y: np.ndarray, feature_names: Sequence[str], seed: int = 42
) -> Tuple[np.ndarray, np.ndarray]:
    """Return x/y with jittered minority copies appended until both classes are equal."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    synth, _, minority = synthesize_minority(x, y, feature_names, seed)
    return np.vstack([x, synth]), np.concatenate([y, np.full(len(synth), minority, dtype=int)])


def make_oversampler(feature_names: Sequence[str], seed: int = 42) -> FunctionSampler:
    """Build a sampler step for imblearn Pipelines (active in fit, skipped in predict)."""
    return FunctionSampler(
        func=oversample_minority,
        kw_args={"feature_names": tuple(feature_names), "seed": seed},
        validate=False,
    )
