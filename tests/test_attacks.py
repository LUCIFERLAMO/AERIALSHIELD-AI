"""Spoofing and replay attacks must do exactly what their threat model says."""

import numpy as np
import pandas as pd
import pytest

from src.adversarial_security import replay_telemetry, spoof_telemetry
from src.adversarial_security.attacks import (
    LINK_CONFIG_FEATURES,
    SPOOFABLE_FEATURES,
    flip_abnormal_labels,
    query_evasion,
)
from src.datasets import TELEMETRY_FEATURES


@pytest.fixture()
def telemetry() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(3)
    df = pd.DataFrame(rng.normal(size=(40, len(TELEMETRY_FEATURES))), columns=TELEMETRY_FEATURES)
    df["label"] = np.r_[np.zeros(25, dtype=int), np.ones(15, dtype=int)]
    pool = pd.DataFrame(rng.normal(5.0, 1.0, size=(30, len(TELEMETRY_FEATURES))), columns=TELEMETRY_FEATURES)
    pool["label"] = 0
    return df, pool


def test_feature_groups_partition_the_observable_set() -> None:
    assert set(LINK_CONFIG_FEATURES) | set(SPOOFABLE_FEATURES) == set(TELEMETRY_FEATURES)
    assert not set(LINK_CONFIG_FEATURES) & set(SPOOFABLE_FEATURES)


@pytest.mark.parametrize("strength", [0.85, 0.95, 1.0])
def test_spoof_strength(telemetry, strength) -> None:
    df, pool = telemetry
    out = spoof_telemetry(df, pool, strength)
    cols, abn = list(SPOOFABLE_FEATURES), df["label"] == 1
    gap = (df.loc[abn, cols] - pool[cols].median()).abs()
    new_gap = (out.loc[abn, cols] - pool[cols].median()).abs()
    assert np.allclose(new_gap, (1 - strength) * gap)
    pd.testing.assert_frame_equal(out[~abn], df[~abn])
    pd.testing.assert_frame_equal(out[list(LINK_CONFIG_FEATURES)], df[list(LINK_CONFIG_FEATURES)])


def test_spoof_rejects_invalid_strength(telemetry) -> None:
    with pytest.raises(ValueError):
        spoof_telemetry(*telemetry, 1.2)


@pytest.mark.parametrize("attack", ["Replay_Random", "Replay_Matched", "Replay_Full"])
def test_replay_uses_real_normal_rows(telemetry, attack) -> None:
    df, pool = telemetry
    out = replay_telemetry(df, pool, attack)
    abn = df["label"] == 1
    cols = list(TELEMETRY_FEATURES if attack == "Replay_Full" else SPOOFABLE_FEATURES)
    recorded = {tuple(r) for r in pool[cols].to_numpy()}
    assert all(tuple(r) in recorded for r in out.loc[abn, cols].to_numpy())
    if attack != "Replay_Full":
        cfg = list(LINK_CONFIG_FEATURES)
        pd.testing.assert_frame_equal(out[cfg], df[cfg])
    pd.testing.assert_frame_equal(out[~abn], df[~abn])
    assert (out["label"] == df["label"]).all()


def test_query_evasion_respects_budget_and_never_raises_the_score() -> None:
    rng = np.random.default_rng(0)
    x, ref = rng.normal(4, 1, (20, 3)), rng.normal(0, 1, (50, 3))
    scales = np.array([1.0, 2.0, 0.5])
    adv = query_evasion(lambda a: np.abs(a).sum(axis=1), x, ref, scales, epsilon=0.5)
    assert np.all(np.abs(adv - x) <= 0.5 * scales + 1e-9)
    assert np.all(np.abs(adv).sum(axis=1) <= np.abs(x).sum(axis=1))


def test_label_flip_only_touches_abnormal_rows() -> None:
    y = np.r_[np.zeros(30, dtype=int), np.ones(20, dtype=int)]
    flipped = flip_abnormal_labels(y, 0.25, np.random.default_rng(0))
    assert (y - flipped).sum() == 5 and (flipped[:30] == 0).all()
