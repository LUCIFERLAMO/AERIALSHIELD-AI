"""Oversampling must happen inside each CV training fold and never touch validation rows."""

import numpy as np
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold, cross_val_score

from src.datasets.balancing import make_oversampler, oversample_minority

NAMES = ["carrier_freq_ghz", "ber", "sinr_db"]


def _toy(n0: int = 60, n1: int = 21) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    x = np.column_stack([rng.choice([2.4, 3.5], n0 + n1), rng.uniform(0, 0.5, n0 + n1), rng.normal(size=n0 + n1)])
    return x, np.r_[np.zeros(n0, dtype=int), np.ones(n1, dtype=int)]


def test_oversampler_balances_and_keeps_originals_and_bounds() -> None:
    x, y = _toy()
    xb, yb = oversample_minority(x, y, NAMES, seed=1)
    assert (yb == 0).sum() == (yb == 1).sum() == 60
    assert np.array_equal(xb[: len(x)], x)
    assert set(np.unique(xb[:, 0])) <= {2.4, 3.5}  # discrete features are not jittered
    assert xb[:, 1].min() >= 0.0 and xb[:, 1].max() <= 0.5


class _Recorder(ClassifierMixin, BaseEstimator):
    """Records what the pipeline hands to the classifier in fit and predict."""

    log: list = []

    def fit(self, x, y):
        self.classes_ = np.unique(y)
        _Recorder.log.append(("fit", np.array(x), np.array(y)))
        return self

    def predict(self, x):
        _Recorder.log.append(("predict", np.array(x), None))
        return np.zeros(len(x), dtype=int)


def test_cv_oversamples_training_fold_only() -> None:
    x, y = _toy()
    _Recorder.log = []
    pipe = Pipeline([("oversample", make_oversampler(NAMES)), ("clf", _Recorder())])
    cross_val_score(pipe, x, y, cv=StratifiedKFold(3, shuffle=True, random_state=0), n_jobs=1)

    fits = [e for e in _Recorder.log if e[0] == "fit"]
    preds = [e for e in _Recorder.log if e[0] == "predict"]
    assert len(fits) == len(preds) == 3
    originals = {tuple(r) for r in x}
    for (_, x_fit, y_fit), (_, x_val, _) in zip(fits, preds):
        assert (y_fit == 0).sum() == (y_fit == 1).sum()
        assert len(x_val) == len(x) // 3
        assert all(tuple(r) in originals for r in x_val)
        # Each synthetic row's nearest original must be a training row, never a validation row
        val_rows = {tuple(r) for r in x_val}
        synthetic = np.array([r for r in x_fit if tuple(r) not in originals])
        assert len(synthetic) > 0
        nearest = np.abs((synthetic[:, None, :] - x[None, :, :]) / x.std(axis=0)).sum(axis=2).argmin(axis=1)
        assert not {tuple(x[i]) for i in nearest} & val_rows
