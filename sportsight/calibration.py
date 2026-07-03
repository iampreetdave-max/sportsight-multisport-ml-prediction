"""
sportsight.calibration
========================
Two different, deliberately-separate ways of turning a raw model output
into a "confidence" number: a statistically genuine one (Platt scaling) and
a fast, explainable heuristic meant for user-facing display.

They are kept apart on purpose. `PlattScaler` answers "if the model says
70%, does it actually happen about 70% of the time?" -- the question any
genuine probability estimate has to answer. `heuristic_confidence` answers
a different, more product-shaped question -- "how should this look to a
user on a 0-100 scale?" -- and makes no claim to being statistically
calibrated.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


class PlattScaler:
    """
    Platt scaling: fits a 1-D logistic regression of true binary outcomes on
    a raw model score, producing a genuinely calibrated probability. This is
    the classic fix for models (e.g. margin-based or tree-ensemble outputs)
    whose raw scores are informative and monotonic but not well-calibrated
    probabilities on their own.

    `raw_score` is deliberately generic: it can be a predicted margin, a
    log-odds-like ensemble blend, or any other real-valued model output --
    it does not need to already look like a probability.
    """

    def __init__(self, **logistic_regression_kwargs):
        self._lr = LogisticRegression(**logistic_regression_kwargs)
        self.is_fitted = False

    def fit(self, raw_scores, y_true) -> "PlattScaler":
        X = np.asarray(raw_scores, dtype=float).reshape(-1, 1)
        y = np.asarray(y_true).astype(int)
        self._lr.fit(X, y)
        self.is_fitted = True
        return self

    def transform(self, raw_scores) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("PlattScaler must be fit() before transform().")
        X = np.asarray(raw_scores, dtype=float).reshape(-1, 1)
        return self._lr.predict_proba(X)[:, 1]

    def fit_transform(self, raw_scores, y_true) -> np.ndarray:
        return self.fit(raw_scores, y_true).transform(raw_scores)


def implied_margin_signal(home_pred, away_pred) -> np.ndarray:
    """
    Normalizes a predicted scoring margin into a small, roughly
    0-to-~0.3-range signal for use as the `margin` input to
    `heuristic_confidence`:

        margin = |home_pred - away_pred| / (home_pred + away_pred)

    i.e. the margin as a fraction of the total predicted scoring -- a
    blowout-type indicator that is naturally scaled similarly whether the
    total is a basketball-sized number (~200) or a soccer-sized number (~3).
    """
    home_pred = np.asarray(home_pred, dtype=float)
    away_pred = np.asarray(away_pred, dtype=float)
    total = np.maximum(home_pred + away_pred, 1e-6)
    return np.abs(home_pred - away_pred) / total


def heuristic_confidence(max_prob, margin) -> np.ndarray:
    """
    Bespoke, non-statistical "confidence" score in [0, 100], blending two
    signals:

      - up to 60 points from how far the model's win probability sits above
        a coin flip: `max_prob` = max(model_home_prob, 1 - model_home_prob),
        so 0.50 -> 0 pts, 1.00 -> 60 pts
      - up to 40 points from the normalized predicted margin (see
        `implied_margin_signal`), capped once the margin already looks like
        a comfortable/blowout-type edge

    confidence = min(max_prob * 60, 60) + min(margin * 200, 40)

    This is intentionally simple and explainable for an end-user-facing
    "confidence" label -- product ergonomics, not statistics. It is NOT a
    calibrated probability: reach for `PlattScaler` above when you actually
    need one of those (e.g. for the ROI/grading math in
    `sportsight.grading`).
    """
    max_prob = np.asarray(max_prob, dtype=float)
    margin = np.asarray(margin, dtype=float)
    return np.minimum(max_prob * 60, 60) + np.minimum(margin * 200, 40)
