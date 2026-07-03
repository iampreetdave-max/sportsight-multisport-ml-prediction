"""
sportsight.models
===================
Training and inference for SportSight's core predictive models.

Two independent regression heads per sport predict the *raw scoreline*
(home points/goals and away points/goals) rather than a single win/lose
classifier. Moneyline, spread and total lines are then derived
arithmetically from those two numbers -- there is no separate "spread
model" or "total model"; if you can predict the final score, the market
lines fall out of it for free (see `derive_market_lines`).

Falls back gracefully: XGBoost is preferred for boosted-tree components,
then LightGBM, then plain scikit-learn GradientBoosting, so this whole
module (and `demo.py`) works even in an environment where neither optional
boosting library is installed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import (
    GradientBoostingRegressor,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import Ridge
from sklearn.preprocessing import RobustScaler, StandardScaler

try:
    from xgboost import XGBRegressor, XGBClassifier
    HAS_XGBOOST = True
except ImportError:  # pragma: no cover - exercised only when xgboost isn't installed
    HAS_XGBOOST = False

try:
    from lightgbm import LGBMRegressor, LGBMClassifier
    HAS_LIGHTGBM = True
except ImportError:  # pragma: no cover - exercised only when lightgbm isn't installed
    HAS_LIGHTGBM = False


RANDOM_STATE = 42

# Canonical feature order shared by the basketball & soccer scoreline models
# and the heterogeneous ensemble. Keeping this in one place means every
# consumer (training, inference, backtesting) agrees on what "the
# features" are. All of these come from `sportsight.features` +
# `sportsight.elo`.
FEATURE_COLUMNS: Tuple[str, ...] = (
    "ppg_diff",
    "papg_diff",
    "net_rating_diff",
    "win_pct_diff",
    "elo_diff",
    "home_implied_prob",
    "away_implied_prob",
)


def available_engines() -> dict:
    """Small introspection helper (surfaced in demo.py output / the README)."""
    return {"xgboost": HAS_XGBOOST, "lightgbm": HAS_LIGHTGBM}


# ---------------------------------------------------------------------------
# Shared boosted-tree factory: XGBoost -> LightGBM -> sklearn GradientBoosting
# ---------------------------------------------------------------------------

def _make_boosted_regressor(n_estimators: int, max_depth: int, learning_rate: float = 0.009,
                             subsample: float = 0.9, colsample_bytree: float = 0.9,
                             reg_alpha: float = 0.1, reg_lambda: float = 0.5):
    """
    Boosted-tree regressor factory. Prefers XGBoost (with the exact
    hyperparameters SportSight's basketball model is tuned around), falls
    back to LightGBM with the same values (its API accepts the same
    parameter names), and finally to scikit-learn's GradientBoostingRegressor
    using only the subset of hyperparameters it actually supports (it has no
    `colsample_bytree` / `reg_alpha` / `reg_lambda` / `tree_method`).
    """
    if HAS_XGBOOST:
        return XGBRegressor(
            n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate,
            subsample=subsample, colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha, reg_lambda=reg_lambda, tree_method="hist",
            random_state=RANDOM_STATE, n_jobs=-1,
        )
    if HAS_LIGHTGBM:
        return LGBMRegressor(
            n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate,
            subsample=subsample, colsample_bytree=colsample_bytree,
            reg_alpha=reg_alpha, reg_lambda=reg_lambda,
            random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
        )
    return GradientBoostingRegressor(
        n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate,
        subsample=subsample, random_state=RANDOM_STATE,
    )


def _make_boosted_classifier(n_estimators: int = 300, max_depth: int = 5, learning_rate: float = 0.05):
    """Same fallback chain as `_make_boosted_regressor`, for classification."""
    if HAS_XGBOOST:
        return XGBClassifier(
            n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate,
            subsample=0.9, colsample_bytree=0.9, tree_method="hist",
            eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1,
        )
    if HAS_LIGHTGBM:
        return LGBMClassifier(
            n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate,
            subsample=0.9, colsample_bytree=0.9,
            random_state=RANDOM_STATE, n_jobs=-1, verbose=-1,
        )
    return GradientBoostingClassifier(
        n_estimators=n_estimators, max_depth=max_depth, learning_rate=learning_rate,
        random_state=RANDOM_STATE,
    )


# ---------------------------------------------------------------------------
# Basketball: two independent boosted-tree regressors -> scoreline
# ---------------------------------------------------------------------------

class BasketballScorePredictor:
    """
    Predicts a basketball final score as two independent regressions --
    home points and away points -- each on its own hyperparameter profile:

        home model : n_estimators=1000, max_depth=7
        away model : n_estimators=600,  max_depth=6

    (both share learning_rate=0.009, subsample=0.9, colsample_bytree=0.9,
    reg_alpha=0.1, reg_lambda=0.5, tree_method="hist"). In practice the
    home side carries a bit more predictable signal (home-court effects,
    tempo control), so a slightly larger model budget is spent on it.

    Features are scaled with a `RobustScaler` (median/IQR-based) before
    either regressor sees them, which is deliberately robust to the
    occasional blowout game that would skew a mean/variance-based scaler.
    """

    def __init__(self, feature_columns: Sequence[str] = FEATURE_COLUMNS):
        self.feature_columns = list(feature_columns)
        self.scaler = RobustScaler()
        self.home_model = _make_boosted_regressor(n_estimators=1000, max_depth=7)
        self.away_model = _make_boosted_regressor(n_estimators=600, max_depth=6)
        self.is_fitted = False

    def fit(self, X: pd.DataFrame, y_home, y_away) -> "BasketballScorePredictor":
        Xs = self.scaler.fit_transform(X[self.feature_columns])
        self.home_model.fit(Xs, y_home)
        self.away_model.fit(Xs, y_away)
        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        if not self.is_fitted:
            raise RuntimeError("BasketballScorePredictor must be fit() before predict().")
        Xs = self.scaler.transform(X[self.feature_columns])
        return self.home_model.predict(Xs), self.away_model.predict(Xs)

    def predict_market(self, X: pd.DataFrame) -> pd.DataFrame:
        """Predict scores and arithmetically derive spread / total / moneyline pick."""
        home_pts, away_pts = self.predict(X)
        return derive_market_lines(home_pts, away_pts)

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> "BasketballScorePredictor":
        return joblib.load(path)


def derive_market_lines(home_points, away_points, margin_scale: float = 11.0) -> pd.DataFrame:
    """
    Arithmetic (not learned) derivation of the standard betting-market lines
    from two predicted scores:

      - predicted_spread : home minus away (positive => home favoured)
      - predicted_total   : home plus away
      - moneyline_pick    : whichever side is favoured
      - model_home_prob   : a logistic squashing of the predicted margin into
                            a probability, using a fixed `margin_scale` --
                            "how many points/goals count as one full unit of
                            certainty". This is a simple, transparent stand-in
                            for a win-probability head, not a separately
                            trained classifier: the two regressors are the
                            only learned components here.
    """
    home_points = np.asarray(home_points, dtype=float)
    away_points = np.asarray(away_points, dtype=float)
    spread = home_points - away_points
    total = home_points + away_points
    model_home_prob = 1.0 / (1.0 + np.exp(-spread / margin_scale))
    pick = np.where(spread >= 0, "HOME", "AWAY")
    return pd.DataFrame({
        "predicted_home_score": home_points,
        "predicted_away_score": away_points,
        "predicted_spread": spread,
        "predicted_total": total,
        "model_home_prob": model_home_prob,
        "moneyline_pick": pick,
    })


# ---------------------------------------------------------------------------
# Soccer: two Ridge (L2) regressors -> expected goals
# ---------------------------------------------------------------------------

class SoccerGoalsPredictor:
    """
    Predicts soccer goals scored by each side with two independent Ridge
    (L2-regularized linear) regressions. Ridge is a deliberate choice here:
    goal counts are low and noisy, and a heavily regularized linear model
    resists overfitting on a small-sample-per-team problem far better than
    a deep tree ensemble would.

    Training supports optional per-sample weights (`sample_weight`) so more
    recent matches can be weighted more heavily than old ones -- see
    `recency_weights` for a ready-made exponential-decay weighting scheme.
    """

    def __init__(self, feature_columns: Sequence[str] = FEATURE_COLUMNS, alpha: float = 1.0):
        self.feature_columns = list(feature_columns)
        self.scaler = StandardScaler()
        self.home_model = Ridge(alpha=alpha, random_state=RANDOM_STATE)
        self.away_model = Ridge(alpha=alpha, random_state=RANDOM_STATE)
        self.is_fitted = False

    def fit(self, X: pd.DataFrame, y_home, y_away, sample_weight=None) -> "SoccerGoalsPredictor":
        Xs = self.scaler.fit_transform(X[self.feature_columns])
        self.home_model.fit(Xs, y_home, sample_weight=sample_weight)
        self.away_model.fit(Xs, y_away, sample_weight=sample_weight)
        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        if not self.is_fitted:
            raise RuntimeError("SoccerGoalsPredictor must be fit() before predict().")
        Xs = self.scaler.transform(X[self.feature_columns])
        home_goals = np.clip(self.home_model.predict(Xs), 0, None)
        away_goals = np.clip(self.away_model.predict(Xs), 0, None)
        return home_goals, away_goals

    def predict_market(self, X: pd.DataFrame) -> pd.DataFrame:
        home_goals, away_goals = self.predict(X)
        # goals sit on a much smaller numeric scale than basketball points,
        # so the margin-to-probability logistic needs a much smaller scale
        return derive_market_lines(home_goals, away_goals, margin_scale=1.35)

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> "SoccerGoalsPredictor":
        return joblib.load(path)


def recency_weights(dates, half_life_days: float = 180.0) -> np.ndarray:
    """
    Exponential recency weights: the most recent match in `dates` gets
    weight 1.0, and the weight halves every `half_life_days`. Used to give
    the soccer Ridge models a "weighted features" training signal that
    favours current team form over stale, season-old results.
    """
    dates = pd.to_datetime(pd.Series(dates).reset_index(drop=True))
    age_days = (dates.max() - dates).dt.days.to_numpy(dtype=float)
    return 0.5 ** (age_days / half_life_days)


# ---------------------------------------------------------------------------
# Heterogeneous weighted ensemble: XGBoost + GradientBoosting + RandomForest
# + market-implied probability
# ---------------------------------------------------------------------------

@dataclass
class EnsembleWeights:
    """Blend weights for `HeterogeneousEnsemble`; must sum to 1.0."""
    xgboost: float = 0.30
    gradient_boosting: float = 0.25
    random_forest: float = 0.25
    market: float = 0.20

    def as_dict(self) -> dict:
        return {
            "xgboost": self.xgboost,
            "gradient_boosting": self.gradient_boosting,
            "random_forest": self.random_forest,
            "market": self.market,
        }


class HeterogeneousEnsemble:
    """
    A win/loss probability ensemble blending three structurally different
    learners with the market's own implied probability:

      - a boosted-tree model (XGBoost if installed, else LightGBM, else
        sklearn GradientBoosting -- see `_make_boosted_classifier`)
      - scikit-learn's GradientBoostingClassifier specifically, kept
        separate from the line above so the ensemble stays heterogeneous
        even when XGBoost *is* installed
      - a RandomForestClassifier: bagged, decorrelated trees are a
        structurally different failure mode from either boosting method
      - the market's own odds-implied win probability, which already prices
        in information (injuries, public perception, line movement) the
        statistical features here never see directly

    The four probabilities are combined with fixed weights (`EnsembleWeights`).
    Heterogeneity -- deliberately mixing model families that make different
    kinds of mistakes -- is the point: it is what makes an ensemble more
    robust than any single strong model.
    """

    def __init__(self, weights: Optional[EnsembleWeights] = None,
                 feature_columns: Sequence[str] = FEATURE_COLUMNS):
        self.weights = weights or EnsembleWeights()
        total_weight = sum(self.weights.as_dict().values())
        if not np.isclose(total_weight, 1.0):
            raise ValueError(f"Ensemble weights must sum to 1.0, got {total_weight}")

        self.feature_columns = list(feature_columns)
        self.xgb_model = _make_boosted_classifier()
        self.gbm_model = GradientBoostingClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05, random_state=RANDOM_STATE)
        self.rf_model = RandomForestClassifier(
            n_estimators=400, max_depth=8, random_state=RANDOM_STATE, n_jobs=-1)
        self.is_fitted = False

    def fit(self, X: pd.DataFrame, y_home_win) -> "HeterogeneousEnsemble":
        Xf = X[self.feature_columns]
        y = np.asarray(y_home_win).astype(int)
        self.xgb_model.fit(Xf, y)
        self.gbm_model.fit(Xf, y)
        self.rf_model.fit(Xf, y)
        self.is_fitted = True
        return self

    def predict_proba(self, X: pd.DataFrame, market_home_prob) -> np.ndarray:
        """Blended P(home win), combining all three models with the market probability."""
        if not self.is_fitted:
            raise RuntimeError("HeterogeneousEnsemble must be fit() before predict_proba().")
        Xf = X[self.feature_columns]
        p_xgb = self.xgb_model.predict_proba(Xf)[:, 1]
        p_gbm = self.gbm_model.predict_proba(Xf)[:, 1]
        p_rf = self.rf_model.predict_proba(Xf)[:, 1]
        p_market = np.asarray(market_home_prob, dtype=float)
        w = self.weights
        return (w.xgboost * p_xgb + w.gradient_boosting * p_gbm
                + w.random_forest * p_rf + w.market * p_market)

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> "HeterogeneousEnsemble":
        return joblib.load(path)
