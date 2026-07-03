"""
sportsight.backtest
=====================
Leak-free, time-ordered backtesting utilities.

The one rule every function in this module exists to enforce: a model must
never be trained on data from *after* the games it is being evaluated on.
`walk_forward_splits` enforces this at the split level; combined with the
already-leak-free features in `sportsight.features` / `sportsight.elo`
(which only ever look backwards in time relative to each game), this gives
an end-to-end leak-free evaluation pipeline.

`run_walk_forward_backtest` uses this machinery to answer the honest
question this whole package is built around: does the trained model
actually beat the trivial "always back the market favourite" baseline,
out-of-sample? See the README's "Threats to validity" section for how to
read the answer.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
import pandas as pd

from . import models


def walk_forward_splits(df: pd.DataFrame, date_col: str = "date", n_splits: int = 5,
                         min_train_fraction: float = 0.4) -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Expanding-window, time-ordered walk-forward split.

    Rows are (stably) sorted by `date_col` first. The earliest
    `min_train_fraction` of rows become the initial training window; the
    remainder is cut into `n_splits` contiguous test folds. Fold i's model
    is trained on every row strictly before that fold (an *expanding*
    window -- fold 2's training set is a superset of fold 1's -- never a
    shuffled or randomly-sampled one).

    Returns a list of (train_positions, test_positions) index arrays. These
    are *positions* into the date-sorted frame -- i.e. use them with
    `df.sort_values(date_col).reset_index(drop=True).iloc[positions]`, which
    is exactly what `run_walk_forward_backtest` does.
    """
    n = len(df)
    order = np.argsort(df[date_col].to_numpy(), kind="mergesort")  # stable: ties keep input order
    start = int(n * min_train_fraction)
    if start < 1 or start >= n:
        raise ValueError("min_train_fraction leaves no room for both training and testing")

    fold_edges = np.linspace(start, n, n_splits + 1, dtype=int)
    splits = []
    for i in range(n_splits):
        train_end, test_end = fold_edges[i], fold_edges[i + 1]
        if test_end <= train_end:
            continue
        splits.append((order[:train_end], order[train_end:test_end]))
    return splits


def favourite_baseline_predictions(df: pd.DataFrame) -> np.ndarray:
    """
    The "back the market favourite" baseline: pick whichever side has the
    lower decimal odds (i.e. the higher implied probability) -- every
    single time, with no model at all. Returns an array of "HOME"/"AWAY".
    """
    home_implied = 1.0 / df["home_odds"].to_numpy(dtype=float)
    away_implied = 1.0 / df["away_odds"].to_numpy(dtype=float)
    return np.where(home_implied >= away_implied, "HOME", "AWAY")


def actual_winner(df: pd.DataFrame) -> np.ndarray:
    """"HOME" / "AWAY" / "DRAW" from the actual final score."""
    home_score = df["home_score"].to_numpy(dtype=float)
    away_score = df["away_score"].to_numpy(dtype=float)
    return np.where(home_score > away_score, "HOME", np.where(home_score < away_score, "AWAY", "DRAW"))


def accuracy(picks: np.ndarray, actual: np.ndarray) -> float:
    """
    Fraction of *decided* games (excludes draws, which are a push rather
    than a right/wrong moneyline call) where `picks` matches `actual`.
    """
    picks = np.asarray(picks)
    actual = np.asarray(actual)
    decided = actual != "DRAW"
    if decided.sum() == 0:
        return float("nan")
    return float((picks[decided] == actual[decided]).mean())


def run_walk_forward_backtest(df: pd.DataFrame, n_splits: int = 5, min_train_fraction: float = 0.4,
                               feature_columns: Sequence[str] = models.FEATURE_COLUMNS) -> pd.DataFrame:
    """
    Runs the full leak-free walk-forward backtest: for each fold, fit a
    *fresh* `BasketballScorePredictor` on the training positions only,
    predict on the held-out test positions, and compare the model's
    moneyline pick against the naive favourite baseline -- both scored
    against the actual result. Every fold's model is refit from scratch
    (no state carries over between folds).

    Returns one row per fold plus a final "OVERALL" row pooling every
    fold's test games, with columns: fold, n_train, n_test,
    model_accuracy, baseline_accuracy, edge_vs_baseline.
    """
    sorted_df = df.sort_values("date").reset_index(drop=True)
    splits = walk_forward_splits(sorted_df, n_splits=n_splits, min_train_fraction=min_train_fraction)
    if not splits:
        raise ValueError("No valid walk-forward folds were produced -- is there enough data?")

    rows = []
    all_model_correct: List[np.ndarray] = []
    all_baseline_correct: List[np.ndarray] = []

    for fold_i, (train_pos, test_pos) in enumerate(splits, start=1):
        train_df = sorted_df.iloc[train_pos]
        test_df = sorted_df.iloc[test_pos]

        model = models.BasketballScorePredictor(feature_columns=feature_columns)
        model.fit(train_df, train_df["home_score"], train_df["away_score"])
        market = model.predict_market(test_df)

        model_pick = market["moneyline_pick"].to_numpy()
        baseline_pick = favourite_baseline_predictions(test_df)
        actual = actual_winner(test_df)
        decided = actual != "DRAW"

        all_model_correct.append((model_pick == actual)[decided])
        all_baseline_correct.append((baseline_pick == actual)[decided])

        rows.append({
            "fold": fold_i,
            "n_train": len(train_df),
            "n_test": len(test_df),
            "model_accuracy": accuracy(model_pick, actual),
            "baseline_accuracy": accuracy(baseline_pick, actual),
        })

    result = pd.DataFrame(rows)
    result["edge_vs_baseline"] = result["model_accuracy"] - result["baseline_accuracy"]

    overall_model = float(np.concatenate(all_model_correct).mean())
    overall_baseline = float(np.concatenate(all_baseline_correct).mean())
    overall_row = pd.DataFrame([{
        "fold": "OVERALL",
        "n_train": np.nan,
        "n_test": int(sum(len(a) for a in all_model_correct)),
        "model_accuracy": overall_model,
        "baseline_accuracy": overall_baseline,
        "edge_vs_baseline": overall_model - overall_baseline,
    }])
    return pd.concat([result, overall_row], ignore_index=True)
