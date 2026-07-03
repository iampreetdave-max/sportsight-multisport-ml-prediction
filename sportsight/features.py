"""
sportsight.features
=====================
Pure, side-effect-free feature engineering helpers over pandas DataFrames.

Every function here is a deterministic transformation: given the same input
it always returns the same output, and none of them mutate the DataFrame
passed in. Rolling/aggregate statistics are always shifted by one game
before being attached to a fixture, so a team's "form" features for game N
are computed strictly from games 1..N-1 -- never from game N itself. That
one-game shift is what makes them safe to use as *pre-game* model inputs
with no risk of leaking the outcome being predicted into its own features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "odds_implied_probability",
    "remove_overround",
    "matches_to_long_format",
    "add_rolling_form",
    "attach_team_form_to_matches",
    "build_feature_matrix",
]


def odds_implied_probability(decimal_odds):
    """
    Convert decimal odds to the bookmaker-implied win probability: 1 / odds.

    Works on a scalar, a list/array, or a pandas Series (in which case a
    Series with the same index is returned). Note that summing the implied
    probabilities of every outcome in a market gives a number slightly above
    1.0 -- the excess is the bookmaker's overround/margin; see
    `remove_overround` to strip it back out.
    """
    is_series = isinstance(decimal_odds, pd.Series)
    odds = np.asarray(decimal_odds, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        prob = np.where(odds > 0, 1.0 / odds, np.nan)
    if is_series:
        return pd.Series(prob, index=decimal_odds.index, name="implied_prob")
    return prob


def remove_overround(*implied_probs):
    """
    Normalize a set of raw implied probabilities (e.g. from
    `odds_implied_probability`) so they sum to 1.0, removing the
    bookmaker's margin. Pass 2 arrays (moneyline) or 3 arrays (1X2) of equal
    length; returns the same number of normalized arrays, in the same order.
    """
    arrays = [np.asarray(p, dtype=float) for p in implied_probs]
    total = sum(arrays)
    return tuple(a / total for a in arrays)


def matches_to_long_format(matches: pd.DataFrame) -> pd.DataFrame:
    """
    Reshape one-row-per-match data into two-rows-per-match "team form" data:
    one row for the home team's perspective, one for the away team's. This
    is the natural shape for computing rolling/aggregate per-team form.

    Expects columns: game_id, date, home_team, away_team, home_score,
    away_score (extra columns are ignored).
    """
    home = pd.DataFrame({
        "game_id": matches["game_id"].to_numpy(),
        "date": matches["date"].to_numpy(),
        "team": matches["home_team"].to_numpy(),
        "opponent": matches["away_team"].to_numpy(),
        "is_home": 1,
        "scored": matches["home_score"].to_numpy(),
        "conceded": matches["away_score"].to_numpy(),
    })
    away = pd.DataFrame({
        "game_id": matches["game_id"].to_numpy(),
        "date": matches["date"].to_numpy(),
        "team": matches["away_team"].to_numpy(),
        "opponent": matches["home_team"].to_numpy(),
        "is_home": 0,
        "scored": matches["away_score"].to_numpy(),
        "conceded": matches["home_score"].to_numpy(),
    })
    long_df = pd.concat([home, away], ignore_index=True)
    long_df["win"] = (long_df["scored"] > long_df["conceded"]).astype(int)
    long_df["draw"] = (long_df["scored"] == long_df["conceded"]).astype(int)
    return long_df.sort_values(["team", "date", "game_id"]).reset_index(drop=True)


def add_rolling_form(long_df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """
    Add trailing N-game rolling form columns to team-long data (the output
    of `matches_to_long_format`): rolling_scored, rolling_conceded,
    rolling_win_pct, games_played_prior.

    Every rolling stat is computed with `shift(1)` before the rolling
    window, so game N's features are built strictly from games before it
    (`min_periods=1` just means "average over however many prior games
    exist, down to one" -- it does not relax the leak-free shift).
    """
    long_df = long_df.sort_values(["team", "date", "game_id"]).copy()
    grouped = long_df.groupby("team", group_keys=False)

    long_df["rolling_scored"] = grouped["scored"].transform(
        lambda s: s.shift(1).rolling(window=n, min_periods=1).mean())
    long_df["rolling_conceded"] = grouped["conceded"].transform(
        lambda s: s.shift(1).rolling(window=n, min_periods=1).mean())
    long_df["rolling_win_pct"] = grouped["win"].transform(
        lambda s: s.shift(1).rolling(window=n, min_periods=1).mean())
    long_df["games_played_prior"] = grouped.cumcount()
    return long_df


def attach_team_form_to_matches(matches: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """
    Compute rolling form (via `matches_to_long_format` + `add_rolling_form`)
    and pivot it back onto the original one-row-per-match layout as
    home_rolling_* / away_rolling_* columns, merged on game_id.
    """
    long_df = add_rolling_form(matches_to_long_format(matches), n=n)

    home_cols = ["rolling_scored", "rolling_conceded", "rolling_win_pct", "games_played_prior"]
    home_form = long_df.loc[long_df["is_home"] == 1, ["game_id"] + home_cols].rename(columns={
        "rolling_scored": "home_rolling_scored",
        "rolling_conceded": "home_rolling_conceded",
        "rolling_win_pct": "home_rolling_win_pct",
        "games_played_prior": "home_games_played_prior",
    })
    away_form = long_df.loc[long_df["is_home"] == 0, ["game_id"] + home_cols].rename(columns={
        "rolling_scored": "away_rolling_scored",
        "rolling_conceded": "away_rolling_conceded",
        "rolling_win_pct": "away_rolling_win_pct",
        "games_played_prior": "away_games_played_prior",
    })

    return matches.merge(home_form, on="game_id", how="left").merge(away_form, on="game_id", how="left")


def build_feature_matrix(matches: pd.DataFrame, n: int = 5, drop_warmup: bool = True) -> pd.DataFrame:
    """
    End-to-end feature engineering over a one-row-per-match DataFrame:

      1. attach trailing-N-game rolling form for both teams (leak-free)
      2. derive points/goals-per-game diff, points/goals-against diff,
         net-rating diff, and win-% diff
      3. derive odds-implied probabilities from decimal odds (if present)

    Does NOT attach Elo -- Elo lives in `sportsight.elo` because it is a
    stateful, sequentially-updated feature rather than a stateless rolling
    aggregate, and must be replayed once, in date order, over the whole
    history (see `elo.compute_elo_features`). Typical usage is to run Elo
    first and feed its output into this function, so the Elo columns just
    pass through the merges below untouched.

    If `drop_warmup` is True (default), rows where either team has zero
    prior games are dropped, since their rolling form is undefined (NaN) by
    construction -- there is no honest way to fill that in without either
    fabricating information or leaking the current game into its own
    features.
    """
    out = attach_team_form_to_matches(matches, n=n)

    out["home_ppg"] = out["home_rolling_scored"]
    out["away_ppg"] = out["away_rolling_scored"]
    out["ppg_diff"] = out["home_rolling_scored"] - out["away_rolling_scored"]
    out["papg_diff"] = out["home_rolling_conceded"] - out["away_rolling_conceded"]
    out["net_rating_diff"] = (
        (out["home_rolling_scored"] - out["home_rolling_conceded"])
        - (out["away_rolling_scored"] - out["away_rolling_conceded"])
    )
    out["win_pct_diff"] = out["home_rolling_win_pct"] - out["away_rolling_win_pct"]

    if "home_odds" in out.columns:
        out["home_implied_prob"] = odds_implied_probability(out["home_odds"]).to_numpy()
    if "away_odds" in out.columns:
        out["away_implied_prob"] = odds_implied_probability(out["away_odds"]).to_numpy()

    if drop_warmup:
        warmup_mask = (out["home_games_played_prior"] == 0) | (out["away_games_played_prior"] == 0)
        out = out.loc[~warmup_mask].reset_index(drop=True)

    return out
