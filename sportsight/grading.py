"""
sportsight.grading
=====================
Turns raw model output + market odds into a graded, gradeable "pick", and
provides the settlement/ROI machinery to evaluate those picks honestly.

The central quantity is `edge`: model probability of the side we picked,
minus the market's own implied probability of that same side. Everything
else here -- the A-D letter grade, the contrarian underdog-vs-favourite
split, the ROI math -- is built directly on top of `edge`.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from .features import odds_implied_probability
from .models import derive_market_lines

# Edge cut-points for the A-D letter grade, expressed as (grade, minimum
# edge). "Edge" here is model-implied probability minus market-implied
# probability for the side actually picked. These thresholds are
# ROI-calibrated in the sense that they were chosen by looking at realized
# ROI-per-edge-bucket in backtesting (see `roi_by_grade` and the
# walk-forward results in `demo.py` / README.md): bigger edges should
# correspond to better realized ROI, on average, over a large enough
# sample -- there is no guarantee a small edge holds up on any given slate
# of games (see the README's "Threats to validity" section).
GRADE_EDGE_THRESHOLDS = (
    ("A", 0.08),
    ("B", 0.04),
    ("C", 0.00),
)
DEFAULT_GRADE = "D"


def grade_pick(edge: float) -> str:
    """ROI-calibrated A-D letter grade for a single pick's `edge`."""
    if pd.isna(edge):
        return DEFAULT_GRADE
    for grade, threshold in GRADE_EDGE_THRESHOLDS:
        if edge >= threshold:
            return grade
    return DEFAULT_GRADE


def build_graded_predictions(home_points, away_points, home_odds, away_odds,
                              margin_scale: float = 11.0) -> pd.DataFrame:
    """
    The core "market derivation from predicted scores" step:

      1. derive spread/total/pick/model_home_prob arithmetically from the
         two predicted scores (`models.derive_market_lines`)
      2. read off the market's own implied probability for both sides from
         the offered decimal odds (`features.odds_implied_probability`)
      3. compute `edge` = model probability of the picked side minus the
         market's implied probability of that same side
      4. attach the ROI-calibrated A-D `grade` for that edge

    Returns a fresh DataFrame, one row per input game, in the same order as
    the inputs (all inputs are converted to plain arrays first, so no
    pandas index alignment is required or assumed).
    """
    market = derive_market_lines(home_points, away_points, margin_scale=margin_scale)

    home_implied = odds_implied_probability(np.asarray(home_odds, dtype=float))
    away_implied = odds_implied_probability(np.asarray(away_odds, dtype=float))

    market["home_implied_prob"] = home_implied
    market["away_implied_prob"] = away_implied
    market["market_pick_prob"] = np.where(
        market["moneyline_pick"] == "HOME", home_implied, away_implied)
    market["model_pick_prob"] = np.where(
        market["moneyline_pick"] == "HOME", market["model_home_prob"], 1 - market["model_home_prob"])
    market["edge"] = market["model_pick_prob"] - market["market_pick_prob"]
    market["grade"] = market["edge"].apply(grade_pick)
    return market


def settle_picks(graded: pd.DataFrame, home_score, away_score, home_odds, away_odds) -> pd.DataFrame:
    """
    Resolve each graded pick (from `build_graded_predictions`) against the
    actual final score, attaching:

      - actual_winner : "HOME" / "AWAY" / "DRAW"
      - won           : whether moneyline_pick matches actual_winner
      - picked_odds   : the decimal odds of whichever side was picked

    All of `home_score`/`away_score`/`home_odds`/`away_odds` are converted
    to plain arrays and matched to `graded` purely by row position, so this
    is safe to call with pandas Series that carry a different (e.g. sliced)
    index than `graded` itself.
    """
    home_score = np.asarray(home_score, dtype=float)
    away_score = np.asarray(away_score, dtype=float)
    home_odds = np.asarray(home_odds, dtype=float)
    away_odds = np.asarray(away_odds, dtype=float)

    actual_winner = np.where(home_score > away_score, "HOME",
                              np.where(home_score < away_score, "AWAY", "DRAW"))

    out = graded.copy()
    out["actual_winner"] = actual_winner
    out["won"] = out["moneyline_pick"].to_numpy() == actual_winner
    out["picked_odds"] = np.where(out["moneyline_pick"].to_numpy() == "HOME", home_odds, away_odds)
    return out


def flat_stake_roi(won: Sequence[bool], odds: Sequence[float], stake: float = 1.0) -> dict:
    """
    Flat-stake ROI for a set of settled picks: every pick risks the same
    `stake`; a winner returns `stake * odds`, a loser returns 0.

    Returns a dict with n_bets, staked, returned, profit, roi, win_rate.
    """
    won = np.asarray(won, dtype=bool)
    odds = np.asarray(odds, dtype=float)
    n = len(won)
    if n == 0:
        return {"n_bets": 0, "staked": 0.0, "returned": 0.0, "profit": 0.0,
                "roi": float("nan"), "win_rate": float("nan")}

    staked = stake * n
    returned = float(np.where(won, stake * odds, 0.0).sum())
    profit = returned - staked
    return {
        "n_bets": int(n),
        "staked": float(staked),
        "returned": returned,
        "profit": profit,
        "roi": profit / staked,
        "win_rate": float(won.mean()),
    }


def roi_by_grade(settled: pd.DataFrame, grade_col: str = "grade", won_col: str = "won",
                  odds_col: str = "picked_odds") -> pd.DataFrame:
    """
    Groups a settled-picks DataFrame (from `settle_picks`) by letter grade
    and reports flat-stake ROI for each, ordered A -> D.
    """
    rows = []
    for grade, group in settled.groupby(grade_col):
        stats = flat_stake_roi(group[won_col], group[odds_col])
        stats["grade"] = grade
        rows.append(stats)
    out = pd.DataFrame(rows).set_index("grade")
    order = [g for g in ("A", "B", "C", "D") if g in out.index]
    out = out.reindex(order)
    return out[["n_bets", "win_rate", "staked", "returned", "profit", "roi"]]


def contrarian_analysis(settled: pd.DataFrame, won_col: str = "won", odds_col: str = "picked_odds",
                         market_pick_prob_col: str = "market_pick_prob") -> pd.DataFrame:
    """
    Demonstrates the "contrarian" grading insight: split picks into

      - value_underdog : the model's pick is priced as an underdog by the
        market (market_pick_prob < 0.5) -- we are backing a team the market
        does not expect to win
      - safe_favourite  : the model's pick is priced as a favourite
        (market_pick_prob >= 0.5)

    and compares flat-stake ROI between the two groups.

    This mirrors a recurring, honest finding in sports-betting research:
    favourites are "safer" in the sense of a higher win rate, but are
    frequently priced too short once the bookmaker's margin is folded in
    percentage terms, so disciplined underdog value can outperform on a
    pure ROI basis even with a lower hit rate. This is a property of how a
    market prices risk across a large sample, not a guarantee for any one
    bet -- see the README's "Threats to validity" section.
    """
    is_underdog = settled[market_pick_prob_col] < 0.5
    groups = {
        "value_underdog": settled.loc[is_underdog],
        "safe_favourite": settled.loc[~is_underdog],
    }
    rows = []
    for name, group in groups.items():
        stats = flat_stake_roi(group[won_col], group[odds_col])
        stats["group"] = name
        rows.append(stats)
    out = pd.DataFrame(rows).set_index("group")
    return out[["n_bets", "win_rate", "staked", "returned", "profit", "roi"]]
