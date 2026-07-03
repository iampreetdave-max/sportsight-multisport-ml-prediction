"""
sportsight.elo
================
A dynamic Elo rating system, updated one match at a time in chronological
order.

Because a team's rating only ever reflects games played *before* the
current one, the pre-game rating is safe to use directly as a live model
feature with no risk of leaking the current game's own result into its own
feature -- unlike the rolling-average features in `sportsight.features`,
which are stateless aggregates, Elo is inherently sequential/stateful: you
cannot compute "today's rating" without replaying every prior game in
order first.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict

import pandas as pd

DEFAULT_K = 20
DEFAULT_INITIAL_RATING = 1500.0
DEFAULT_HOME_ADVANTAGE = 65.0


class EloRatingSystem:
    """
    Standard logistic Elo rating system with an optional home-field bonus
    baked into the *expected*-score calculation only (it is never added to
    a team's stored/persisted rating).

    Parameters
    ----------
    k : float
        The K-factor -- how many rating points change hands after a single
        game. Higher K reacts faster to recent results but is noisier.
        Default 20, a common choice for a moderately dynamic team sport.
    initial_rating : float
        Rating assigned to a team the first time it is seen. Default 1500,
        the traditional Elo starting point.
    home_advantage : float
        Rating-point bonus applied to the home team only when computing the
        *expected* score for a game -- models home-court/home-field effects
        without permanently inflating a team's underlying rating.
    """

    def __init__(self, k: float = DEFAULT_K, initial_rating: float = DEFAULT_INITIAL_RATING,
                 home_advantage: float = DEFAULT_HOME_ADVANTAGE):
        self.k = k
        self.initial_rating = initial_rating
        self.home_advantage = home_advantage
        self.ratings: Dict[str, float] = defaultdict(lambda: initial_rating)
        self.games_played: Dict[str, int] = defaultdict(int)

    def get_rating(self, team: str) -> float:
        """Current rating for `team` (its initial rating if never seen before)."""
        return self.ratings[team]

    @staticmethod
    def expected_score(rating_a: float, rating_b: float) -> float:
        """Probability that a side rated `rating_a` beats a side rated `rating_b`."""
        return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / 400.0))

    def update(self, home_team: str, away_team: str, home_score: float, away_score: float) -> dict:
        """
        Apply the result of one match and update both teams' ratings in
        place (K=20, initial 1500 by default). Returns a dict with the
        *pre-update* ratings/expectation -- the values that are safe to use
        as pre-game features -- plus the post-update ratings for reference.
        """
        home_rating_pre = self.ratings[home_team]
        away_rating_pre = self.ratings[away_team]

        expected_home = self.expected_score(home_rating_pre + self.home_advantage, away_rating_pre)

        if home_score > away_score:
            actual_home = 1.0
        elif home_score < away_score:
            actual_home = 0.0
        else:
            actual_home = 0.5  # draw (soccer)

        delta = self.k * (actual_home - expected_home)
        self.ratings[home_team] = home_rating_pre + delta
        self.ratings[away_team] = away_rating_pre - delta
        self.games_played[home_team] += 1
        self.games_played[away_team] += 1

        return {
            "home_elo_pre": home_rating_pre,
            "away_elo_pre": away_rating_pre,
            "home_elo_win_expectation": expected_home,
            "home_elo_post": self.ratings[home_team],
            "away_elo_post": self.ratings[away_team],
        }


def compute_elo_features(matches: pd.DataFrame, k: float = DEFAULT_K,
                          initial_rating: float = DEFAULT_INITIAL_RATING,
                          home_advantage: float = DEFAULT_HOME_ADVANTAGE) -> pd.DataFrame:
    """
    Replay a full match history in chronological order through a fresh
    `EloRatingSystem` and return the input DataFrame with pre-game Elo
    columns attached:

        home_elo_pre, away_elo_pre, elo_diff, home_elo_win_expectation

    `matches` must have `date` and `game_id` columns to establish
    chronological order; a working copy is sorted internally, but the
    returned DataFrame is restored to the caller's original row order, so
    it can be safely used as a drop-in replacement for `matches` in the
    rest of the pipeline (e.g. passed straight into
    `sportsight.features.build_feature_matrix`).
    """
    working = matches.sort_values(["date", "game_id"]).copy()
    elo = EloRatingSystem(k=k, initial_rating=initial_rating, home_advantage=home_advantage)

    pre_home, pre_away, pre_expectation = [], [], []
    for row in working.itertuples(index=False):
        result = elo.update(row.home_team, row.away_team, row.home_score, row.away_score)
        pre_home.append(result["home_elo_pre"])
        pre_away.append(result["away_elo_pre"])
        pre_expectation.append(result["home_elo_win_expectation"])

    working["home_elo_pre"] = pre_home
    working["away_elo_pre"] = pre_away
    working["elo_diff"] = working["home_elo_pre"] - working["away_elo_pre"]
    working["home_elo_win_expectation"] = pre_expectation

    return working.sort_index()
