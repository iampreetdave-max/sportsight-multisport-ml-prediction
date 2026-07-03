"""
sportsight.synth
==================
Synthetic match-data generator.

Everything in the SportSight demo runs entirely offline against data
generated here: no network calls, no API keys, no scraped or licensed data
of any kind. Team identities are anonymous placeholders (e.g. "BAS-07"),
and scores / odds are simulated from a simple, transparent statistical
model:

  1. Each team gets a latent "strength" that drifts slowly over time (a
     random walk), so team quality genuinely changes -- this gives the Elo
     system and the rolling-form features something real to track.
  2. Scores are simulated from the strength difference plus a home-field
     advantage plus noise (Gaussian noise for basketball's high-scoring
     point totals, Poisson noise for soccer's low-scoring goal counts).
  3. Odds are derived from the *same pre-game* true win probability used to
     simulate the score -- never from the realized result, since that would
     leak the outcome into a feature. A bookmaker-style overround plus
     independent market noise is layered on top, so the synthetic market is
     informative but imperfect: beatable in principle, not trivially.

If a real deployment of this methodology existed, this module is the piece
that would be replaced by a live feed from a commercial sports-stats /
odds API -- everything downstream (features, Elo, models, grading) is
agnostic to where the rows came from, as long as the schema matches.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_SEED = 7
DEFAULT_OVERROUND = 1.06  # ~6% bookmaker margin, typical of a mainstream market


def _team_pool(n_teams: int, sport: str) -> list:
    """Anonymous, generic team identifiers -- no real team/league names."""
    prefix = "BAS" if sport == "basketball" else "SOC"
    return [f"{prefix}-{i:02d}" for i in range(1, n_teams + 1)]


def _poisson_pmf_grid(lam: float, max_goals: int = 10) -> np.ndarray:
    """P(X = k) for k = 0..max_goals under a Poisson(lam), via log-space (no scipy needed)."""
    k = np.arange(0, max_goals + 1)
    log_factorial_k = np.array([np.sum(np.log(np.arange(1, ki + 1))) for ki in k])
    log_pmf = k * np.log(lam) - lam - log_factorial_k
    return np.exp(log_pmf)


def _soccer_1x2_probs(lam_home: float, lam_away: float, max_goals: int = 10) -> tuple:
    """Exact 1X2 (home/draw/away) probabilities implied by two independent Poisson goal totals."""
    p_home_goals = _poisson_pmf_grid(lam_home, max_goals)
    p_away_goals = _poisson_pmf_grid(lam_away, max_goals)
    joint = np.outer(p_home_goals, p_away_goals)  # joint[i, j] = P(home scores i, away scores j)
    p_home_win = np.tril(joint, k=-1).sum()
    p_draw = np.trace(joint)
    p_away_win = np.triu(joint, k=1).sum()
    norm = p_home_win + p_draw + p_away_win
    return p_home_win / norm, p_draw / norm, p_away_win / norm


def _apply_overround(true_probs: list, overround: float, market_noise: float,
                      rng: np.random.Generator) -> list:
    """
    Turn a list of "true" pre-game probabilities (summing to ~1) into
    bookmaker-style "juiced" probabilities (summing to `overround`), each
    perturbed by independent market noise, then invert to decimal odds.
    This is shared by both the 2-way (moneyline) and 3-way (1X2) markets.
    """
    n_outcomes = len(true_probs)
    margin_each = (overround - 1.0) / n_outcomes
    booked = []
    for p in true_probs:
        p = np.asarray(p, dtype=float)
        noisy = p * (1 + margin_each) + rng.normal(0, market_noise, size=p.shape)
        booked.append(np.clip(noisy, 0.02, 0.99))
    return [np.round(1.0 / b, 2) for b in booked]


def generate_matches(n_teams: int = 20, n_rounds: int = 22, sport: str = "basketball",
                      start_date: str = "2021-10-01", seed: int = DEFAULT_SEED,
                      overround: float = DEFAULT_OVERROUND, market_strength_noise: float = 0.55,
                      market_noise: float = 0.02) -> pd.DataFrame:
    """
    Simulate a chronological, round-robin-style league schedule for either
    "basketball" or "soccer".

    Each "round" pairs up all teams once (shuffled), so every team plays
    roughly once per round; team strength does a small random walk between
    rounds, and the schedule date advances by a week per round. Returns a
    one-row-per-match DataFrame sorted by date with columns:

        game_id, date, season, sport, home_team, away_team,
        home_score, away_score, home_odds, away_odds, draw_odds

    `draw_odds` is NaN for basketball (no draws); `home_odds`/`away_odds`
    are always populated. All values are synthetic.

    A deliberate modelling choice: match outcomes are simulated from each
    team's *exact* latent strength, but the odds are priced from a *noisy
    estimate* of that same strength (`market_strength_noise`) -- a real
    bookmaker never has oracle access to true team quality either, it has
    to estimate it from public information, same as any model would. This
    is what keeps the synthetic market informative-but-imperfect rather
    than unbeatable by construction: a feature-driven model (rolling form,
    Elo -- built from the same noisy history a market-watcher would see)
    has a genuine, if modest, opportunity to out-predict it.
    """
    if sport not in ("basketball", "soccer"):
        raise ValueError("sport must be 'basketball' or 'soccer'")

    rng = np.random.default_rng(seed)
    teams = _team_pool(n_teams, sport)
    strength = {t: rng.normal(0.0, 1.0) for t in teams}
    home_advantage = 3.2 if sport == "basketball" else 0.28

    records = []
    current_date = pd.Timestamp(start_date)
    game_id = 0

    for _round in range(n_rounds):
        shuffled = teams.copy()
        rng.shuffle(shuffled)
        pairings = list(zip(shuffled[0::2], shuffled[1::2]))

        for home, away in pairings:
            # Exact latent gap -- drives the actual simulated result.
            true_skill_gap = strength[home] - strength[away]

            # Noisy *estimate* of the same gap -- drives the odds. See the
            # docstring above for why the market only sees this, not the
            # exact value used for the outcome.
            market_skill_gap = (
                (strength[home] + rng.normal(0, market_strength_noise))
                - (strength[away] + rng.normal(0, market_strength_noise))
            )

            if sport == "basketball":
                base_pace = 106.0
                home_score = int(max(70, round(rng.normal(
                    base_pace + true_skill_gap * 6.5 + home_advantage, 9.0))))
                away_score = int(max(70, round(rng.normal(
                    base_pace - true_skill_gap * 6.5, 9.0))))

                market_home_prob = 1.0 / (1.0 + np.exp(-(market_skill_gap + home_advantage * 0.10)))
                home_odds, away_odds = _apply_overround(
                    [market_home_prob, 1 - market_home_prob], overround, market_noise, rng)
                draw_odds = float("nan")
            else:
                lam_home = max(0.2, 1.30 + true_skill_gap * 0.5 + home_advantage)
                lam_away = max(0.2, 1.10 - true_skill_gap * 0.5)
                home_score = int(rng.poisson(lam_home))
                away_score = int(rng.poisson(lam_away))

                market_lam_home = max(0.2, 1.30 + market_skill_gap * 0.5 + home_advantage)
                market_lam_away = max(0.2, 1.10 - market_skill_gap * 0.5)
                p_home, p_draw, p_away = _soccer_1x2_probs(market_lam_home, market_lam_away)
                home_odds, draw_odds, away_odds = _apply_overround(
                    [p_home, p_draw, p_away], overround, market_noise, rng)

            game_id += 1
            records.append({
                "game_id": game_id,
                "date": current_date,
                "season": int(current_date.year),
                "sport": sport,
                "home_team": home,
                "away_team": away,
                "home_score": home_score,
                "away_score": away_score,
                "home_odds": float(home_odds),
                "away_odds": float(away_odds),
                "draw_odds": float(draw_odds),
            })

        current_date = current_date + pd.Timedelta(days=7)
        for t in teams:
            strength[t] += rng.normal(0, 0.06)  # slow week-to-week drift in true team quality

    return pd.DataFrame.from_records(records).sort_values(["date", "game_id"]).reset_index(drop=True)


def generate_demo_datasets(seed: int = DEFAULT_SEED) -> dict:
    """
    Convenience wrapper used by demo.py: one basketball dataset + one soccer
    dataset. Sized generously (multiple synthetic "seasons" worth of
    games) so that the basketball model -- a 1000-tree, depth-7 gradient
    boosted regressor -- has enough rows to learn genuine signal rather
    than simply overfitting a small sample; that is what makes the
    walk-forward backtest in Section 7 of `demo.py` a fair test.
    """
    return {
        "basketball": generate_matches(
            n_teams=26, n_rounds=36, sport="basketball", start_date="2021-10-01", seed=seed),
        "soccer": generate_matches(
            n_teams=20, n_rounds=28, sport="soccer", start_date="2021-08-01", seed=seed + 1),
    }
