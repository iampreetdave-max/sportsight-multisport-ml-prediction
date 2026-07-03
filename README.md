# SportSight — Multi-Sport ML Prediction Engine (Regression, Ensembles, Elo & Market-Calibrated Grading)

A self-contained, runnable demonstration of the machine-learning methodology
behind SportSight: a multi-sport outcome-prediction approach that predicts
final scorelines directly, derives betting-market lines from those
scorelines arithmetically, and grades each pick against the market's own
odds — all validated with a leak-free, time-ordered backtest against a
naive baseline.

Everything in this repository runs entirely on **synthetic data**. There is
no network access, no API keys, no scraped or licensed data, and no
real team, league, or vendor names anywhere in the codebase. Run it with:

```bash
pip install -r requirements.txt
python demo.py
```

`xgboost` and `lightgbm` are optional — if neither is installed, the code
automatically falls back to scikit-learn's `GradientBoostingRegressor` /
`GradientBoostingClassifier`, so `python demo.py` completes end to end
either way.

---

## Overview

SportSight's core idea is deliberately simple to state and non-trivial to
execute well:

1. **Predict the scoreline, not the outcome.** Instead of training a
   classifier to output "home win / away win", two independent regressors
   predict the *actual final score* for each side. Moneyline, spread, and
   total lines are then derived **arithmetically** from those two numbers —
   there is no separate spread model or total model to maintain, and the
   three outputs are always internally consistent with each other by
   construction.
2. **Feature the present, not the future.** All features — rolling
   scoring/conceding form, net rating, win percentage, and a live Elo
   rating — are computed so that a game's features only ever depend on
   games that happened *before* it. This is what makes the backtest in
   Section 7 below trustworthy rather than optimistic.
3. **Grade against the market, not in the abstract.** A prediction is only
   interesting relative to what the market already thinks. Every graded
   pick carries an `edge` — model-implied probability minus the market's
   own odds-implied probability for the side picked — and it is `edge`,
   not raw model confidence, that drives the A–D letter grade and the ROI
   analysis.

## Why this is AI-first

The graded picks users would see **are** the model's inference output
compared against the market, end to end:

- The scoreline (and everything derived from it — spread, total,
  moneyline) comes directly from two trained regression models
  (`sportsight.models`), not a hand-written rules engine.
- The letter grade and the "value" call are a direct function of the
  model's predicted probability versus the market's implied probability
  (`sportsight.grading`) — there is no manual curation step between model
  output and graded pick.
- Two independent calibration paths — genuine Platt scaling and a bespoke
  heuristic (`sportsight.calibration`) — both consume raw model output as
  their only input.
- The headline validation metric (Section 7 / `sportsight.backtest`) is a
  direct, leak-free comparison of the trained model's own predictions
  against a no-model baseline, not a curated anecdote.

In a production deployment, the synthetic generator in `sportsight/synth.py`
would be replaced by a live feed from a commercial sports-stats and odds
API; every other module — features, Elo, models, calibration, grading,
backtesting — is written to be agnostic to where its input rows came from,
provided the schema matches.

## Model families

| Sport | Target | Model | Notes |
|---|---|---|---|
| Basketball | home points, away points | Two independent boosted-tree regressors (XGBoost preferred; LightGBM, then scikit-learn `GradientBoostingRegressor`, as fallbacks) | Home model: `n_estimators=1000, max_depth=7`. Away model: `n_estimators=600, max_depth=6`. Both: `learning_rate=0.009, subsample=0.9, colsample_bytree=0.9, reg_alpha=0.1, reg_lambda=0.5, tree_method="hist"`. Features are scaled with a `RobustScaler`. |
| Soccer | home goals, away goals | Two independent `Ridge` (L2) regressors | Low-scoring, noisy goal counts favour a heavily regularized linear model over a deep tree ensemble; training supports recency-weighted samples (`sportsight.models.recency_weights`) so current form counts more than season-old results. |
| Either | home-win probability | `HeterogeneousEnsemble`: a boosted-tree model + scikit-learn `GradientBoostingClassifier` + `RandomForestClassifier` + the market's own implied probability, combined with fixed weights | Deliberately mixes structurally different model families (boosting, bagging, a linear market prior) so the blend is more robust than any single model. |

Feature engineering (`sportsight.features`) is pure-function, leak-free,
and shared by every model above: trailing N-game rolling scoring/conceding
averages, points/goals-per-game diffs, net-rating diff, win-percentage
diff, and odds-implied probability (`1 / decimal_odds`, with an
overround-removal helper). A dynamic Elo rating (`sportsight.elo`, K=20,
initial rating 1500, updated match-by-match) is tracked separately because
— unlike the rolling stats — it is stateful and must be replayed once, in
date order, over the full history; its **pre-game** rating is what feeds
the models, so it carries no information from the game it is predicting.

## The contrarian grading insight

`sportsight.grading.contrarian_analysis` splits settled picks into two
groups and compares realized, flat-stake ROI between them:

- **value underdogs** — games where the model's pick is priced as an
  underdog by the market (implied probability below 50%)
- **safe favourites** — games where the model's pick is already the
  market's favourite

The recurring, honest pattern this is designed to surface: favourites win
more often, but are frequently priced *too* short once the bookmaker's
margin is included in percentage terms, so disciplined underdog value can
outperform on pure ROI even with a lower hit rate. The A–D letter grade
(`sportsight.grading.grade_pick`) is deliberately keyed off this same
`edge` quantity (model probability minus market probability) rather than
off raw confidence — a high-confidence pick on a short-priced favourite can
easily carry less real value than a modest-confidence pick on a
mispriced underdog.

## Calibration: two answers to two different questions

- **`PlattScaler`** (`sportsight.calibration.PlattScaler`) fits a genuine
  logistic regression of realized outcomes on raw model output. It answers
  "if the model says 70%, does that actually happen about 70% of the
  time?" — the standard statistical definition of calibration.
- **`heuristic_confidence`** (`sportsight.calibration.heuristic_confidence`)
  is a bespoke, explicitly non-statistical formula for a user-facing
  0–100 "confidence" score:

  ```text
  confidence = min(max_prob * 60, 60) + min(margin * 200, 40)
  ```

  It blends how far the model's win probability sits from a coin flip
  (up to 60 points) with how large the predicted scoring margin is (up to
  40 points). It exists for explainable product display, not for the
  ROI/grading math — that math is driven by `edge`, described above.

## Backtesting methodology (and why it's the honest part)

`sportsight.backtest.run_walk_forward_backtest` runs an **expanding-window,
time-ordered walk-forward** evaluation: each fold's model is trained from
scratch on every game strictly before that fold and evaluated only on the
games after it — never shuffled, never trained on the future. Its result is
compared, fold by fold, against `favourite_baseline_predictions`: the
trivial strategy of always backing whichever side the market already
prices as the favourite.

### Threats to validity (honest note)

This is a synthetic-data demonstration, and the following limitations are
real and worth stating plainly rather than glossing over:

- **The signal is intentionally modest.** The synthetic market is
  constructed to be informative but imperfect (see `sportsight/synth.py`),
  which is realistic — but it also means a rigorous, leak-free holdout
  typically shows the model beating the back-the-favourite baseline by
  only a small margin, not a dramatic one. That is the expected, honest
  result: beating an efficient market consistently is hard, and any
  pipeline (including this one, including on real data) that appears to
  beat it by a wide margin on a backtest should be checked carefully for
  leakage before the result is trusted.
- **Small samples produce noisy grade buckets.** With a modest number of
  holdout games, the "A" grade bucket can contain very few picks, so its
  reported ROI can swing a lot game-to-game. The grade thresholds
  (`sportsight.grading.GRADE_EDGE_THRESHOLDS`) are fixed, explainable edge
  cut-points, not something re-fit on every run — treat any single run's
  per-grade ROI as illustrative, not as a proof of edge.
- **Synthetic data cannot capture real-world regime change.** Injuries,
  roster turnover, motivation/tanking, and travel/rest effects are not
  modelled here at all; a live deployment would need real, current
  features covering all of that, sourced from a commercial sports-stats
  and odds API.
- **This is a methodology demonstration, not investment or betting
  advice.** Nothing in this repository should be used to make real wagers.

## Repository structure

```text
Source_Code/
├── demo.py                  # end-to-end runnable walkthrough (python demo.py)
├── requirements.txt
├── README.md
└── sportsight/
    ├── __init__.py
    ├── synth.py              # synthetic match/odds data generator (offline, seeded)
    ├── features.py           # pure pandas feature engineering (rolling form, diffs, odds)
    ├── elo.py                # dynamic, match-by-match Elo rating system
    ├── models.py             # scoreline regressors (basketball, soccer) + ensemble
    ├── calibration.py        # Platt scaling + bespoke heuristic confidence
    ├── grading.py            # market derivation, A-D grading, ROI, contrarian analysis
    └── backtest.py           # leak-free walk-forward evaluation vs. a naive baseline
```

## Quickstart

```bash
cd Source_Code
pip install -r requirements.txt
python demo.py
```

The script prints, in order: synthetic data generation, feature/Elo
engineering, basketball model training, graded/settled picks with an
ROI-by-grade table, the contrarian underdog-vs-favourite comparison,
calibration output, the heterogeneous ensemble's holdout accuracy, a soccer
Ridge-model example, and finally the walk-forward backtest of the model
against the back-the-favourite baseline.

---

**Author:** Pansari Kanishk Krishan Murari, B.E. CSE (AI-ML), NLJIET (GTU)
