"""
SportSight demo -- end to end, on synthetic data, no network/keys required.

Run with:
    python demo.py

Pipeline
--------
  1. Generate synthetic basketball + soccer match histories (sportsight.synth)
  2. Engineer features: rolling form, net rating, win %, odds-implied
     probability (sportsight.features), plus a live Elo rating (sportsight.elo)
  3. Train the basketball scoreline model -- two boosted-tree regressors --
     and the soccer scoreline model -- two Ridge regressors (sportsight.models)
  4. Turn predicted scores into graded picks vs. the market and settle them
     for real ROI, including the contrarian underdog-value analysis
     (sportsight.grading)
  5. Calibrate confidence two ways: genuine Platt scaling and the bespoke
     heuristic score (sportsight.calibration)
  6. Run a heterogeneous ensemble (XGBoost/GBM + GradientBoosting +
     RandomForest + market probability)
  7. Run a leak-free, time-ordered walk-forward backtest of the basketball
     model against a "back the market favourite" baseline (sportsight.backtest)

Every number below comes from a seeded synthetic random-number generator --
there is no live data, no network access, and no credentials anywhere in
this codebase.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from sportsight import synth, features, elo, models, calibration, grading, backtest

SEED = 7


def section(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def build_features_with_elo(raw_matches: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Shared, sport-agnostic pipeline: live Elo first, then rolling-form features."""
    with_elo = elo.compute_elo_features(raw_matches, k=20, initial_rating=1500.0)
    return features.build_feature_matrix(with_elo, n=n)


def main() -> None:
    print("SportSight -- Multi-Sport ML Prediction Engine (synthetic-data demo)")
    print(f"Optional boosting engines detected: {models.available_engines()}")

    datasets = synth.generate_demo_datasets(seed=SEED)

    # ------------------------------------------------------------------
    # 1) Basketball: synthetic data + feature engineering
    # ------------------------------------------------------------------
    section("1. Basketball -- synthetic data + feature engineering")
    bball_raw = datasets["basketball"]
    bball_feats = build_features_with_elo(bball_raw)
    print(f"Simulated games: {len(bball_raw)}  |  usable games after rolling-form warm-up: {len(bball_feats)}")
    preview_cols = ["date", "home_team", "away_team", "home_score", "away_score",
                    "elo_diff", "net_rating_diff", "home_implied_prob"]
    print(bball_feats[preview_cols].head(3).to_string(index=False))

    # ------------------------------------------------------------------
    # 2) Basketball: chronological holdout split + train scoreline model
    # ------------------------------------------------------------------
    section("2. Basketball -- train scoreline model (two boosted-tree regressors)")
    sorted_feats = bball_feats.sort_values("date").reset_index(drop=True)
    folds = backtest.walk_forward_splits(sorted_feats, n_splits=5, min_train_fraction=0.4)
    train_pos, test_pos = folds[-1]
    train_df = sorted_feats.iloc[train_pos]
    test_df = sorted_feats.iloc[test_pos]
    print(f"Holdout split -> train: {len(train_df)} games, test: {len(test_df)} games "
          f"(chronological -- every test game is strictly after every train game)")

    bball_model = models.BasketballScorePredictor()
    bball_model.fit(train_df, train_df["home_score"], train_df["away_score"])
    print("Trained home/away regressors "
          f"({'XGBoost' if models.HAS_XGBOOST else ('LightGBM' if models.HAS_LIGHTGBM else 'sklearn GBM fallback')}).")

    # ------------------------------------------------------------------
    # 3) Graded predictions -> settlement -> ROI by grade -> contrarian check
    # ------------------------------------------------------------------
    section("3. Graded predictions, settlement & ROI by grade")
    home_pred, away_pred = bball_model.predict(test_df)
    graded = grading.build_graded_predictions(home_pred, away_pred, test_df["home_odds"], test_df["away_odds"])
    settled = grading.settle_picks(graded, test_df["home_score"], test_df["away_score"],
                                    test_df["home_odds"], test_df["away_odds"])

    overall_roi = grading.flat_stake_roi(settled["won"], settled["picked_odds"])
    print(f"All picks -> n={overall_roi['n_bets']}, win_rate={overall_roi['win_rate']:.3f}, "
          f"ROI={overall_roi['roi']:+.3%}")

    roi_table = grading.roi_by_grade(settled)
    print("\nROI by grade:")
    print(roi_table.to_string())

    contrarian_table = grading.contrarian_analysis(settled)
    print("\nContrarian check -- value underdogs vs safe favourites:")
    print(contrarian_table.to_string())

    # ------------------------------------------------------------------
    # 4) Calibration: Platt scaling vs the bespoke heuristic
    # ------------------------------------------------------------------
    section("4. Calibration -- Platt scaling vs bespoke heuristic confidence")
    train_home_pred, train_away_pred = bball_model.predict(train_df)
    train_margin = train_home_pred - train_away_pred
    train_home_win = (train_df["home_score"] > train_df["away_score"]).to_numpy().astype(int)

    platt = calibration.PlattScaler()
    platt.fit(train_margin, train_home_win)

    test_margin = home_pred - away_pred
    calibrated_home_prob = platt.transform(test_margin)

    margin_signal = calibration.implied_margin_signal(home_pred, away_pred)
    max_prob = np.maximum(graded["model_home_prob"].to_numpy(), 1 - graded["model_home_prob"].to_numpy())
    heuristic_conf = calibration.heuristic_confidence(max_prob, margin_signal)

    calib_preview = pd.DataFrame({
        "model_home_prob": graded["model_home_prob"].to_numpy(),
        "platt_calibrated_home_prob": calibrated_home_prob,
        "heuristic_confidence_0_100": heuristic_conf,
    }).head(5)
    print(calib_preview.to_string(index=False))

    # ------------------------------------------------------------------
    # 5) Heterogeneous ensemble
    # ------------------------------------------------------------------
    section("5. Heterogeneous ensemble (boosted trees + GradientBoosting + RandomForest + market)")
    ensemble = models.HeterogeneousEnsemble()
    ensemble.fit(train_df, train_home_win)
    ensemble_prob = ensemble.predict_proba(test_df, test_df["home_implied_prob"])
    actual_home_win = (test_df["home_score"] > test_df["away_score"]).to_numpy()
    ensemble_correct = (ensemble_prob >= 0.5) == actual_home_win
    print(f"Ensemble weights: {ensemble.weights.as_dict()}")
    print(f"Ensemble home-win accuracy on holdout: {ensemble_correct.mean():.3f} (n={len(ensemble_correct)})")

    # ------------------------------------------------------------------
    # 6) Soccer: Ridge scoreline model with recency-weighted training
    # ------------------------------------------------------------------
    section("6. Soccer -- Ridge (L2) scoreline model with recency-weighted training")
    soccer_raw = datasets["soccer"]
    soccer_feats = build_features_with_elo(soccer_raw)
    soccer_sorted = soccer_feats.sort_values("date").reset_index(drop=True)
    split_point = int(len(soccer_sorted) * 0.8)
    soccer_train = soccer_sorted.iloc[:split_point]
    soccer_test = soccer_sorted.iloc[split_point:]

    sample_weight = models.recency_weights(soccer_train["date"])
    soccer_model = models.SoccerGoalsPredictor()
    soccer_model.fit(soccer_train, soccer_train["home_score"], soccer_train["away_score"],
                      sample_weight=sample_weight)
    soccer_home_pred, soccer_away_pred = soccer_model.predict(soccer_test)

    print(f"Soccer holdout: {len(soccer_test)} games. Example predicted vs. actual scorelines:")
    soccer_preview = pd.DataFrame({
        "home_team": soccer_test["home_team"].to_numpy(),
        "away_team": soccer_test["away_team"].to_numpy(),
        "pred_home_goals": np.round(soccer_home_pred, 2),
        "pred_away_goals": np.round(soccer_away_pred, 2),
        "actual_home_goals": soccer_test["home_score"].to_numpy(),
        "actual_away_goals": soccer_test["away_score"].to_numpy(),
    }).head(5)
    print(soccer_preview.to_string(index=False))

    # ------------------------------------------------------------------
    # 7) Walk-forward backtest vs "back the favourite" baseline
    # ------------------------------------------------------------------
    section("7. Walk-forward backtest -- model vs back-the-favourite baseline")
    bt_results = backtest.run_walk_forward_backtest(bball_feats, n_splits=5, min_train_fraction=0.4)
    print(bt_results.to_string(index=False))
    overall = bt_results.iloc[-1]

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------
    section("SUMMARY")
    print(f"Holdout flat-stake ROI (all graded picks): {overall_roi['roi']:+.3%} "
          f"(n={overall_roi['n_bets']}, win_rate={overall_roi['win_rate']:.3f})")
    print("\nROI by grade (holdout):")
    print(roi_table.to_string())
    print("\nContrarian check (holdout):")
    print(contrarian_table.to_string())
    print(f"\nWalk-forward backtest ({int(overall['n_test'])} test games across "
          f"{len(bt_results) - 1} folds):")
    print(f"  model accuracy               : {overall['model_accuracy']:.3f}")
    print(f"  back-the-favourite baseline   : {overall['baseline_accuracy']:.3f}")
    print(f"  edge vs. baseline             : {overall['edge_vs_baseline']:+.3f}")
    print("\nHonest takeaway: on a rigorous, leak-free holdout, the model's edge over the")
    print("naive favourite baseline is typically small. Consistently beating an efficient")
    print("market is hard -- see README.md, 'Threats to validity'.")


if __name__ == "__main__":
    main()
