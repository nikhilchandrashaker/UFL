"""
fantasy_trends.py
==================
Answers:
- "Which RBs consistently outperform expected fantasy points?"
- "Which players are matchup-proof?"
- Hidden trends: home/away splits, post-bye performance, weather sensitivity.

Relies on ff_opportunity (expected fantasy points model) joined to actual
weekly fantasy points from scoring.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from scoring import compute_fantasy_points, rolling_average


def overperformance_report(player_stats: pd.DataFrame, ff_opportunity: pd.DataFrame,
                            season: int, min_weeks: int = 6, scoring: dict | None = None) -> pd.DataFrame:
    """
    Join actual fantasy points to expected fantasy points (xFP) and rank
    players by average points-over-expectation (POE). Positive POE = the
    player is consistently outproducing their opportunity/efficiency
    profile (good scouting signal: talent, scheme fit, or usage nflverse's
    opportunity model doesn't fully capture, e.g. broken tackles, TD
    conversion rate above baseline).
    """
    actual = compute_fantasy_points(player_stats, scoring)
    actual = actual[actual["season"] == season]

    xfp = ff_opportunity[ff_opportunity["season"] == season]
    # ff_opportunity is keyed by player/week; column is typically 'total_fantasy_points_exp'
    xfp_col = "total_fantasy_points_exp" if "total_fantasy_points_exp" in xfp.columns else None
    if xfp_col is None:
        raise ValueError(
            "Expected column not found in ff_opportunity data — check "
            "nflreadpy.load_ff_opportunity() output columns, the schema "
            "may have changed."
        )

    merged = actual.merge(
        xfp[["player_id", "week", xfp_col]],
        on=["player_id", "week"],
        how="inner",
    )
    merged["points_over_expected"] = merged["fantasy_points_custom"] - merged[xfp_col]

    report = (
        merged.groupby(["player_id", "player_display_name", "position"], as_index=False)
        .agg(
            games=("week", "count"),
            avg_actual=("fantasy_points_custom", "mean"),
            avg_expected=(xfp_col, "mean"),
            avg_poe=("points_over_expected", "mean"),
        )
    )
    report = report[report["games"] >= min_weeks].sort_values("avg_poe", ascending=False)
    return report.reset_index(drop=True)


def matchup_proof_players(player_stats: pd.DataFrame, matchup_difficulty: pd.DataFrame,
                           season: int, min_weeks: int = 8, scoring: dict | None = None) -> pd.DataFrame:
    """
    'Matchup-proof' = low week-to-week variance in fantasy output
    *relative to* how tough their weekly matchups were. Computes the
    correlation between a player's weekly points and their opponent's
    defensive rank against that position — near-zero or positive
    correlation with low variance means matchups don't move the needle.

    matchup_difficulty must provide, per (season, week, opponent_team,
    position): a defense_rank_vs_position column, e.g. output of
    matchup_analysis.defense_rankings() applied week-by-week.
    """
    actual = compute_fantasy_points(player_stats, scoring)
    actual = actual[actual["season"] == season]

    merged = actual.merge(
        matchup_difficulty,
        left_on=["week", "opponent_team", "position"],
        right_on=["week", "defense", "position"],
        how="inner",
    )

    def _summarize(g: pd.DataFrame) -> pd.Series:
        cv = g["fantasy_points_custom"].std() / max(g["fantasy_points_custom"].mean(), 0.1)
        corr = g["fantasy_points_custom"].corr(g["defense_rank_vs_position"]) if len(g) > 2 else np.nan
        return pd.Series({
            "games": len(g),
            "avg_points": g["fantasy_points_custom"].mean(),
            "coefficient_of_variation": cv,
            "corr_with_matchup_difficulty": corr,
        })

    summary = (
        merged.groupby(["player_id", "player_display_name", "position"])
        .apply(_summarize)
        .reset_index()
    )
    summary = summary[summary["games"] >= min_weeks]
    # Matchup-proof: low variance AND weak correlation with matchup quality
    summary["matchup_proof_score"] = (
        summary["avg_points"] / (1 + summary["coefficient_of_variation"].abs())
        - summary["corr_with_matchup_difficulty"].abs() * 5
    )
    return summary.sort_values("matchup_proof_score", ascending=False).reset_index(drop=True)


def hot_streaks(player_stats: pd.DataFrame, season: int, window: int = 4,
                 min_avg: float = 15.0, scoring: dict | None = None) -> pd.DataFrame:
    """Players whose trailing N-week rolling average is currently >= min_avg."""
    actual = compute_fantasy_points(player_stats, scoring)
    actual = actual[actual["season"] == season]
    rolled = rolling_average(actual, window=window)

    latest_week = rolled.groupby("player_id")["week"].transform("max")
    current = rolled[rolled["week"] == latest_week]
    hot = current[current[f"rolling_{window}wk_avg"] >= min_avg]
    return hot.sort_values(f"rolling_{window}wk_avg", ascending=False)[
        ["player_id", "player_display_name", "position", "team", "week", f"rolling_{window}wk_avg"]
    ].reset_index(drop=True)


def post_bye_performance(player_stats: pd.DataFrame, schedules: pd.DataFrame, season: int,
                          scoring: dict | None = None) -> pd.DataFrame:
    """
    Average fantasy points in the first game back from a bye vs. season
    average, per player. Needs each team's bye week derived from the
    schedule (a team's bye = the week number missing from their game log).
    """
    actual = compute_fantasy_points(player_stats, scoring)
    actual = actual[actual["season"] == season]

    team_weeks = schedules[schedules["season"] == season]
    all_weeks = set(team_weeks["week"].unique())

    bye_weeks = {}
    for team in pd.concat([team_weeks["home_team"], team_weeks["away_team"]]).unique():
        played = set(team_weeks[(team_weeks["home_team"] == team) | (team_weeks["away_team"] == team)]["week"])
        missing = all_weeks - played
        if missing:
            bye_weeks[team] = min(missing)

    actual["is_first_game_post_bye"] = actual.apply(
        lambda r: bye_weeks.get(r["team"]) is not None and r["week"] == bye_weeks.get(r["team"]) + 1,
        axis=1,
    )

    season_avg = actual.groupby("player_id")["fantasy_points_custom"].mean().rename("season_avg")
    post_bye_avg = (
        actual[actual["is_first_game_post_bye"]]
        .groupby(["player_id", "player_display_name", "position"])["fantasy_points_custom"]
        .mean()
        .rename("post_bye_avg")
        .reset_index()
    )
    out = post_bye_avg.merge(season_avg, on="player_id")
    out["pct_lift_post_bye"] = (out["post_bye_avg"] - out["season_avg"]) / out["season_avg"] * 100
    return out.sort_values("pct_lift_post_bye", ascending=False).reset_index(drop=True)
