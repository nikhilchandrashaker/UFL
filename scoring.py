"""
scoring.py
==========
Configurable fantasy scoring engine. nflverse's `load_player_stats()`
already ships pre-computed fantasy_points / fantasy_points_ppr columns,
but most research questions need a *custom* scoring format (your league's
actual rules) plus positional context, so this module recomputes from raw
counting stats and lets you swap the ruleset.
"""
from __future__ import annotations

import pandas as pd

# Default ruleset: half-PPR, standard 6pt passing TD, -2 per INT/fumble lost.
DEFAULT_SCORING = {
    "passing_yards": 0.04,       # 1 pt / 25 yds
    "passing_tds": 4.0,
    "interceptions": -2.0,
    "rushing_yards": 0.1,        # 1 pt / 10 yds
    "rushing_tds": 6.0,
    "receiving_yards": 0.1,
    "receiving_tds": 6.0,
    "receptions": 0.5,           # half-PPR
    "fumbles_lost": -2.0,
    "two_point_conversions": 2.0,
}

PPR_SCORING = {**DEFAULT_SCORING, "receptions": 1.0}
STANDARD_SCORING = {**DEFAULT_SCORING, "receptions": 0.0}


def compute_fantasy_points(df: pd.DataFrame, scoring: dict | None = None) -> pd.DataFrame:
    """
    Add a `fantasy_points_custom` column to a weekly player-stats dataframe
    (as returned by data_loader.load_weekly_player_stats) using the given
    scoring dict. Missing stat columns are treated as 0.
    """
    scoring = scoring or DEFAULT_SCORING
    out = df.copy()
    points = pd.Series(0.0, index=out.index)

    for stat, weight in scoring.items():
        if stat in out.columns:
            points = points + out[stat].fillna(0) * weight

    out["fantasy_points_custom"] = points
    return out


def weekly_rank_by_position(df: pd.DataFrame, points_col: str = "fantasy_points_custom") -> pd.DataFrame:
    """Rank players within their position for each week (1 = best)."""
    out = df.copy()
    out["position_rank_week"] = (
        out.groupby(["season", "week", "position"])[points_col]
        .rank(ascending=False, method="min")
    )
    return out


def rolling_average(df: pd.DataFrame, points_col: str = "fantasy_points_custom", window: int = 4) -> pd.DataFrame:
    """
    Add a trailing N-week rolling average of fantasy points per player,
    sorted by week. Used for 'hot/cold' trend detection.
    """
    out = df.sort_values(["player_id", "season", "week"]).copy()
    out[f"rolling_{window}wk_avg"] = (
        out.groupby("player_id")[points_col]
        .transform(lambda s: s.rolling(window, min_periods=1).mean())
    )
    return out
