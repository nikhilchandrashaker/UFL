"""
matchup_analysis.py
====================
Answers: "Which defenses are secretly boosting/suppressing fantasy
production at a given position?"

Builds a Fantasy Points Allowed (FPA) table: for each defense, each
position, each week -> total fantasy points given up. Then ranks
defenses over a trailing window (e.g. last 6 weeks) to produce matchup
recommendations ("Best RB matchups this week", "Worst QB matchups").
"""
from __future__ import annotations

import pandas as pd

from scoring import compute_fantasy_points

FANTASY_POSITIONS = ["QB", "RB", "WR", "TE"]


def build_fantasy_points_allowed(player_stats: pd.DataFrame, scoring: dict | None = None) -> pd.DataFrame:
    """
    player_stats: weekly player-level stats (from data_loader.load_weekly_player_stats),
    must include opponent_team, position, week, season.

    Returns a long table: season, week, defense (opponent_team), position,
    fantasy_points_allowed (sum across all players of that position who
    played that defense that week).
    """
    df = compute_fantasy_points(player_stats, scoring)
    df = df[df["position"].isin(FANTASY_POSITIONS)]

    fpa = (
        df.groupby(["season", "week", "opponent_team", "position"], as_index=False)
        .agg(fantasy_points_allowed=("fantasy_points_custom", "sum"))
        .rename(columns={"opponent_team": "defense"})
    )
    return fpa


def defense_rankings(fpa: pd.DataFrame, position: str, season: int, through_week: int, trailing_weeks: int = 6) -> pd.DataFrame:
    """
    Rank all 32 defenses by average fantasy points allowed to `position`
    over the trailing `trailing_weeks` weeks ending at `through_week`.
    Rank 1 = allows the MOST points (worst matchup to avoid facing / best
    matchup for the offense's players).
    """
    lo = max(1, through_week - trailing_weeks + 1)
    window = fpa[
        (fpa["season"] == season)
        & (fpa["position"] == position)
        & (fpa["week"] >= lo)
        & (fpa["week"] <= through_week)
    ]

    ranked = (
        window.groupby("defense", as_index=False)
        .agg(
            avg_fpa=("fantasy_points_allowed", "mean"),
            weeks_sampled=("fantasy_points_allowed", "count"),
        )
        .sort_values("avg_fpa", ascending=False)
        .reset_index(drop=True)
    )
    ranked.insert(0, "rank", ranked.index + 1)
    return ranked


def best_matchups_this_week(fpa: pd.DataFrame, schedules: pd.DataFrame, position: str,
                             season: int, week: int, trailing_weeks: int = 6) -> pd.DataFrame:
    """
    Cross-reference this week's schedule with defense_rankings to surface
    the best (and worst) matchups for `position` in `week`.
    """
    ranked = defense_rankings(fpa, position, season, week - 1, trailing_weeks)

    games = schedules[(schedules["season"] == season) & (schedules["week"] == week)]
    matchups = []
    for _, g in games.iterrows():
        for offense, defense in [(g["home_team"], g["away_team"]), (g["away_team"], g["home_team"])]:
            row = ranked[ranked["defense"] == defense]
            if not row.empty:
                matchups.append({
                    "offense": offense,
                    "opponent_defense": defense,
                    "defense_rank_vs_position": int(row.iloc[0]["rank"]),
                    "avg_fantasy_points_allowed": round(float(row.iloc[0]["avg_fpa"]), 1),
                })
    out = pd.DataFrame(matchups).sort_values("defense_rank_vs_position")
    return out


def narrative_note(row: pd.Series, position: str, trailing_weeks: int) -> str:
    """Turn one ranked-defense row into an NFL-researcher-style sentence."""
    ordinal = {1: "the most", 2: "the second-most", 3: "the third-most"}.get(
        int(row["rank"]), f"the {int(row['rank'])}th-most"
    )
    return (
        f"The {row['defense']} have allowed {ordinal} fantasy points to "
        f"{position}s over the past {trailing_weeks} weeks "
        f"({row['avg_fpa']:.1f} pts/game)."
    )


if __name__ == "__main__":
    print(__doc__)
    print("Import build_fantasy_points_allowed(), defense_rankings(), "
          "and best_matchups_this_week() into a notebook or weekly_notes.py.")
