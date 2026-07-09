"""
story_generator.py
===================
Turns statistical patterns into the "nugget" sentences NFL research/content
teams write, e.g.:

  "Since Week 8, James Cook has averaged 19.7 fantasy points despite only
   averaging 14 carries."

  "Drake London has seen double-digit targets in four straight games while
   his air-yard share has increased by 18%."

This is template-driven, not an LLM call — it detects specific statistical
patterns (streaks, efficiency divergence, target-share trends) and fills
sentence templates. Deterministic and cite-able, which matters for research
credibility.
"""
from __future__ import annotations

import pandas as pd

from scoring import compute_fantasy_points


def _team_target_share(df: pd.DataFrame) -> pd.DataFrame:
    """Add target_share = player targets / team total targets that week."""
    out = df.copy()
    team_week_targets = out.groupby(["season", "week", "team"])["targets"].transform("sum")
    out["target_share"] = out["targets"] / team_week_targets.replace(0, pd.NA)
    return out


def efficient_low_volume_nugget(player_stats: pd.DataFrame, season: int, since_week: int,
                                 min_avg_points: float = 15.0, max_avg_touches: float = 16.0,
                                 scoring: dict | None = None) -> list[str]:
    """
    Pattern: high fantasy output despite modest volume (carries/targets) —
    an efficiency story, e.g. the James Cook example above.
    """
    actual = compute_fantasy_points(player_stats, scoring)
    window = actual[(actual["season"] == season) & (actual["week"] >= since_week)]

    touches_col = None
    for candidate in ("carries", "rushing_attempts"):
        if candidate in window.columns:
            touches_col = candidate
            break
    if touches_col is None:
        return []

    grouped = window.groupby(["player_id", "player_display_name", "position"], as_index=False).agg(
        games=("week", "count"),
        avg_points=("fantasy_points_custom", "mean"),
        avg_touches=(touches_col, "mean"),
    )
    hits = grouped[
        (grouped["avg_points"] >= min_avg_points)
        & (grouped["avg_touches"] <= max_avg_touches)
        & (grouped["games"] >= 3)
    ]

    notes = []
    for _, r in hits.iterrows():
        notes.append(
            f"Since Week {since_week}, {r['player_display_name']} has averaged "
            f"{r['avg_points']:.1f} fantasy points despite only averaging "
            f"{r['avg_touches']:.0f} {touches_col.replace('_', ' ')}."
        )
    return notes


def rising_target_share_nugget(player_stats: pd.DataFrame, season: int, streak_weeks: int = 4,
                                min_targets: int = 10) -> list[str]:
    """
    Pattern: a receiver has hit a target-volume threshold for N straight
    weeks AND their target share has been trending up, e.g. the Drake
    London example above.
    """
    df = _team_target_share(player_stats)
    df = df[(df["season"] == season) & (df["position"].isin(["WR", "TE"]))].sort_values(["player_id", "week"])

    notes = []
    for player_id, g in df.groupby("player_id"):
        g = g.reset_index(drop=True)
        if len(g) < streak_weeks:
            continue
        tail = g.tail(streak_weeks)
        if (tail["targets"] >= min_targets).all():
            share_start = g["target_share"].iloc[-streak_weeks]
            share_end = g["target_share"].iloc[-1]
            if pd.notna(share_start) and pd.notna(share_end) and share_start > 0:
                pct_change = (share_end - share_start) / share_start * 100
                if pct_change > 5:  # meaningful upward trend
                    name = tail["player_display_name"].iloc[-1]
                    notes.append(
                        f"{name} has seen double-digit targets in {streak_weeks} straight games "
                        f"while their air-yard/target share has increased by {pct_change:.0f}%."
                    )
    return notes


def generate_weekly_nuggets(player_stats: pd.DataFrame, season: int, through_week: int,
                             scoring: dict | None = None) -> list[str]:
    """Run all nugget detectors and return a combined, dedup'd list."""
    since = max(1, through_week - 5)
    nuggets = []
    nuggets += efficient_low_volume_nugget(player_stats, season, since, scoring=scoring)
    nuggets += rising_target_share_nugget(player_stats, season)
    return list(dict.fromkeys(nuggets))  # preserve order, drop exact dupes


if __name__ == "__main__":
    print(__doc__)
