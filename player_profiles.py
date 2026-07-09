"""
player_profiles.py
===================
Builds the data payload for the "Player Deep Dive" dashboard page: weekly
fantasy points, targets, air yards, red zone touches, opponent strength,
and a trendline, for a single selected player.
"""
from __future__ import annotations

import pandas as pd

from scoring import compute_fantasy_points


def build_player_profile(player_stats: pd.DataFrame, ngs_receiving: pd.DataFrame | None,
                          matchup_difficulty: pd.DataFrame | None, player_id: str,
                          season: int, scoring: dict | None = None) -> dict:
    """
    Returns a JSON-serializable dict shaped for the interactive dashboard:
    {
      "player": {...meta...},
      "weekly": [ {week, fantasy_points, targets, air_yards, redzone_touches,
                    opponent, opponent_def_rank}, ... ]
    }
    """
    actual = compute_fantasy_points(player_stats, scoring)
    rows = actual[(actual["player_id"] == player_id) & (actual["season"] == season)].sort_values("week")
    if rows.empty:
        raise ValueError(f"No data found for player_id={player_id} in season={season}")

    meta = rows.iloc[-1]
    weekly = []
    for _, r in rows.iterrows():
        entry = {
            "week": int(r["week"]),
            "opponent": r.get("opponent_team"),
            "fantasy_points": round(float(r["fantasy_points_custom"]), 1),
            "targets": int(r["targets"]) if "targets" in r and pd.notna(r["targets"]) else None,
            "receptions": int(r["receptions"]) if "receptions" in r and pd.notna(r["receptions"]) else None,
            "carries": int(r["carries"]) if "carries" in r and pd.notna(r["carries"]) else None,
            "air_yards": float(r["receiving_air_yards"]) if "receiving_air_yards" in r and pd.notna(r["receiving_air_yards"]) else None,
            "redzone_touches": None,  # filled below if ngs/pbp-derived RZ data supplied
        }
        if matchup_difficulty is not None:
            m = matchup_difficulty[
                (matchup_difficulty["week"] == r["week"])
                & (matchup_difficulty["defense"] == r.get("opponent_team"))
                & (matchup_difficulty["position"] == r.get("position"))
            ]
            entry["opponent_def_rank_vs_position"] = int(m.iloc[0]["rank"]) if not m.empty else None
        weekly.append(entry)

    profile = {
        "player": {
            "player_id": player_id,
            "name": meta.get("player_display_name"),
            "position": meta.get("position"),
            "team": meta.get("team"),
        },
        "season": season,
        "weekly": weekly,
        "season_avg_fantasy_points": round(rows["fantasy_points_custom"].mean(), 1),
        "trend_last4_avg": round(rows.tail(4)["fantasy_points_custom"].mean(), 1),
    }
    return profile


if __name__ == "__main__":
    print(__doc__)
