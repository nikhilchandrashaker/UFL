"""
season_summary.py
==================
Generates the season-long "Hidden Trends" report — the cross-week analysis
that doesn't belong in any single Weekly Research Packet:

  - Which RBs/WRs beat expected fantasy points (xFP) all season?
  - Which players are matchup-proof?
  - Post-bye-week performance lifts/drops.
  - Season-long fantasy points allowed by defense, by position.

Run after data_loader.py has cached the season:

    python src/season_summary.py --season 2025
"""
from __future__ import annotations

import argparse
from pathlib import Path

import data_loader
import fantasy_trends
import matchup_analysis
from scoring import DEFAULT_SCORING

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"


def build_season_summary(season: int, scoring: dict = DEFAULT_SCORING) -> dict:
    player_stats = data_loader.load_weekly_player_stats(season)
    schedules = data_loader.load_schedules(season)

    summary = {}

    # Season-long fantasy points allowed by defense/position
    fpa = matchup_analysis.build_fantasy_points_allowed(player_stats, scoring)
    fpa.to_parquet(PROCESSED_DIR / f"fantasy_points_allowed_{season}.parquet", index=False)
    summary["fantasy_points_allowed"] = fpa

    for position in matchup_analysis.FANTASY_POSITIONS:
        ranked = matchup_analysis.defense_rankings(fpa, position, season, through_week=18, trailing_weeks=18)
        summary[f"season_defense_rank_{position}"] = ranked

    # Expected-points over/under-performance (needs ff_opportunity data)
    try:
        ff_opp = data_loader.load_ff_opportunity(season)
        summary["overperformance"] = fantasy_trends.overperformance_report(
            player_stats, ff_opp, season, min_weeks=6, scoring=scoring
        )
    except Exception as exc:  # noqa: BLE001
        print(f"Skipping overperformance report: {exc}")

    # Post-bye performance
    summary["post_bye"] = fantasy_trends.post_bye_performance(player_stats, schedules, season, scoring=scoring)

    for name, df in summary.items():
        if hasattr(df, "to_parquet"):
            df.to_parquet(PROCESSED_DIR / f"{name}_{season}.parquet", index=False)

    return summary


def print_hidden_trends(summary: dict, top_n: int = 5) -> None:
    """Print narrative-style hidden trends to stdout — copy/paste into a report."""
    if "overperformance" in summary:
        print("\n=== Points-over-expected leaders (min 6 games) ===")
        for _, r in summary["overperformance"].head(top_n).iterrows():
            print(f"  {r['player_display_name']} ({r['position']}): "
                  f"+{r['avg_poe']:.1f} pts/game over expected across {r['games']} games")

    print("\n=== Post-bye-week performance swings ===")
    pb = summary["post_bye"].dropna(subset=["pct_lift_post_bye"])
    for _, r in pb.head(top_n).iterrows():
        direction = "more" if r["pct_lift_post_bye"] > 0 else "fewer"
        print(f"  {r['player_display_name']} ({r['position']}): "
              f"{abs(r['pct_lift_post_bye']):.0f}% {direction} fantasy points in first game back from bye "
              f"({r['post_bye_avg']:.1f} vs {r['season_avg']:.1f} season avg)")

    for position in matchup_analysis.FANTASY_POSITIONS:
        key = f"season_defense_rank_{position}"
        if key in summary:
            top = summary[key].iloc[0]
            print(f"\n{top['defense']} allowed the most fantasy points to {position}s "
                  f"all season ({top['avg_fpa']:.1f} pts/game).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate the season-long hidden trends summary.")
    parser.add_argument("--season", type=int, default=2025)
    args = parser.parse_args()

    result = build_season_summary(args.season)
    print_hidden_trends(result)
    print(f"\nProcessed tables written to data/processed/*_{args.season}.parquet")
