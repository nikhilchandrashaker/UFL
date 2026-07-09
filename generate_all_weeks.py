"""
generate_all_weeks.py
======================
Runs weekly_notes.generate() for every week of a season, producing the
full set of Weekly Research Packets in one command.

Requires data already cached locally (run data_loader.py first — needs
internet access to pull the real nflverse dataset):

    python src/data_loader.py --season 2025
    python src/generate_all_weeks.py --season 2025

Regular season is weeks 1-18 (17 games/team, week 18 is the last).
Use --start / --end to generate a subset (e.g. --start 15 --end 18 for
the fantasy playoffs stretch run).
"""
from __future__ import annotations

import argparse

import weekly_notes


def generate_all(season: int, start: int = 1, end: int = 18) -> list:
    """
    Generate one packet per week in [start, end]. Weeks need at least
    `trailing_weeks` (default 6, see matchup_analysis) of prior data to
    produce meaningful matchup rankings — early weeks (1-5) will still
    generate but with a smaller sample window, which is expected and
    handled automatically since defense_rankings() clamps to week 1.
    """
    outputs = []
    for week in range(start, end + 1):
        try:
            path = weekly_notes.generate(season, week)
            outputs.append(path)
        except Exception as exc:  # noqa: BLE001 - keep going across weeks
            print(f"Week {week}: FAILED — {exc}")
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate weekly research packets for a full season.")
    parser.add_argument("--season", type=int, default=2025)
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=18)
    args = parser.parse_args()

    results = generate_all(args.season, args.start, args.end)
    print(f"\nGenerated {len(results)} packets in reports/")
