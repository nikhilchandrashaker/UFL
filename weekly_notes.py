"""
weekly_notes.py
================
Generates the Weekly Research Packet — the flagship deliverable. Pulls
together matchup_analysis, fantasy_trends, and story_generator into one
HTML page (and optionally a PDF) styled like an NFL media research packet.

Usage (locally, with data already cached via data_loader.py):

    python src/weekly_notes.py --season 2025 --week 18

Outputs to reports/WeekNN_SEASON.html
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import data_loader
import matchup_analysis
import fantasy_trends
import story_generator
from scoring import DEFAULT_SCORING

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

TEMPLATE_PATH = Path(__file__).resolve().parent.parent / "dashboard" / "packet_template.html"


def build_packet_data(season: int, week: int, scoring: dict = DEFAULT_SCORING) -> dict:
    """Assemble every section of the packet as plain Python data."""
    player_stats = data_loader.load_weekly_player_stats(season)
    schedules = data_loader.load_schedules(season)

    fpa = matchup_analysis.build_fantasy_points_allowed(player_stats, scoring)

    sections = {"season": season, "week": week, "matchups": {}, "leaders": {}, "nuggets": []}

    for position in matchup_analysis.FANTASY_POSITIONS:
        ranked = matchup_analysis.defense_rankings(fpa, position, season, week - 1)
        sections["matchups"][position] = {
            "best_matchups": ranked.head(5).to_dict("records"),
            "toughest_matchups": ranked.tail(5).iloc[::-1].to_dict("records"),
            "notes": [
                matchup_analysis.narrative_note(row, position, 6)
                for _, row in ranked.head(3).iterrows()
            ],
        }

    hot = fantasy_trends.hot_streaks(player_stats, season, window=4, min_avg=15.0, scoring=scoring)
    sections["leaders"]["hot_streaks"] = hot.head(10).to_dict("records")

    sections["nuggets"] = story_generator.generate_weekly_nuggets(player_stats, season, week, scoring=scoring)

    return sections


def render_html(packet: dict) -> str:
    """Render packet data into the HTML template."""
    template = TEMPLATE_PATH.read_text()

    def rows_html(records, cols):
        rows = ""
        for r in records:
            cells = "".join(f"<td>{r.get(c, '')}</td>" for c in cols)
            rows += f"<tr>{cells}</tr>"
        return rows

    matchup_blocks = ""
    for position, block in packet["matchups"].items():
        best_rows = rows_html(block["best_matchups"], ["rank", "defense", "avg_fpa", "weeks_sampled"])
        notes = "".join(f"<li>{n}</li>" for n in block["notes"])
        matchup_blocks += f"""
        <div class="matchup-block">
          <h3>{position} Matchups</h3>
          <table>
            <thead><tr><th>Rank</th><th>Defense</th><th>Avg FPA</th><th>Weeks</th></tr></thead>
            <tbody>{best_rows}</tbody>
          </table>
          <ul class="notes">{notes}</ul>
        </div>
        """

    hot_rows = rows_html(
        packet["leaders"]["hot_streaks"],
        ["player_display_name", "position", "team", "rolling_4wk_avg"],
    )

    nuggets_html = "".join(f"<li>{n}</li>" for n in packet["nuggets"]) or "<li>No qualifying nuggets this week.</li>"

    return (
        template.replace("{{SEASON}}", str(packet["season"]))
        .replace("{{WEEK}}", str(packet["week"]))
        .replace("{{MATCHUP_BLOCKS}}", matchup_blocks)
        .replace("{{HOT_STREAK_ROWS}}", hot_rows)
        .replace("{{NUGGETS}}", nuggets_html)
    )


def generate(season: int, week: int) -> Path:
    packet = build_packet_data(season, week)
    html = render_html(packet)
    out_path = REPORTS_DIR / f"Week{week:02d}_{season}.html"
    out_path.write_text(html)
    print(f"Wrote {out_path}")
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate the weekly research packet.")
    parser.add_argument("--season", type=int, default=2025)
    parser.add_argument("--week", type=int, required=True)
    args = parser.parse_args()
    generate(args.season, args.week)
