"""
data_loader.py
================
Single source of truth for pulling nflverse data into this project.

nflverse (https://github.com/nflverse) is the gold-standard public NFL
dataset: every play since 1999, weekly player stats, rosters, schedules,
injuries, snap counts, and Next Gen Stats. This module wraps `nflreadpy`
(the actively-maintained Python port of R's nflreadr) so every other
script in `src/` reads data the same way and caches it to `data/raw/`.

Run this file locally (it needs internet access):

    pip install nflreadpy pandas pyarrow --break-system-packages
    python src/data_loader.py --season 2025

which will populate data/raw/ with parquet files for the season.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


def _cache_path(name: str, season: int) -> Path:
    return RAW_DIR / f"{name}_{season}.parquet"


def _load_or_cache(name: str, season: int, loader_fn):
    """Load from local cache if present, else pull fresh and cache it."""
    path = _cache_path(name, season)
    if path.exists():
        return pd.read_parquet(path)
    df = loader_fn()
    df.to_parquet(path, index=False)
    return df


def load_weekly_player_stats(season: int) -> pd.DataFrame:
    """
    Week-level player stats: passing/rushing/receiving volume + efficiency,
    fantasy points (standard/half-PPR/PPR pre-computed), targets, air yards,
    red zone opportunity share where available.
    Docs: https://nflreadr.nflverse.com/articles/dictionary_player_stats.html
    """
    import nflreadpy as nfl

    def _pull():
        return nfl.load_player_stats(seasons=[season]).to_pandas()

    return _load_or_cache("player_stats_week", season, _pull)


def load_schedules(season: int) -> pd.DataFrame:
    """Game-level schedule/results: teams, scores, week, roof, surface, weather."""
    import nflreadpy as nfl

    def _pull():
        return nfl.load_schedules(seasons=[season]).to_pandas()

    return _load_or_cache("schedules", season, _pull)


def load_pbp(season: int) -> pd.DataFrame:
    """
    Full play-by-play with EPA, success rate, air yards, win probability.
    Large (~50-80MB/season) — only load if you need play-level granularity
    (e.g. defense-vs-position models, coordinator tendency analysis).
    """
    import nflreadpy as nfl

    def _pull():
        return nfl.load_pbp(seasons=[season]).to_pandas()

    return _load_or_cache("pbp", season, _pull)


def load_rosters_weekly(season: int) -> pd.DataFrame:
    """Week-by-week rosters — used to resolve player -> team -> position by week."""
    import nflreadpy as nfl

    def _pull():
        return nfl.load_rosters_weekly(seasons=[season]).to_pandas()

    return _load_or_cache("rosters_weekly", season, _pull)


def load_injuries(season: int) -> pd.DataFrame:
    """Weekly injury reports (practice status, game status, injury type)."""
    import nflreadpy as nfl

    def _pull():
        return nfl.load_injuries(seasons=[season]).to_pandas()

    return _load_or_cache("injuries", season, _pull)


def load_snap_counts(season: int) -> pd.DataFrame:
    """Game-level snap counts / snap share by player, via PFR."""
    import nflreadpy as nfl

    def _pull():
        return nfl.load_snap_counts(seasons=[season]).to_pandas()

    return _load_or_cache("snap_counts", season, _pull)


def load_nextgen_stats(season: int, stat_type: str = "receiving") -> pd.DataFrame:
    """NGS weekly player stats. stat_type in {'passing','rushing','receiving'}."""
    import nflreadpy as nfl

    def _pull():
        return nfl.load_nextgen_stats(seasons=[season], stat_type=stat_type).to_pandas()

    return _load_or_cache(f"ngs_{stat_type}", season, _pull)


def load_ff_opportunity(season: int) -> pd.DataFrame:
    """
    Expected fantasy points (xFP) from the ffopportunity model — this is what
    lets us compute 'over/under-performing expectation', the core of the
    'which RBs beat expected fantasy points' question.
    """
    import nflreadpy as nfl

    def _pull():
        return nfl.load_ff_opportunity(seasons=[season]).to_pandas()

    return _load_or_cache("ff_opportunity", season, _pull)


ALL_LOADERS = {
    "player_stats": load_weekly_player_stats,
    "schedules": load_schedules,
    "pbp": load_pbp,
    "rosters_weekly": load_rosters_weekly,
    "injuries": load_injuries,
    "snap_counts": load_snap_counts,
    "ff_opportunity": load_ff_opportunity,
}


def load_all(season: int, skip_pbp: bool = False) -> dict[str, pd.DataFrame]:
    """Convenience: pull every dataset this project uses for one season."""
    out = {}
    for name, fn in ALL_LOADERS.items():
        if skip_pbp and name == "pbp":
            continue
        print(f"Loading {name} for {season}...")
        out[name] = fn(season)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pull and cache nflverse data.")
    parser.add_argument("--season", type=int, default=2025)
    parser.add_argument("--skip-pbp", action="store_true", help="Skip full play-by-play (large)")
    args = parser.parse_args()

    data = load_all(args.season, skip_pbp=args.skip_pbp)
    for name, df in data.items():
        print(f"{name}: {len(df):,} rows -> data/raw/{name}_{args.season}.parquet")
