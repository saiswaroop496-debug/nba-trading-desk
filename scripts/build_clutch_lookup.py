r"""Build and persist the precomputed Q4 clutch policy DuckDB lookup table.

Usage:
    .\.venv\Scripts\python.exe scripts/build_clutch_lookup.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
for p in (str(REPO_ROOT), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from nba_pred.clutch_policy import (  # noqa: E402
    DEFAULT_CLUTCH_DB_PATH,
    TABLE_NAME,
    build_clutch_lookup_df,
    eval_clutch_replay_vs_brownian,
    lookup_clutch_state,
    save_clutch_lookup,
)


def main() -> None:
    t0 = time.perf_counter()
    n_sims = 600
    print(f"Building {TABLE_NAME} (n_sims_per_state={n_sims}) ...")
    df = build_clutch_lookup_df(n_sims_per_state=n_sims, seed=42)
    out_path = save_clutch_lookup(df, DEFAULT_CLUTCH_DB_PATH)
    build_sec = time.perf_counter() - t0
    print(f"Saved {len(df):,} rows to {out_path} in {build_sec:.2f}s")

    # Key asymmetry check: clock=8s, margin=-3 vs +3 WITH home ball (bonus, avg FT%)
    trail3 = lookup_clutch_state(margin=-3, clock_sec=8, possession="home", fouls_to_give=0, ft_bucket=1)
    lead3 = lookup_clutch_state(margin=3, clock_sec=8, possession="home", fouls_to_give=0, ft_bucket=1)
    print(f"Trail 3 WITH ball @ 8s: {trail3}")
    print(f"Lead  3 WITH ball @ 8s: {lead3}")

    # Gate 7b benchmark vs symmetric Brownian bridge
    g7b = eval_clutch_replay_vs_brownian(n_states=200, seed=42, n_eval_sims=400, db_path=out_path)
    print("Gate 7b (lookup vs Brownian):")
    print(json.dumps(g7b, indent=2))
    if not g7b["passed"]:
        raise SystemExit("Gate 7b FAILED: clutch lookup did not strictly beat Brownian on all metrics.")


if __name__ == "__main__":
    main()
