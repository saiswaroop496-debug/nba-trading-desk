"""Real-PBP Gate 7b Replay: validates clutch_lookup.duckdb on actual NBA Q4 <=180s possessions."""
from __future__ import annotations

import json
import math
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from nba_pred.clutch_policy import _brownian_bridge_clutch, lookup_clutch_state

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "warehouse" / "nba.duckdb"
OUT_PATH = ROOT / "reports" / "gate7b_real_replay.json"


def _simple_brownian(margin: float, clock_sec: float, sigma_per_sec: float = 0.258) -> tuple[float, float]:
    """Simple symmetric Brownian bridge matching NBA std (~13.8 pts / sqrt(2880s) ~= 0.257 pts/sqrt(s))."""
    sd = max(1e-3, sigma_per_sec * math.sqrt(max(clock_sec, 0.0)))
    p_home = 0.5 * (1.0 + math.erf(margin / (sd * math.sqrt(2.0))))
    p_ot = math.exp(-0.5 * (margin / sd) ** 2) / (sd * math.sqrt(2.0 * math.pi))
    return float(np.clip(p_home, 1e-6, 1.0 - 1e-6)), float(np.clip(p_ot, 1e-6, 1.0 - 1e-6))


def _ll(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1e-6, 1.0 - 1e-6)
    return -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))


def _clustered_bootstrap(diff: np.ndarray, game_ids: np.ndarray, n_boot: int = 2000, seed: int = 7) -> dict:
    uniq, inv = np.unique(game_ids, return_inverse=True)
    n_g = len(uniq)
    g_sum = np.bincount(inv, weights=diff, minlength=n_g)
    g_cnt = np.bincount(inv, minlength=n_g).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_g, size=(n_boot, n_g))
    boot = g_sum[idx].sum(axis=1) / np.maximum(g_cnt[idx].sum(axis=1), 1.0)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "mean_delta": float(np.mean(diff)),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_model_better": float(np.mean(boot < 0.0)),
        "beats_baseline": bool(hi < 0.0),
    }


def load_real_clutch_states(db_path: Path = DB_PATH) -> pd.DataFrame:
    con = duckdb.connect(str(db_path), read_only=True)
    try:
        df = con.execute(
            """
            WITH team_ft AS (
                SELECT team_id, season,
                       SUM(ftm) / NULLIF(SUM(fta), 0) AS ft_pct
                FROM team_game_logs
                GROUP BY 1, 2
            ),
            game_labels AS (
                SELECT g.game_id, g.season, g.home_team_id, g.away_team_id,
                       ht.pts AS home_pts, awt.pts AS away_pts,
                       CASE WHEN ht.pts > awt.pts THEN 1.0 ELSE 0.0 END AS home_win,
                       CASE WHEN ht.min > 49.0 THEN 1.0 ELSE 0.0 END AS is_ot,
                       COALESCE(hft.ft_pct, 0.78) AS home_ft_pct,
                       COALESCE(aft.ft_pct, 0.78) AS away_ft_pct
                FROM games g
                JOIN team_game_logs ht ON ht.game_id = g.game_id AND ht.team_id = g.home_team_id
                JOIN team_game_logs awt ON awt.game_id = g.game_id AND awt.team_id = g.away_team_id
                LEFT JOIN team_ft hft ON hft.team_id = g.home_team_id AND hft.season = g.season - 1
                LEFT JOIN team_ft aft ON aft.team_id = g.away_team_id AND aft.season = g.season - 1
            ),
            q4_poss AS (
                SELECT p.game_id, p.clock_start, p.offense_team_id, p.start_score_differential,
                       p.fouls_drawn,
                       gl.home_team_id, gl.away_team_id, gl.home_win, gl.is_ot,
                       gl.home_ft_pct, gl.away_ft_pct,
                       COALESCE(
                           SUM(COALESCE(p.fouls_drawn, 0)) OVER (
                               PARTITION BY p.game_id, p.offense_team_id
                               ORDER BY p.clock_start DESC
                               ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                           ), 0
                       ) AS def_prior_q4_fouls
                FROM possessions p
                JOIN game_labels gl ON gl.game_id = p.game_id
                WHERE p.period = 4
                  AND p.clock_start > 0
                  AND p.clock_start <= 180
                  AND p.offense_team_id IS NOT NULL
                  AND p.start_score_differential IS NOT NULL
            )
            SELECT game_id, clock_start,
                   CASE WHEN offense_team_id = home_team_id THEN 'home' ELSE 'away' END AS possession,
                   CASE WHEN offense_team_id = home_team_id
                        THEN start_score_differential
                        ELSE -start_score_differential END AS margin,
                   GREATEST(0, LEAST(2, 4 - CAST(def_prior_q4_fouls AS INTEGER))) AS fouls_to_give,
                   CASE
                       WHEN (CASE WHEN offense_team_id = home_team_id THEN home_ft_pct ELSE away_ft_pct END) < 0.765 THEN 0
                       WHEN (CASE WHEN offense_team_id = home_team_id THEN home_ft_pct ELSE away_ft_pct END) > 0.800 THEN 2
                       ELSE 1
                   END AS ft_bucket,
                   home_win,
                   is_ot
            FROM q4_poss
            WHERE ABS(CASE WHEN offense_team_id = home_team_id THEN start_score_differential ELSE -start_score_differential END) <= 12
            """
        ).df()
    finally:
        con.close()
    return df


def run_replay(db_path: Path = DB_PATH, val_season: int | None = None) -> dict:
    df = load_real_clutch_states(db_path)
    if val_season is not None and not df.empty:
        con = duckdb.connect(str(db_path), read_only=True)
        try:
            gseasons = dict(con.execute("SELECT game_id, season FROM games").fetchall())
        finally:
            con.close()
        df = df[df["game_id"].map(gseasons) == int(val_season)].copy()
    if df.empty:
        return {"passed": False, "reason": "no_clutch_states"}

    n = len(df)
    lk_win = np.empty(n, dtype=float)
    lk_ot = np.empty(n, dtype=float)
    br_win = np.empty(n, dtype=float)
    br_ot = np.empty(n, dtype=float)
    sb_win = np.empty(n, dtype=float)
    sb_ot = np.empty(n, dtype=float)

    for i, r in enumerate(df.itertuples()):
        lk = lookup_clutch_state(
            margin=int(r.margin),
            clock_sec=float(r.clock_start),
            possession=str(r.possession),
            fouls_to_give=int(r.fouls_to_give),
            ft_bucket=int(r.ft_bucket),
        )
        lk_win[i] = lk["p_home_win"]
        lk_ot[i] = lk["p_ot"]

        bw, bot = _brownian_bridge_clutch(float(r.margin), float(r.clock_start))
        br_win[i] = bw
        br_ot[i] = bot

        sw, sot = _simple_brownian(float(r.margin), float(r.clock_start))
        sb_win[i] = sw
        sb_ot[i] = sot

    y_win = df["home_win"].to_numpy(dtype=float)
    y_ot = df["is_ot"].to_numpy(dtype=float)
    gids = df["game_id"].to_numpy(dtype=str)

    win_ll_lk = _ll(lk_win, y_win)
    win_ll_br = _ll(br_win, y_win)
    win_ll_sb = _ll(sb_win, y_win)
    ot_ll_lk = _ll(lk_ot, y_ot)
    ot_ll_br = _ll(br_ot, y_ot)

    boot_win_vs_br = _clustered_bootstrap(win_ll_lk - win_ll_br, gids)
    boot_ot_vs_br = _clustered_bootstrap(ot_ll_lk - ot_ll_br, gids)
    boot_win_vs_sb = _clustered_bootstrap(win_ll_lk - win_ll_sb, gids)

    # Margin bucket calibration
    abs_m = np.abs(df["margin"].to_numpy(dtype=float))
    buckets = []
    for lo, hi, label in [(0, 1, "tie"), (1, 3, "1-3"), (4, 6, "4-6"), (7, 12, "7-12")]:
        if label == "tie":
            mask = abs_m == 0
        else:
            mask = (abs_m >= lo) & (abs_m <= hi)
        if not np.any(mask):
            continue
        buckets.append(
            {
                "abs_margin_bucket": label,
                "n_states": int(mask.sum()),
                "actual_ot_rate": round(float(y_ot[mask].mean()), 4),
                "lookup_ot_pred": round(float(lk_ot[mask].mean()), 4),
                "brownian_ot_pred": round(float(br_ot[mask].mean()), 4),
                "actual_home_win": round(float(y_win[mask].mean()), 4),
                "lookup_home_win": round(float(lk_win[mask].mean()), 4),
            }
        )

    n_games = int(df["game_id"].nunique())
    passed = bool(n_games >= 300 and boot_win_vs_br["beats_baseline"] and boot_ot_vs_br["beats_baseline"])
    result = {
        "n_games": n_games,
        "n_states": int(n),
        "actual_ot_rate": round(float(y_ot.mean()), 4),
        "lookup_win_logloss": round(float(win_ll_lk.mean()), 5),
        "brownian_win_logloss": round(float(win_ll_br.mean()), 5),
        "simple_brownian_win_logloss": round(float(win_ll_sb.mean()), 5),
        "lookup_ot_logloss": round(float(ot_ll_lk.mean()), 5),
        "brownian_ot_logloss": round(float(ot_ll_br.mean()), 5),
        "win_ll_vs_brownian": boot_win_vs_br,
        "ot_ll_vs_brownian": boot_ot_vs_br,
        "win_ll_vs_simple_brownian": boot_win_vs_sb,
        "margin_buckets": buckets,
        "passed": passed,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(run_replay(), indent=2))
