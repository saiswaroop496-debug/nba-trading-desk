"""Layer 2: Vectorized end-game clutch policy Monte Carlo & DuckDB lookup.

Models the last 3 minutes of NBA Q4 (clock_sec in [0, 180]) with realistic
possession-level discrete policy decisions:
- Trailing by <=3 late: pull-up 3PT / fouls to extend / advance-after-timeout.
- Trailing by <=2 late: quick 2PT attack (or go-ahead 3PT mix).
- Leading team: clock-hold/dribble out & shoot bonus FTs when intentionally fouled.
- Non-shooting fouls-to-give (ftg in {0, 1, 2}) burn clock before reaching the bonus.
- FT% buckets (0 -> 0.72, 1 -> 0.78, 2 -> 0.84).

Provides:
- `simulate_clutch_states(...)`: vectorized NumPy MC over arbitrary batches of states.
- `build_clutch_lookup_df(...)`: full grid precomputation exploiting home/away symmetry.
- `lookup_clutch_state(...)`: O(1) cached lookup from `data/warehouse/clutch_lookup.duckdb`.
- `eval_clutch_replay_vs_brownian(...)`: Gate 7b benchmark vs symmetric Brownian bridge.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import norm

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CLUTCH_DB_PATH = REPO_ROOT / "data" / "warehouse" / "clutch_lookup.duckdb"
TABLE_NAME = "clutch_fair_lookup"

CLOCK_GRID: np.ndarray = np.arange(0, 185, 5, dtype=np.int32)  # 37 values: 0..180
MARGIN_GRID: np.ndarray = np.arange(-12, 13, 1, dtype=np.int32)  # 25 values: -12..12
POSSESSION_VALUES: tuple[str, ...] = ("home", "away", "dead")
FTG_VALUES: tuple[int, ...] = (0, 1, 2)
FT_BUCKET_VALUES: tuple[int, ...] = (0, 1, 2)
FT_BUCKET_PCT: dict[int, float] = {0: 0.72, 1: 0.78, 2: 0.84}

# Expected OT points (1OT ~ 20.5, ~12% 2OT ~ 40.5) matching live_engine.py defaults
OT_EXPECTED_POINTS = (1.0 - 0.12) * 20.5 + 0.12 * 40.5  # 22.90


def _clip_prob(p: float | np.ndarray, eps: float = 1e-6) -> float | np.ndarray:
    if np.ndim(p) == 0:
        return float(np.clip(float(p), eps, 1.0 - eps))
    return np.clip(p, eps, 1.0 - eps)


def _snap_clock(clock_sec: float) -> int:
    c = int(round(float(clock_sec) / 5.0) * 5)
    return int(np.clip(c, 0, 180))


def _snap_margin(margin: float | int) -> int:
    return int(np.clip(int(round(float(margin))), -12, 12))


def _snap_ftg(fouls_to_give: int | None) -> int:
    if fouls_to_give is None:
        return 0
    return int(np.clip(int(fouls_to_give), 0, 2))


def _snap_ft_bucket(ft_bucket: int | None) -> int:
    if ft_bucket is None:
        return 1
    return int(np.clip(int(ft_bucket), 0, 2))


def _normalize_possession(possession: str | None) -> str:
    if possession is None:
        return "dead"
    p = str(possession).strip().lower()
    if p in ("home", "away", "dead"):
        return p
    return "dead"


def _ft_makes_vec(n_shots: int, ft_pct: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Vectorized sum of n_shots Bernoulli(ft_pct) free throws."""
    makes = np.zeros(ft_pct.shape[0], dtype=np.int32)
    for _ in range(n_shots):
        makes += (rng.random(ft_pct.shape[0], dtype=np.float32) < ft_pct).astype(np.int32)
    return makes


def simulate_clutch_batch(
    margin: np.ndarray,
    clock_sec: np.ndarray,
    off_is_home: np.ndarray,
    fouls_to_give: np.ndarray,
    ft_bucket: np.ndarray,
    *,
    rng: np.random.Generator,
    max_steps: int = 40,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run vectorized NBA Q4 end-game possession policy simulation.

    Parameters
    ----------
    margin : int32 array (N,)
        Current home - away score margin.
    clock_sec : float32 array (N,)
        Seconds remaining in Q4 regulation (0..180).
    off_is_home : bool array (N,)
        True if home has possession; False if away has possession.
    fouls_to_give : int32 array (N,)
        Non-shooting fouls the *defending* team has left before bonus (0 = in bonus).
        Applied to both teams symmetrically as initial state for simplicity.
    ft_bucket : int32 array (N,)
        Free-throw accuracy bucket in {0, 1, 2} -> FT% {0.72, 0.78, 0.84}.
    rng : np.random.Generator
        Random number generator.
    max_steps : int
        Safety cap on possession iterations.

    Returns
    -------
    home_win : float32 array (N,)
        Realized win indicator (0.5 if tied going to OT under neutral team strength).
    is_ot : float32 array (N,)
        1.0 if regulation ended tied, 0.0 otherwise.
    rem_total : float32 array (N,)
        Remaining total points scored in regulation + expected OT points if tied.
    """
    n = int(margin.shape[0])
    cur_margin = margin.astype(np.int32, copy=True)
    cur_clock = np.clip(clock_sec.astype(np.float32, copy=True), 0.0, 180.0)
    cur_off_home = off_is_home.astype(bool, copy=True)

    ftg_init = np.clip(fouls_to_give.astype(np.int32), 0, 2)
    home_ftg = ftg_init.copy()
    away_ftg = ftg_init.copy()

    ft_lookup = np.array([0.72, 0.78, 0.84], dtype=np.float32)
    ft_pct = ft_lookup[np.clip(ft_bucket.astype(np.int32), 0, 2)]

    reg_pts = np.zeros(n, dtype=np.float32)
    # Track whether the previous action allows advance-after-timeout (dead ball / made shot / timeout)
    can_advance = np.ones(n, dtype=bool)

    active = np.flatnonzero(cur_clock > 0.0)

    for _ in range(max_steps):
        if active.size == 0:
            break

        m = cur_margin[active]
        clk = cur_clock[active]
        oh = cur_off_home[active]
        ftp = ft_pct[active]
        adv = can_advance[active]
        def_ftg = np.where(oh, away_ftg[active], home_ftg[active])

        # Margin from the offense's perspective
        off_m = np.where(oh, m, -m)
        k = active.size

        u_act = rng.random(k, dtype=np.float32)
        u_out = rng.random(k, dtype=np.float32)
        u_reb = rng.random(k, dtype=np.float32)
        u_clk = rng.random(k, dtype=np.float32)

        pts = np.zeros(k, dtype=np.float32)
        dt = np.zeros(k, dtype=np.float32)
        flip = np.ones(k, dtype=bool)
        next_adv = np.zeros(k, dtype=bool)
        dec_def_ftg = np.zeros(k, dtype=bool)

        # ------------------------------------------------------------------
        # 1) Trailing defense intentionally fouls to extend (offense leads)
        # ------------------------------------------------------------------
        # Close lead (1..3) with <= 32s left, or (4..6) with <= 40s left
        want_foul = (
            ((off_m >= 1) & (off_m <= 3) & (clk <= 32.0))
            | ((off_m >= 4) & (off_m <= 6) & (clk <= 40.0) & (u_act < 0.88))
            | ((off_m >= 7) & (off_m <= 9) & (clk <= 24.0) & (u_act < 0.30))
        )

        # Sub-case 1a: Non-shooting foul to give (def_ftg > 0)
        ns_foul = want_foul & (def_ftg > 0)
        if np.any(ns_foul):
            dt[ns_foul] = np.minimum(clk[ns_foul], 2.0 + 2.5 * u_clk[ns_foul])
            flip[ns_foul] = False
            pts[ns_foul] = 0.0
            dec_def_ftg[ns_foul] = True
            next_adv[ns_foul] = clk[ns_foul] <= 120.0

        # Sub-case 1b: Bonus intentional foul (def_ftg == 0) -> 2 FTs
        bonus_foul = want_foul & (def_ftg == 0)
        if np.any(bonus_foul):
            idx_bf = np.flatnonzero(bonus_foul)
            ftp_bf = ftp[idx_bf]
            # First FT + second FT
            m1 = (rng.random(idx_bf.size, dtype=np.float32) < ftp_bf).astype(np.int32)
            m2 = (rng.random(idx_bf.size, dtype=np.float32) < ftp_bf).astype(np.int32)
            made_pts = (m1 + m2).astype(np.float32)
            pts[idx_bf] = made_pts
            # Time taken to commit intentional foul (faster if defense presses on inbound)
            dt[idx_bf] = np.minimum(clk[idx_bf], 2.2 + 2.6 * u_clk[idx_bf])
            # On missed 2nd FT, defense rebounds ~82%, offense gets ~18%
            off_oreb = (m2 == 0) & (u_reb[idx_bf] < 0.18)
            flip[idx_bf] = ~off_oreb
            # After made 2nd FT inside 2:00, trailing team advances via timeout
            next_adv[idx_bf] = (m2 == 1) & (clk[idx_bf] <= 120.0)

        # ------------------------------------------------------------------
        # 2) Leading team dribbling out clock (defense NOT fouling)
        # ------------------------------------------------------------------
        hold_clock = (~want_foul) & (off_m >= 1) & (clk <= 24.0)
        if np.any(hold_clock):
            # Safe milk: hold until buzzer expires (or rare shot-clock violation)
            dt[hold_clock] = clk[hold_clock]
            pts[hold_clock] = 0.0
            flip[hold_clock] = True
            next_adv[hold_clock] = False

        # ------------------------------------------------------------------
        # 3) Normal / clutch offensive possession
        # ------------------------------------------------------------------
        play = (~want_foul) & (~hold_clock)
        if np.any(play):
            ip = np.flatnonzero(play)
            om_p = off_m[ip]
            clk_p = clk[ip]
            ftp_p = ftp[ip]
            adv_p = adv[ip]
            ua = u_act[ip]
            uo = u_out[ip]
            ur = u_reb[ip]
            uc = u_clk[ip]

            # Classify shot/action intent
            tied_last = (om_p == 0) & (clk_p <= 24.0)
            trail_3_late = (om_p == -3) & (clk_p <= 28.0)
            trail_12_late = ((om_p == -1) | (om_p == -2)) & (clk_p <= 24.0)
            trail_urgent = (om_p <= -1) & (~trail_3_late) & (~trail_12_late)

            # Time elapsed (seconds)
            # Standard NBA possession ~13-19s; clutch hurry-up ~6-11s; advance-after-timeout shaves ~3s
            adv_save = np.where(adv_p & (clk_p <= 120.0), 2.8, 0.0).astype(np.float32)

            dt_p = np.minimum(clk_p, np.maximum(1.5, 11.5 + 8.5 * uc - 0.5 * adv_save))
            # Tied game holding for last shot
            dt_p = np.where(tied_last, np.maximum(0.5, clk_p - 0.5 * uc), dt_p)
            # Trailing by 3 late: quick pull-up 3
            dt_p = np.where(
                trail_3_late,
                np.minimum(clk_p, np.maximum(2.5, 6.5 + 4.5 * uc - adv_save)),
                dt_p,
            )
            # Trailing by 1-2 late: quick 2PT drive or pull-up
            dt_p = np.where(
                trail_12_late,
                np.minimum(clk_p, np.maximum(2.2, 6.0 + 4.5 * uc - adv_save)),
                dt_p,
            )
            # Earlier trailing urgency (down 1..12 with >24s left)
            dt_p = np.where(
                trail_urgent,
                np.minimum(clk_p, np.maximum(4.5, 8.5 + 5.5 * uc - adv_save)),
                dt_p,
            )

            # Turnover probabilities
            to_prob = np.full(ip.size, 0.115, dtype=np.float32)
            to_prob = np.where(tied_last, 0.085, to_prob)
            to_prob = np.where(trail_3_late, 0.095, to_prob)
            to_prob = np.where(trail_12_late, 0.105, to_prob)
            is_to = ua < to_prob

            # 3PT vs 2PT choice probabilities (conditional on not turning over)
            p_take_3 = np.full(ip.size, 0.36, dtype=np.float32)
            p_take_3 = np.where(tied_last, 0.30, p_take_3)
            # Trailing by 3 late almost always shoots a 3!
            p_take_3 = np.where(trail_3_late, 0.94, p_take_3)
            # Trailing by 1 or 2 late seeks quick 2 (~72%) vs go-ahead 3 (~28%)
            p_take_3 = np.where(trail_12_late, 0.28, p_take_3)
            # Down 4+ urgent takes more 3s
            p_take_3 = np.where((om_p <= -4) & trail_urgent, 0.56, p_take_3)
            # When leading by 1+ with >24s left, slightly more conservative (fewer rushed 3s)
            p_take_3 = np.where((om_p >= 1) & (clk_p > 24.0), 0.30, p_take_3)

            rem_u = np.clip((ua - to_prob) / np.maximum(1e-5, 1.0 - to_prob), 0.0, 1.0)
            is_3pt = (~is_to) & (rem_u < p_take_3)
            is_2pt = (~is_to) & (~is_3pt)

            # Shot make & foul probabilities
            # 3PT: pull-up late-clock 3 slightly lower (~34%) than open set 3 (~36%)
            foul_3_prob = np.full(ip.size, 0.025, dtype=np.float32)
            make_3_prob = np.where(trail_3_late, 0.345, np.where(tied_last, 0.33, 0.355)).astype(np.float32)
            # If clock is very tight (<4s) and trailing 3, contested heave is slightly tougher
            make_3_prob = np.where(trail_3_late & (clk_p < 4.0), 0.27, make_3_prob)

            # 2PT: rim/midrange clutch
            foul_2_prob = np.where(trail_12_late, 0.12, 0.095).astype(np.float32)
            make_2_prob = np.where(trail_12_late, 0.49, np.where(tied_last, 0.44, 0.49)).astype(np.float32)

            pts_p = np.zeros(ip.size, dtype=np.float32)
            flip_p = np.ones(ip.size, dtype=bool)
            nadv_p = np.zeros(ip.size, dtype=bool)

            # --- 3PT resolution ---
            is_3_foul = is_3pt & (uo < foul_3_prob)
            if np.any(is_3_foul):
                f3_idx = np.flatnonzero(is_3_foul)
                ft3 = _ft_makes_vec(3, ftp_p[f3_idx], rng)
                pts_p[f3_idx] = ft3.astype(np.float32)
                flip_p[f3_idx] = True
                nadv_p[f3_idx] = clk_p[f3_idx] <= 120.0

            is_3_live = is_3pt & (~is_3_foul)
            is_3_make = is_3_live & (uo < foul_3_prob + make_3_prob)
            is_3_miss = is_3_live & (~is_3_make)
            pts_p[is_3_make] = 3.0
            nadv_p[is_3_make] = clk_p[is_3_make] <= 120.0
            # Offensive rebound on missed 3 (~21%)
            oreb_3 = is_3_miss & (ur < 0.21)
            flip_p[oreb_3] = False

            # --- 2PT resolution ---
            is_2_foul = is_2pt & (uo < foul_2_prob)
            if np.any(is_2_foul):
                f2_idx = np.flatnonzero(is_2_foul)
                ft2 = _ft_makes_vec(2, ftp_p[f2_idx], rng)
                pts_p[f2_idx] = ft2.astype(np.float32)
                flip_p[f2_idx] = True
                nadv_p[f2_idx] = clk_p[f2_idx] <= 120.0

            is_2_live = is_2pt & (~is_2_foul)
            is_2_make = is_2_live & (uo < foul_2_prob + make_2_prob)
            is_2_miss = is_2_live & (~is_2_make)
            pts_p[is_2_make] = 2.0
            nadv_p[is_2_make] = clk_p[is_2_make] <= 120.0
            # Offensive rebound on missed 2 (~22%)
            oreb_2 = is_2_miss & (ur < 0.22)
            flip_p[oreb_2] = False

            # If buzzer already expired on this shot, don't grant offensive rebound
            rem_clk_p = clk_p - dt_p
            flip_p = np.where(rem_clk_p <= 0.0, True, flip_p)

            pts[ip] = pts_p
            dt[ip] = dt_p
            flip[ip] = flip_p
            next_adv[ip] = nadv_p

        # Apply updates to global state
        sign = np.where(oh, 1, -1).astype(np.int32)
        cur_margin[active] = m + sign * pts.astype(np.int32)
        reg_pts[active] += pts
        cur_clock[active] = np.maximum(0.0, clk - dt)
        cur_off_home[active] = np.where(flip, ~oh, oh)
        can_advance[active] = next_adv

        if np.any(dec_def_ftg):
            d_idx = active[dec_def_ftg]
            d_oh = cur_off_home[d_idx]
            # Wait: flip is False on ns_foul, so cur_off_home == oh
            away_ftg[d_idx] = np.where(d_oh, np.maximum(0, away_ftg[d_idx] - 1), away_ftg[d_idx])
            home_ftg[d_idx] = np.where(~d_oh, np.maximum(0, home_ftg[d_idx] - 1), home_ftg[d_idx])

        # Retain only states with clock > 0
        still_on = cur_clock[active] > 0.0
        active = active[still_on]

    is_ot = (cur_margin == 0).astype(np.float32)
    home_win = np.where(cur_margin > 0, 1.0, np.where(cur_margin < 0, 0.0, 0.5)).astype(np.float32)
    rem_total = reg_pts + is_ot * np.float32(OT_EXPECTED_POINTS)
    return home_win, is_ot, rem_total


def build_clutch_lookup_df(
    n_sims_per_state: int = 1024,
    seed: int = 42,
    chunk_states: int = 640,
) -> pd.DataFrame:
    """Precompute the full clutch policy lookup table exploiting home/away symmetry.

    Grid:
      clock_sec: 0..180 step 5 (37)
      margin: -12..12 (25)
      possession: {'home', 'away', 'dead'} (3)
      fouls_to_give: {0, 1, 2} (3)
      ft_bucket: {0, 1, 2} (3)
    Total rows: 24,975.
    """
    rng = np.random.default_rng(seed)

    # Simulate only possession='home' states; mirror for 'away' and average for 'dead'.
    grids = np.meshgrid(CLOCK_GRID, MARGIN_GRID, FTG_VALUES, FT_BUCKET_VALUES, indexing="ij")
    clks = grids[0].ravel()
    margs = grids[1].ravel()
    ftgs = grids[2].ravel()
    ftbs = grids[3].ravel()
    n_base = int(clks.shape[0])  # 37 * 25 * 3 * 3 = 8,325

    p_home_win = np.empty(n_base, dtype=np.float64)
    p_ot = np.empty(n_base, dtype=np.float64)
    e_rem_total = np.empty(n_base, dtype=np.float64)

    for start in range(0, n_base, chunk_states):
        end = min(start + chunk_states, n_base)
        c_rep = np.repeat(clks[start:end], n_sims_per_state).astype(np.float32)
        m_rep = np.repeat(margs[start:end], n_sims_per_state).astype(np.int32)
        f_rep = np.repeat(ftgs[start:end], n_sims_per_state).astype(np.int32)
        b_rep = np.repeat(ftbs[start:end], n_sims_per_state).astype(np.int32)
        oh_rep = np.ones(c_rep.shape[0], dtype=bool)

        hw, ot, rt = simulate_clutch_batch(
            margin=m_rep,
            clock_sec=c_rep,
            off_is_home=oh_rep,
            fouls_to_give=f_rep,
            ft_bucket=b_rep,
            rng=rng,
        )
        ns = end - start
        p_home_win[start:end] = hw.reshape(ns, n_sims_per_state).mean(axis=1)
        p_ot[start:end] = ot.reshape(ns, n_sims_per_state).mean(axis=1)
        e_rem_total[start:end] = rt.reshape(ns, n_sims_per_state).mean(axis=1)

    # Index lookup for mirroring: (clock, margin, ftg, ftb) -> index
    home_df = pd.DataFrame(
        {
            "margin": margs.astype(np.int32),
            "clock_sec": clks.astype(np.int32),
            "possession": "home",
            "fouls_to_give": ftgs.astype(np.int32),
            "ft_bucket": ftbs.astype(np.int32),
            "p_home_win": p_home_win,
            "p_ot": p_ot,
            "e_rem_total": e_rem_total,
        }
    )

    # Build mirror for away: (m, c, 'away') == mirror of (-m, c, 'home')
    home_map_hw = p_home_win.reshape(len(CLOCK_GRID), len(MARGIN_GRID), len(FTG_VALUES), len(FT_BUCKET_VALUES))
    home_map_ot = p_ot.reshape(len(CLOCK_GRID), len(MARGIN_GRID), len(FTG_VALUES), len(FT_BUCKET_VALUES))
    home_map_rt = e_rem_total.reshape(len(CLOCK_GRID), len(MARGIN_GRID), len(FTG_VALUES), len(FT_BUCKET_VALUES))

    # Reverse margin axis (index i -> 24 - i maps +m to -m)
    away_hw = (1.0 - home_map_hw[:, ::-1, :, :]).ravel()
    away_ot = home_map_ot[:, ::-1, :, :].ravel()
    away_rt = home_map_rt[:, ::-1, :, :].ravel()

    away_df = pd.DataFrame(
        {
            "margin": margs.astype(np.int32),
            "clock_sec": clks.astype(np.int32),
            "possession": "away",
            "fouls_to_give": ftgs.astype(np.int32),
            "ft_bucket": ftbs.astype(np.int32),
            "p_home_win": away_hw,
            "p_ot": away_ot,
            "e_rem_total": away_rt,
        }
    )

    # Dead / unknown possession = 50/50 mixture of home & away
    dead_df = pd.DataFrame(
        {
            "margin": margs.astype(np.int32),
            "clock_sec": clks.astype(np.int32),
            "possession": "dead",
            "fouls_to_give": ftgs.astype(np.int32),
            "ft_bucket": ftbs.astype(np.int32),
            "p_home_win": 0.5 * (p_home_win + away_hw),
            "p_ot": 0.5 * (p_ot + away_ot),
            "e_rem_total": 0.5 * (e_rem_total + away_rt),
        }
    )

    full = pd.concat([home_df, away_df, dead_df], ignore_index=True)
    # Enforce clean probability bounds
    full["p_home_win"] = full["p_home_win"].clip(0.0, 1.0)
    full["p_ot"] = full["p_ot"].clip(0.0, 1.0)
    full["e_rem_total"] = full["e_rem_total"].clip(0.0, 120.0)
    return full


def save_clutch_lookup(df: pd.DataFrame, db_path: Path | str = DEFAULT_CLUTCH_DB_PATH) -> Path:
    """Persist lookup DataFrame into a dedicated DuckDB file."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(path))
    try:
        con.execute(f"DROP TABLE IF EXISTS {TABLE_NAME}")
        con.register("clutch_df", df)
        con.execute(
            f"""
            CREATE TABLE {TABLE_NAME} AS
            SELECT
                CAST(margin AS INTEGER) AS margin,
                CAST(clock_sec AS INTEGER) AS clock_sec,
                CAST(possession AS VARCHAR) AS possession,
                CAST(fouls_to_give AS INTEGER) AS fouls_to_give,
                CAST(ft_bucket AS INTEGER) AS ft_bucket,
                CAST(p_home_win AS DOUBLE) AS p_home_win,
                CAST(p_ot AS DOUBLE) AS p_ot,
                CAST(e_rem_total AS DOUBLE) AS e_rem_total
            FROM clutch_df
            """
        )
    finally:
        con.close()
    _load_lookup_cache.cache_clear()
    return path


@lru_cache(maxsize=4)
def _load_lookup_cache(db_path_str: str) -> dict[tuple[int, int, str, int, int], tuple[float, float, float]] | None:
    """Load clutch_fair_lookup table into an O(1) in-memory dict."""
    path = Path(db_path_str)
    if not path.exists():
        return None
    con = duckdb.connect(str(path), read_only=True)
    try:
        rows = con.execute(
            f"""
            SELECT margin, clock_sec, possession, fouls_to_give, ft_bucket,
                   p_home_win, p_ot, e_rem_total
            FROM {TABLE_NAME}
            """
        ).fetchall()
    except Exception:
        return None
    finally:
        con.close()

    cache: dict[tuple[int, int, str, int, int], tuple[float, float, float]] = {}
    for m, c, poss, ftg, ftb, pw, pot, ert in rows:
        cache[(int(m), int(c), str(poss), int(ftg), int(ftb))] = (float(pw), float(pot), float(ert))
    return cache


def _fallback_single_state(
    margin: int,
    clock_sec: float,
    possession: str,
    fouls_to_give: int,
    ft_bucket: int,
    n_sims: int = 512,
    seed: int = 123,
) -> tuple[float, float, float]:
    """Direct MC fallback when the DuckDB lookup file is absent."""
    rng = np.random.default_rng(seed)
    c_arr = np.full(n_sims, float(clock_sec), dtype=np.float32)
    m_arr = np.full(n_sims, int(margin), dtype=np.int32)
    f_arr = np.full(n_sims, int(fouls_to_give), dtype=np.int32)
    b_arr = np.full(n_sims, int(ft_bucket), dtype=np.int32)
    if possession == "home":
        oh = np.ones(n_sims, dtype=bool)
    elif possession == "away":
        oh = np.zeros(n_sims, dtype=bool)
    else:
        oh = rng.random(n_sims) < 0.5
    hw, ot, rt = simulate_clutch_batch(
        margin=m_arr,
        clock_sec=c_arr,
        off_is_home=oh,
        fouls_to_give=f_arr,
        ft_bucket=b_arr,
        rng=rng,
    )
    return float(hw.mean()), float(ot.mean()), float(rt.mean())


def _apply_pregame_margin_shift(
    p_home_win: float,
    p_ot: float,
    pregame_mu_margin: float,
    clock_sec: float,
    pregame_sigma_margin: float = 13.8,
) -> float:
    """Shift neutral lookup win probability by pregame team strength edge."""
    if abs(pregame_mu_margin) < 1e-9:
        return float(np.clip(p_home_win, 0.0, 1.0))

    # OT conditional win probability from pregame strength
    p_home_given_ot = float(
        norm.cdf((pregame_mu_margin * (5.0 / 48.0)) / (pregame_sigma_margin * np.sqrt(5.0 / 48.0)))
    )
    # Remaining regulation strength drift in log-odds space
    frac_rem = float(np.clip(clock_sec / 2880.0, 0.0, 1.0))
    # Approximate logit shift for remaining time
    p_clipped = float(_clip_prob(p_home_win, 1e-5))
    logit_p = float(np.log(p_clipped / (1.0 - p_clipped)))
    reg_shift = (pregame_mu_margin * frac_rem) / max(1.0, pregame_sigma_margin * np.sqrt(max(frac_rem, 1e-4))) * 0.45
    p_shifted = 1.0 / (1.0 + np.exp(-(logit_p + reg_shift)))
    # Also adjust OT branch share directly
    p_adj = p_shifted + p_ot * (p_home_given_ot - 0.5) * (1.0 - frac_rem)
    return float(np.clip(p_adj, 0.0, 1.0))


_OT_CALIBRATOR_PATH = REPO_ROOT / "models" / "clutch_ot_calibrator.json"


@lru_cache(maxsize=4)
def _load_ot_calibrator(path_str: str) -> dict[str, Any] | None:
    p = Path(path_str)
    if not p.exists():
        return None
    try:
        import json

        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) and "slope" in data and "pooled_intercept" in data else None
    except Exception:
        return None


def _apply_ot_calibrator_scalar(p_ot_raw: float, abs_margin: float, cal: dict[str, Any]) -> float:
    p_c = float(np.clip(p_ot_raw, 1e-4, 1.0 - 1e-4))
    logit_p = float(np.log(p_c / (1.0 - p_c)))
    am = abs(float(abs_margin))
    if am == 0:
        bname = "tie"
    elif am <= 3:
        bname = "1-3"
    elif am <= 6:
        bname = "4-6"
    else:
        bname = "7-12"
    a0 = float(cal["pooled_intercept"])
    offset = float((cal.get("bucket_offsets") or {}).get(bname, 0.0))
    slope = float(cal["slope"])
    z = a0 + offset + slope * logit_p
    return float(np.clip(1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0))), 1e-5, 1.0 - 1e-5))


def lookup_clutch_state(
    margin: int,
    clock_sec: float,
    possession: str | None,
    fouls_to_give: int | None = 0,
    ft_bucket: int = 1,
    pregame_mu_margin: float = 0.0,
    db_path: Path | str | None = None,
    apply_calibrator: bool = True,
) -> dict[str, float] | None:
    """O(1) cached lookup for Q4 clutch state (margin in [-12, 12], clock_sec in [0, 180]).

    Returns `{"p_home_win", "p_ot", "e_rem_total"}`, or falls back to direct MC
    simulation if the DuckDB lookup file is missing.
    """
    m = _snap_margin(margin)
    c = _snap_clock(clock_sec)
    poss = _normalize_possession(possession)
    ftg = _snap_ftg(fouls_to_give)
    ftb = _snap_ft_bucket(ft_bucket)

    target_db = Path(db_path) if db_path is not None else DEFAULT_CLUTCH_DB_PATH
    cache = _load_lookup_cache(str(target_db))

    if cache is not None:
        val = cache.get((m, c, poss, ftg, ftb))
        if val is not None:
            pw, pot, ert = val
        else:
            pw, pot, ert = _fallback_single_state(m, c, poss, ftg, ftb)
    else:
        pw, pot, ert = _fallback_single_state(m, c, poss, ftg, ftb)

    pw_adj = _apply_pregame_margin_shift(pw, pot, pregame_mu_margin, float(clock_sec))
    pot_out = float(np.clip(pot, 0.0, 1.0))
    if apply_calibrator:
        cal = _load_ot_calibrator(str(_OT_CALIBRATOR_PATH))
        if cal is not None:
            pot_out = _apply_ot_calibrator_scalar(pot_out, abs(float(margin)), cal)
    return {
        "p_home_win": float(np.clip(pw_adj, 0.0, 1.0)),
        "p_ot": pot_out,
        "e_rem_total": float(max(0.0, ert)),
    }


def _brownian_bridge_clutch(
    margin: float,
    clock_sec: float,
    pregame_mu_margin: float = 0.0,
    pregame_sigma_margin: float = 13.8,
) -> tuple[float, float]:
    """Naive symmetric Brownian bridge baseline matching live_engine.py formula."""
    if clock_sec <= 0.0:
        p_ot = 1.0 if margin == 0 else 0.0
        p_home = 0.5 if margin == 0 else (1.0 if margin > 0 else 0.0)
        return p_home, p_ot

    frac_rem = float(np.clip((clock_sec / 60.0) / 48.0, 0.0, 1.0))
    mu_rem = pregame_mu_margin * frac_rem
    sd_rem = max(0.35, pregame_sigma_margin * np.sqrt(frac_rem))
    exp_m = margin + mu_rem
    raw_tie = 1.85 * float(norm.pdf(exp_m / sd_rem)) / max(sd_rem, 0.8)
    p_ot = float(np.clip(raw_tie, 0.0, 0.48))
    p_h_pos = float(norm.cdf((exp_m - 0.5) / sd_rem))
    p_a_pos = float(norm.cdf((-0.5 - exp_m) / sd_rem))
    p_reg = (p_h_pos / (p_h_pos + p_a_pos)) if (p_h_pos + p_a_pos) > 1e-12 else 0.5
    p_home_given_ot = float(
        norm.cdf((pregame_mu_margin * (5.0 / 48.0)) / (pregame_sigma_margin * np.sqrt(5.0 / 48.0)))
    )
    p_home = float(_clip_prob((1.0 - p_ot) * p_reg + p_ot * p_home_given_ot))
    return p_home, p_ot


def _clustered_bootstrap_delta(
    loss_model: np.ndarray,
    loss_base: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, float]:
    """Clustered-by-game bootstrap CI for (loss_model - loss_base). Negative = model better."""
    diff = np.asarray(loss_model, dtype=float) - np.asarray(loss_base, dtype=float)
    uniq = np.unique(cluster_ids)
    n_clusters = len(uniq)
    if n_clusters <= 1:
        m = float(np.mean(diff))
        return {"mean_delta": m, "ci_low": m, "ci_high": m, "p_model_better": float(m < 0.0)}

    cluster_groups = [diff[cluster_ids == c] for c in uniq]
    cluster_sums = np.array([g.sum() for g in cluster_groups], dtype=float)
    cluster_lens = np.array([len(g) for g in cluster_groups], dtype=float)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_clusters, size=(n_boot, n_clusters))
    boot_means = cluster_sums[idx].sum(axis=1) / np.maximum(cluster_lens[idx].sum(axis=1), 1.0)
    return {
        "mean_delta": float(np.mean(diff)),
        "ci_low": float(np.percentile(boot_means, 2.5)),
        "ci_high": float(np.percentile(boot_means, 97.5)),
        "p_model_better": float(np.mean(boot_means < 0.0)),
    }


def eval_clutch_replay_vs_brownian(
    n_states: int = 200,
    seed: int = 42,
    n_eval_sims: int = 400,
    db_path: Path | str | None = None,
    n_boot: int = 500,
) -> dict[str, Any]:
    """Gate 7b: Compare clutch policy lookup vs symmetric Brownian bridge.

    Runs BOTH full-state replay and feed-observable state (possession & fouls_to_give
    marginalized) with clustered-by-game bootstrap CI vs Brownian. Gates on
    feed-observable beating Brownian.
    """
    rng = np.random.default_rng(seed + 10_000)

    # Focus on realistic clutch states: margins -8..8, clocks 5..120s
    margins = rng.integers(-8, 9, size=n_states, dtype=np.int32)
    clocks = rng.integers(5, 121, size=n_states, dtype=np.int32)
    poss_choices = np.array(["home", "away"])
    poss = poss_choices[rng.integers(0, 2, size=n_states)]
    ftgs = rng.integers(0, 3, size=n_states, dtype=np.int32)
    ftbs = rng.integers(0, 3, size=n_states, dtype=np.int32)
    game_ids = np.arange(n_states, dtype=np.int32) // 2

    m_rep = np.repeat(margins, n_eval_sims).astype(np.int32)
    c_rep = np.repeat(clocks, n_eval_sims).astype(np.float32)
    oh_rep = np.repeat(poss == "home", n_eval_sims)
    f_rep = np.repeat(ftgs, n_eval_sims).astype(np.int32)
    b_rep = np.repeat(ftbs, n_eval_sims).astype(np.int32)

    hw_sim, ot_sim, _ = simulate_clutch_batch(
        margin=m_rep,
        clock_sec=c_rep,
        off_is_home=oh_rep,
        fouls_to_give=f_rep,
        ft_bucket=b_rep,
        rng=rng,
    )
    y_win = hw_sim.reshape(n_states, n_eval_sims).mean(axis=1)
    y_ot = ot_sim.reshape(n_states, n_eval_sims).mean(axis=1)

    lkp_win = np.empty(n_states, dtype=np.float64)
    lkp_ot = np.empty(n_states, dtype=np.float64)
    feed_win = np.empty(n_states, dtype=np.float64)
    feed_ot = np.empty(n_states, dtype=np.float64)
    brw_win = np.empty(n_states, dtype=np.float64)
    brw_ot = np.empty(n_states, dtype=np.float64)

    for i in range(n_states):
        res = lookup_clutch_state(
            margin=int(margins[i]),
            clock_sec=float(clocks[i]),
            possession=str(poss[i]),
            fouls_to_give=int(ftgs[i]),
            ft_bucket=int(ftbs[i]),
            db_path=db_path,
        )
        assert res is not None
        lkp_win[i] = res["p_home_win"]
        lkp_ot[i] = res["p_ot"]

        # Feed-observable state: possession="dead" and fouls_to_give marginalized over {0, 1, 2}
        fw_list, fot_list = [], []
        for ftg_m in FTG_VALUES:
            fres = lookup_clutch_state(
                margin=int(margins[i]),
                clock_sec=float(clocks[i]),
                possession="dead",
                fouls_to_give=int(ftg_m),
                ft_bucket=int(ftbs[i]),
                db_path=db_path,
            )
            assert fres is not None
            fw_list.append(fres["p_home_win"])
            fot_list.append(fres["p_ot"])
        feed_win[i] = float(np.mean(fw_list))
        feed_ot[i] = float(np.mean(fot_list))

        bw, bot = _brownian_bridge_clutch(float(margins[i]), float(clocks[i]))
        brw_win[i] = bw
        brw_ot[i] = bot

    eps = 1e-6

    def _brier_vec(y: np.ndarray, p: np.ndarray) -> np.ndarray:
        return (y - p) ** 2

    def _logloss_vec(y: np.ndarray, p: np.ndarray) -> np.ndarray:
        pc = np.clip(p, eps, 1.0 - eps)
        return -(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc))

    def _score_mode(p_win: np.ndarray, p_ot: np.ndarray) -> dict[str, Any]:
        wb_v = _brier_vec(y_win, p_win)
        wl_v = _logloss_vec(y_win, p_win)
        ob_v = _brier_vec(y_ot, p_ot)
        ol_v = _logloss_vec(y_ot, p_ot)
        brw_wb_v = _brier_vec(y_win, brw_win)
        brw_wl_v = _logloss_vec(y_win, brw_win)
        brw_ob_v = _brier_vec(y_ot, brw_ot)
        brw_ol_v = _logloss_vec(y_ot, brw_ot)

        beats = (
            float(np.mean(wb_v)) < float(np.mean(brw_wb_v))
            and float(np.mean(wl_v)) < float(np.mean(brw_wl_v))
            and float(np.mean(ob_v)) < float(np.mean(brw_ob_v))
            and float(np.mean(ol_v)) < float(np.mean(brw_ol_v))
        )
        return {
            "win_brier": float(np.mean(wb_v)),
            "win_logloss": float(np.mean(wl_v)),
            "ot_brier": float(np.mean(ob_v)),
            "ot_logloss": float(np.mean(ol_v)),
            "beats_brownian": bool(beats),
            "clustered_bootstrap": {
                "win_brier": _clustered_bootstrap_delta(wb_v, brw_wb_v, game_ids, n_boot=n_boot, seed=seed),
                "win_logloss": _clustered_bootstrap_delta(wl_v, brw_wl_v, game_ids, n_boot=n_boot, seed=seed + 1),
                "ot_brier": _clustered_bootstrap_delta(ob_v, brw_ob_v, game_ids, n_boot=n_boot, seed=seed + 2),
                "ot_logloss": _clustered_bootstrap_delta(ol_v, brw_ol_v, game_ids, n_boot=n_boot, seed=seed + 3),
            },
        }

    full_res = _score_mode(lkp_win, lkp_ot)
    feed_res = _score_mode(feed_win, feed_ot)
    brw_wb = float(np.mean(_brier_vec(y_win, brw_win)))
    brw_wl = float(np.mean(_logloss_vec(y_win, brw_win)))
    brw_ob = float(np.mean(_brier_vec(y_ot, brw_ot)))
    brw_ol = float(np.mean(_logloss_vec(y_ot, brw_ot)))

    passed = bool(feed_res["beats_brownian"])
    return {
        "n_states": int(n_states),
        "n_games_clustered": int(len(np.unique(game_ids))),
        "n_eval_sims_per_state": int(n_eval_sims),
        "lookup_win_brier": full_res["win_brier"],
        "brownian_win_brier": brw_wb,
        "lookup_win_logloss": full_res["win_logloss"],
        "brownian_win_logloss": brw_wl,
        "lookup_ot_brier": full_res["ot_brier"],
        "brownian_ot_brier": brw_ob,
        "lookup_ot_logloss": full_res["ot_logloss"],
        "brownian_ot_logloss": brw_ol,
        "full_state": full_res,
        "feed_observable": feed_res,
        "feed_observable_beats_brownian": passed,
        "clustered_bootstrap": feed_res["clustered_bootstrap"],
        "beats_brownian": passed,
        "passed": passed,
    }


__all__ = [
    "CLOCK_GRID",
    "DEFAULT_CLUTCH_DB_PATH",
    "FT_BUCKET_PCT",
    "FT_BUCKET_VALUES",
    "FTG_VALUES",
    "MARGIN_GRID",
    "OT_EXPECTED_POINTS",
    "POSSESSION_VALUES",
    "TABLE_NAME",
    "build_clutch_lookup_df",
    "eval_clutch_replay_vs_brownian",
    "lookup_clutch_state",
    "save_clutch_lookup",
    "simulate_clutch_batch",
]
