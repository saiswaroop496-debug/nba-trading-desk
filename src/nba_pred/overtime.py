"""Overtime Pricing, Discrete-Continuous Regulation Margin PMF, Foul-State Adjustments & Gate 7a/7c Helpers.

Implements:
- Layer 1: DiscreteContinuousMarginPMF (Gaussian regulation core + empirical excess-mass
  corrections at {0, +/-1, +/-2, +/-3} per |spread| bucket, strictly normalized to sum to 1.0)
  and estimate_empirical_ot_points_pmf (read-only DuckDB query of completed OT games).
- Layer 3: ot_adjusted_win_prob (5-min OT win probability with fouled-out star cliff,
  5-foul starter penalty, and foul-trouble variance expansion).
- Gate 7a: ot_calibration_by_bucket (ECE < 0.02 and no populated bucket off by > 2x).
- Gate 7c: tight_spread_under_calibration.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from nba_lab.core import DATA, db
from nba_pred.market import clip_prob

ADJUSTED_MARGINS: tuple[int, ...] = (-3, -2, -1, 0, 1, 2, 3)

# Default |spread| bucket edges: [0, 2.5), [2.5, 5.5), [5.5, 9.5), [9.5, inf)
DEFAULT_SPREAD_BUCKETS: tuple[tuple[float, float], ...] = (
    (0.0, 2.5),
    (2.5, 5.5),
    (5.5, 9.5),
    (9.5, float("inf")),
)

# Empirical NBA fallback excess-mass corrections at {-3, -2, -1, 0, 1, 2, 3}
# anchored to regulation-end tie spike (OT games mapped to reg_margin == 0)
# and +/-1 dip (teams foul / shoot 3s / go for 2 to tie).
_DEFAULT_GLOBAL_EXCESS: dict[int, float] = {
    -3: 0.0020,
    -2: 0.0005,
    -1: -0.0065,
    0: 0.0320,
    1: -0.0065,
    2: 0.0005,
    3: 0.0020,
}

_DEFAULT_BUCKET_EXCESS: dict[int, dict[int, float]] = {
    0: {-3: 0.0025, -2: 0.0005, -1: -0.0080, 0: 0.0390, 1: -0.0080, 2: 0.0005, 3: 0.0025},
    1: {-3: 0.0020, -2: 0.0005, -1: -0.0065, 0: 0.0330, 1: -0.0065, 2: 0.0005, 3: 0.0020},
    2: {-3: 0.0015, -2: 0.0003, -1: -0.0045, 0: 0.0240, 1: -0.0045, 2: 0.0003, 3: 0.0015},
    3: {-3: 0.0008, -2: 0.0001, -1: -0.0025, 0: 0.0130, 1: -0.0025, 2: 0.0001, 3: 0.0008},
}


def _bucket_index(abs_spread: float, buckets: tuple[tuple[float, float], ...]) -> int:
    val = abs(float(abs_spread))
    for i, (lo, hi) in enumerate(buckets):
        if lo <= val < hi:
            return i
    return len(buckets) - 1


@dataclass
class DiscreteContinuousMarginPMF:
    """Discrete-continuous end-of-regulation margin PMF.

    Combines a continuity-corrected Normal regulation core with empirical
    excess-mass corrections at {0, +/-1, +/-2, +/-3} fit per |spread| bucket,
    clipped non-negative and normalized to sum strictly to 1.0.
    """

    sigma_margin: float = 13.8
    max_margin: int = 60
    spread_buckets: tuple[tuple[float, float], ...] = DEFAULT_SPREAD_BUCKETS
    bucket_excess: dict[int, dict[int, float]] = field(
        default_factory=lambda: {k: dict(v) for k, v in _DEFAULT_BUCKET_EXCESS.items()}
    )
    global_excess: dict[int, float] = field(default_factory=lambda: dict(_DEFAULT_GLOBAL_EXCESS))
    bucket_counts: dict[int, int] = field(default_factory=dict)
    n_fit_games: int = 0

    def _excess_for_spread(self, abs_spread: float) -> dict[int, float]:
        idx = _bucket_index(abs_spread, self.spread_buckets)
        return self.bucket_excess.get(idx, self.global_excess)

    def margins(self) -> np.ndarray:
        """Integer regulation margin grid [-max_margin, +max_margin]."""
        return np.arange(-self.max_margin, self.max_margin + 1, dtype=int)

    def _gaussian_core(self, mu_margin: float, sigma_margin: float) -> np.ndarray:
        grid = self.margins().astype(float)
        sd = max(float(sigma_margin), 1e-6)
        hi = norm.cdf((grid + 0.5 - mu_margin) / sd)
        lo = norm.cdf((grid - 0.5 - mu_margin) / sd)
        # Fold any residual tail probability outside [-max_margin, +max_margin] onto endpoints.
        probs = hi - lo
        probs[0] += float(lo[0])
        probs[-1] += float(1.0 - hi[-1])
        return np.clip(probs, 0.0, None)

    def pmf(
        self,
        mu_margin: float,
        sigma_margin: float | None = None,
        spread: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (margins, probs) summing strictly to 1.0."""
        sd = self.sigma_margin if sigma_margin is None else max(float(sigma_margin), 1e-6)
        grid = self.margins()
        probs = self._gaussian_core(float(mu_margin), sd)

        eff_spread = abs(float(mu_margin)) if spread is None else abs(float(spread))
        excess = self._excess_for_spread(eff_spread)

        for m in ADJUSTED_MARGINS:
            idx = m + self.max_margin
            if 0 <= idx < len(probs):
                probs[idx] = max(0.0, probs[idx] + float(excess.get(m, 0.0)))

        total = float(probs.sum())
        if total <= 0.0:
            probs = self._gaussian_core(float(mu_margin), sd)
            total = float(probs.sum())
        probs = probs / total
        return grid, probs

    def pmf_dict(
        self,
        mu_margin: float,
        sigma_margin: float | None = None,
        spread: float | None = None,
    ) -> dict[int, float]:
        """Return margin PMF as {int_margin: float_prob} summing to 1.0."""
        grid, probs = self.pmf(mu_margin, sigma_margin=sigma_margin, spread=spread)
        return {int(m): float(p) for m, p in zip(grid, probs)}

    def p_ot(
        self,
        mu_margin: float,
        sigma_margin: float | None = None,
        spread: float | None = None,
    ) -> float:
        """Probability that regulation ends tied (margin == 0)."""
        grid, probs = self.pmf(mu_margin, sigma_margin=sigma_margin, spread=spread)
        return float(probs[self.max_margin])

    def naive_gaussian_p_ot(
        self,
        mu_margin: float,
        sigma_margin: float | None = None,
    ) -> float:
        """Naive continuity-corrected Gaussian P(M_reg == 0) without discrete tie spike."""
        sd = self.sigma_margin if sigma_margin is None else max(float(sigma_margin), 1e-6)
        probs = self._gaussian_core(float(mu_margin), sd)
        return float(probs[self.max_margin])

    def p_home_reg_win(
        self,
        mu_margin: float,
        sigma_margin: float | None = None,
        spread: float | None = None,
    ) -> float:
        """Probability home wins in regulation (M_reg > 0)."""
        _, probs = self.pmf(mu_margin, sigma_margin=sigma_margin, spread=spread)
        return float(probs[self.max_margin + 1 :].sum())

    def p_home_win(
        self,
        mu_margin: float,
        sigma_margin: float | None = None,
        spread: float | None = None,
        p_home_given_ot: float | None = None,
    ) -> float:
        """Full-game home win probability combining regulation + OT branch."""
        sd = self.sigma_margin if sigma_margin is None else max(float(sigma_margin), 1e-6)
        _, probs = self.pmf(mu_margin, sigma_margin=sd, spread=spread)
        p_tie = float(probs[self.max_margin])
        p_reg_win = float(probs[self.max_margin + 1 :].sum())
        p_ot_win = (
            ot_adjusted_win_prob(mu_margin, pregame_sigma_margin=sd)
            if p_home_given_ot is None
            else float(clip_prob(p_home_given_ot))
        )
        return float(clip_prob(p_reg_win + p_tie * p_ot_win))


def load_margin_games_from_duckdb(db_path: str | Path | None = None) -> pd.DataFrame:
    """Read-only load of completed games from DuckDB team_game_logs."""
    path = Path(db_path) if db_path is not None else DATA / "nba.duckdb"
    if not path.exists():
        return pd.DataFrame()
    con = db(path, read_only=True)
    try:
        max_min = con.execute("SELECT MAX(min) FROM team_game_logs").fetchone()[0]
        if max_min is None:
            return pd.DataFrame()
        # In this warehouse team_game_logs.min is game minutes (~48 reg, 53=1OT, 58=2OT).
        # Support 5*48=240 player-minute sum convention defensively if max_min > 100.
        ot_thresh = 245.0 if float(max_min) > 100.0 else 49.0
        min_floor = 235.0 if float(max_min) > 100.0 else 47.0
        df = con.execute(
            f"""
            SELECT
                h.game_id,
                h.season,
                h.game_date,
                h.min AS home_min,
                h.pts AS home_pts,
                a.pts AS away_pts,
                (h.pts - a.pts) AS final_margin,
                (h.pts + a.pts) AS final_total,
                CASE WHEN h.min > {ot_thresh} THEN 1 ELSE 0 END AS is_ot,
                CASE WHEN h.min > {ot_thresh} THEN 0 ELSE (h.pts - a.pts) END AS reg_margin
            FROM team_game_logs h
            JOIN team_game_logs a ON a.game_id = h.game_id AND a.is_home = FALSE
            WHERE h.is_home = TRUE AND h.min >= {min_floor}
            ORDER BY h.game_date, h.game_id
            """
        ).df()
    finally:
        con.close()
    return df


def fit_margin_pmf_model(
    games_df: pd.DataFrame | None = None,
    *,
    spread_col: str = "mu_margin",
    margin_col: str = "reg_margin",
    is_ot_col: str = "is_ot",
    sigma_margin: float = 13.8,
    shrinkage_k: float = 150.0,
    max_margin: int = 60,
    spread_buckets: tuple[tuple[float, float], ...] = DEFAULT_SPREAD_BUCKETS,
) -> DiscreteContinuousMarginPMF:
    """Fit DiscreteContinuousMarginPMF from completed games DataFrame.

    When `games_df` is None or empty, returns well-calibrated empirical NBA defaults.
    """
    if games_df is None or len(games_df) == 0:
        return DiscreteContinuousMarginPMF(
            sigma_margin=float(sigma_margin),
            max_margin=int(max_margin),
            spread_buckets=spread_buckets,
        )

    df = games_df.copy()

    # Resolve end-of-regulation margin column.
    if margin_col in df.columns:
        reg_m = pd.to_numeric(df[margin_col], errors="coerce")
    elif "final_margin" in df.columns:
        reg_m = pd.to_numeric(df["final_margin"], errors="coerce")
    elif "home_margin" in df.columns:
        reg_m = pd.to_numeric(df["home_margin"], errors="coerce")
    else:
        return DiscreteContinuousMarginPMF(
            sigma_margin=float(sigma_margin),
            max_margin=int(max_margin),
            spread_buckets=spread_buckets,
        )

    if is_ot_col in df.columns:
        is_ot = pd.to_numeric(df[is_ot_col], errors="coerce").fillna(0).astype(int)
        reg_m = np.where(is_ot == 1, 0, reg_m)

    # Resolve spread / mean-margin column.
    if spread_col in df.columns:
        mu_vals = pd.to_numeric(df[spread_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    elif "spread" in df.columns:
        mu_vals = pd.to_numeric(df["spread"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    else:
        mu_vals = np.zeros(len(df), dtype=float)

    reg_m_arr = np.asarray(reg_m, dtype=float)
    valid = np.isfinite(reg_m_arr) & np.isfinite(mu_vals)
    reg_m_arr = np.rint(reg_m_arr[valid]).astype(int)
    mu_vals = mu_vals[valid]
    n_games = len(reg_m_arr)
    if n_games < 20:
        return DiscreteContinuousMarginPMF(
            sigma_margin=float(sigma_margin),
            max_margin=int(max_margin),
            spread_buckets=spread_buckets,
        )

    sd = max(float(sigma_margin), 1e-6)

    # Global empirical vs Gaussian expected probabilities at ADJUSTED_MARGINS.
    global_excess: dict[int, float] = {}
    for m in ADJUSTED_MARGINS:
        emp_p = float(np.mean(reg_m_arr == m))
        exp_p = float(np.mean(norm.cdf((m + 0.5 - mu_vals) / sd) - norm.cdf((m - 0.5 - mu_vals) / sd)))
        global_excess[m] = emp_p - exp_p

    # Per |spread| bucket excess mass shrunk toward global excess.
    bucket_idx_arr = np.array([_bucket_index(abs(x), spread_buckets) for x in mu_vals], dtype=int)
    bucket_excess: dict[int, dict[int, float]] = {}
    bucket_counts: dict[int, int] = {}

    for b_idx in range(len(spread_buckets)):
        mask = bucket_idx_arr == b_idx
        n_b = int(mask.sum())
        bucket_counts[b_idx] = n_b
        if n_b == 0:
            bucket_excess[b_idx] = dict(global_excess)
            continue
        w = n_b / (n_b + max(float(shrinkage_k), 1e-6))
        m_b = reg_m_arr[mask]
        mu_b = mu_vals[mask]
        b_exc: dict[int, float] = {}
        for m in ADJUSTED_MARGINS:
            emp_p = float(np.mean(m_b == m))
            exp_p = float(np.mean(norm.cdf((m + 0.5 - mu_b) / sd) - norm.cdf((m - 0.5 - mu_b) / sd)))
            raw_delta = emp_p - exp_p
            b_exc[m] = w * raw_delta + (1.0 - w) * global_excess[m]
        bucket_excess[b_idx] = b_exc

    return DiscreteContinuousMarginPMF(
        sigma_margin=sd,
        max_margin=int(max_margin),
        spread_buckets=spread_buckets,
        bucket_excess=bucket_excess,
        global_excess=global_excess,
        bucket_counts=bucket_counts,
        n_fit_games=n_games,
    )


def _fallback_ot_points_pmf() -> dict[str, Any]:
    """Graceful fallback empirical OT points PMF if DuckDB is unavailable."""
    ot1_mean, ot1_std = 20.4, 6.2
    ot2_mean, ot2_std = 38.0, 9.0
    ot2_share = 0.114
    grid = np.arange(0, 66, dtype=int)
    p1 = norm.pdf(grid, loc=ot1_mean, scale=ot1_std)
    p2 = norm.pdf(grid, loc=ot2_mean, scale=ot2_std)
    probs = (1.0 - ot2_share) * p1 + ot2_share * p2
    probs = probs / probs.sum()
    return {
        "source": "fallback_nba_prior",
        "is_fallback": True,
        "sample_size_label": "fallback (no DB available; empirical NBA priors)",
        "n_total_games": 0,
        "n_ot_games": 0,
        "n_1ot_games": 0,
        "n_2ot_games": 0,
        "n_3ot_plus_games": 0,
        "ot_rate": 0.0515,
        "ot2_share": ot2_share,
        "reg_mean_total": 224.1,
        "reg_std_total": 19.7,
        "ot1_mean_total": 244.4,
        "ot1_std_total": 20.8,
        "ot1_added_points_mean": ot1_mean,
        "ot2_mean_total": 262.1,
        "ot2_std_total": 25.4,
        "ot2_added_points_mean": ot2_mean,
        "ot_added_points_mean": float(np.sum(grid * probs)),
        "ot_added_points_std": float(np.sqrt(np.sum(((grid - np.sum(grid * probs)) ** 2) * probs))),
        "points_pmf": {int(k): float(p) for k, p in zip(grid, probs)},
    }


def estimate_empirical_ot_points_pmf(db_path: str | Path | None = None) -> dict[str, Any]:
    """Read-only DuckDB query of completed OT games to build an empirical OT-points PMF.

    Note: `team_game_logs.min` in this warehouse stores game minutes (~48 regulation,
    53=1OT, 58=2OT, 63=3OT, 68=4OT). If a database stores summed player minutes
    (5*48=240), the threshold automatically switches to `min > 245.0`.
    """
    path = Path(db_path) if db_path is not None else DATA / "nba.duckdb"
    if not path.exists():
        return _fallback_ot_points_pmf()

    try:
        con = db(path, read_only=True)
        try:
            max_min = con.execute("SELECT MAX(min) FROM team_game_logs").fetchone()[0]
            if max_min is None:
                return _fallback_ot_points_pmf()
            is_player_sum = float(max_min) > 100.0
            ot1_lo = 245.0 if is_player_sum else 49.0
            ot2_lo = 270.0 if is_player_sum else 54.0
            ot3_lo = 295.0 if is_player_sum else 59.0
            min_floor = 235.0 if is_player_sum else 47.0

            df = con.execute(
                f"""
                SELECT
                    h.game_id,
                    h.min AS home_min,
                    (h.pts + a.pts) AS final_total,
                    CASE
                        WHEN h.min <= {ot1_lo} THEN 0
                        WHEN h.min <= {ot2_lo} THEN 1
                        WHEN h.min <= {ot3_lo} THEN 2
                        ELSE 3
                    END AS n_ot
                FROM team_game_logs h
                JOIN team_game_logs a ON a.game_id = h.game_id AND a.is_home = FALSE
                WHERE h.is_home = TRUE AND h.min >= {min_floor}
                """
            ).df()
        finally:
            con.close()
    except Exception:
        return _fallback_ot_points_pmf()

    if df.empty or int((df["n_ot"] >= 1).sum()) < 10:
        return _fallback_ot_points_pmf()

    reg = df[df["n_ot"] == 0]["final_total"].to_numpy(dtype=float)
    ot1 = df[df["n_ot"] == 1]["final_total"].to_numpy(dtype=float)
    ot2 = df[df["n_ot"] == 2]["final_total"].to_numpy(dtype=float)
    ot3 = df[df["n_ot"] >= 3]["final_total"].to_numpy(dtype=float)

    n_total = len(df)
    n_ot = int((df["n_ot"] >= 1).sum())
    n_1ot = len(ot1)
    n_2ot = len(ot2)
    n_3ot = len(ot3)
    ot_rate = float(n_ot / n_total)
    ot2_share = float((n_2ot + n_3ot) / n_ot)

    reg_mean = float(np.mean(reg)) if len(reg) > 0 else 224.0
    reg_std = float(np.std(reg, ddof=1)) if len(reg) > 1 else 19.7

    ot1_mean = float(np.mean(ot1)) if n_1ot > 0 else reg_mean + 20.4
    ot1_std = float(np.std(ot1, ddof=1)) if n_1ot > 1 else 20.8
    ot1_added = max(5.0, ot1_mean - reg_mean)

    ot2_mean = float(np.mean(ot2)) if n_2ot > 0 else reg_mean + 38.0
    ot2_std = float(np.std(ot2, ddof=1)) if n_2ot > 1 else 25.0
    ot2_added = max(10.0, ot2_mean - reg_mean)

    ot3_added = max(15.0, (float(np.mean(ot3)) - reg_mean) if n_3ot > 0 else 54.0)

    # Empirical smoothed mixture PMF of added OT points on integer grid [0, 65].
    grid = np.arange(0, 66, dtype=int)
    w1 = n_1ot / n_ot
    w2 = n_2ot / n_ot
    w3 = n_3ot / n_ot

    # Single-OT added points std is ~6.2 pts, 2OT ~9.0 pts, 3OT+ ~11.5 pts.
    pmf = w1 * norm.pdf(grid, loc=ot1_added, scale=6.2)
    if w2 > 0.0:
        pmf += w2 * norm.pdf(grid, loc=ot2_added, scale=9.0)
    if w3 > 0.0:
        pmf += w3 * norm.pdf(grid, loc=ot3_added, scale=11.5)
    pmf = np.clip(pmf, 0.0, None)
    pmf = pmf / float(pmf.sum())

    mean_added = float(np.sum(grid * pmf))
    std_added = float(np.sqrt(np.sum(((grid - mean_added) ** 2) * pmf)))

    return {
        "source": str(path),
        "is_fallback": False,
        "sample_size_label": f"n={n_ot} OT games ({n_1ot} 1OT, {n_2ot} 2OT, {n_3ot} 3OT+) out of {n_total} completed",
        "n_total_games": n_total,
        "n_ot_games": n_ot,
        "n_1ot_games": n_1ot,
        "n_2ot_games": n_2ot,
        "n_3ot_plus_games": n_3ot,
        "ot_rate": ot_rate,
        "ot2_share": ot2_share,
        "reg_mean_total": reg_mean,
        "reg_std_total": reg_std,
        "ot1_mean_total": ot1_mean,
        "ot1_std_total": ot1_std,
        "ot1_added_points_mean": ot1_added,
        "ot2_mean_total": ot2_mean,
        "ot2_std_total": ot2_std,
        "ot2_added_points_mean": ot2_added,
        "ot_added_points_mean": mean_added,
        "ot_added_points_std": std_added,
        "points_pmf": {int(k): float(p) for k, p in zip(grid, pmf)},
    }


def fit_empirical_ot_points_pmf_from_df(
    df: pd.DataFrame | None,
    *,
    mu_total_reg: np.ndarray | None = None,
    sigma_total_reg: float = 17.8,
    total_col: str = "total_pts",
    is_ot_col: str = "is_ot",
    min_ot_games: int = 10,
) -> dict[str, Any]:
    """Fit empirical OT added-points PMF strictly from an in-memory fold DataFrame (zero leakage)."""
    if df is None or len(df) == 0 or total_col not in df.columns or is_ot_col not in df.columns:
        return _fallback_ot_points_pmf()

    totals = pd.to_numeric(df[total_col], errors="coerce").to_numpy(dtype=float)
    is_ot = pd.to_numeric(df[is_ot_col], errors="coerce").fillna(0).to_numpy(dtype=int)
    valid = np.isfinite(totals)
    if mu_total_reg is not None:
        mu_arr = np.asarray(mu_total_reg, dtype=float)
        valid = valid & np.isfinite(mu_arr)
    else:
        reg_vals = totals[valid & (is_ot == 0)]
        reg_mean_fill = float(np.mean(reg_vals)) if len(reg_vals) > 0 else 224.0
        mu_arr = np.full(len(df), reg_mean_fill, dtype=float)

    ot_mask = valid & (is_ot == 1)
    n_ot = int(ot_mask.sum())
    n_total = int(valid.sum())
    if n_ot < min_ot_games or n_total == 0:
        return _fallback_ot_points_pmf()

    reg_vals = totals[valid & (is_ot == 0)]
    reg_mean = float(np.mean(reg_vals)) if len(reg_vals) > 0 else 224.0
    reg_std = float(np.std(reg_vals, ddof=1)) if len(reg_vals) > 1 else 19.7

    ot_excess = totals[ot_mask] - mu_arr[ot_mask]

    # Classify 1OT vs 2OT+ cleanly when game minutes (`min` or `home_min`) are present;
    # otherwise deconvolve the noisy regulation-residual mixture via 2-component EM
    # instead of a hard <31 cutoff (which truncates 1OT and inflates 2OT share).
    min_col = "min" if "min" in df.columns else ("home_min" if "home_min" in df.columns else None)
    if min_col is not None:
        mins = pd.to_numeric(df[min_col], errors="coerce").to_numpy(dtype=float)[ot_mask]
        valid_mins = np.isfinite(mins)
        if np.all(valid_mins) and len(mins) > 0:
            is_player_sum = float(np.max(mins)) > 100.0
            ot2_lo = 270.0 if is_player_sum else 54.0
            r2 = (mins > ot2_lo).astype(float)
            r1 = 1.0 - r2
        else:
            min_col = None

    if min_col is None:
        sd1 = float(np.hypot(sigma_total_reg, 6.2))
        sd2 = float(np.hypot(sigma_total_reg, 9.0))
        mu1, mu2, w2 = 20.4, 38.0, 0.114
        for _ in range(15):
            p1 = (1.0 - w2) * norm.pdf(ot_excess, loc=mu1, scale=sd1)
            p2 = w2 * norm.pdf(ot_excess, loc=mu2, scale=sd2)
            denom = np.maximum(p1 + p2, 1e-15)
            r2 = p2 / denom
            r1 = 1.0 - r2
            n1_eff = float(r1.sum())
            n2_eff = float(r2.sum())
            # Empirical-Bayes shrinkage toward NBA priors (k=15 for 1OT, k=20 for 2OT+)
            mu1 = float(np.clip((float(np.sum(r1 * ot_excess)) + 15.0 * 20.4) / (n1_eff + 15.0), 12.0, 28.0))
            mu2 = float(np.clip((float(np.sum(r2 * ot_excess)) + 20.0 * 38.0) / (n2_eff + 20.0), 28.0, 52.0))
            w2 = float(np.clip((n2_eff + 20.0 * 0.114) / (n_ot + 20.0), 0.04, 0.25))
    else:
        n1_eff = float(r1.sum())
        n2_eff = float(r2.sum())
        mu1 = float(np.clip((float(np.sum(r1 * ot_excess)) + 15.0 * 20.4) / (n1_eff + 15.0), 12.0, 28.0))
        mu2 = float(np.clip((float(np.sum(r2 * ot_excess)) + 20.0 * 38.0) / (n2_eff + 20.0), 28.0, 52.0))
        w2 = float(np.clip((n2_eff + 20.0 * 0.114) / (n_ot + 20.0), 0.04, 0.25))

    w1 = 1.0 - w2
    grid = np.arange(0, 66, dtype=int)
    pmf = w1 * norm.pdf(grid, loc=mu1, scale=6.2) + w2 * norm.pdf(grid, loc=mu2, scale=9.0)
    pmf = np.clip(pmf, 0.0, None)
    if pmf.sum() > 0:
        pmf = pmf / float(pmf.sum())
    fb = _fallback_ot_points_pmf()
    fb_arr = np.array([fb["points_pmf"][int(k)] for k in grid], dtype=float)
    pmf = 0.95 * pmf + 0.05 * fb_arr
    pmf = np.clip(pmf, 0.0, None)
    pmf = pmf / float(pmf.sum())

    mean_added = float(np.sum(grid * pmf))
    std_added = float(np.sqrt(np.sum(((grid - mean_added) ** 2) * pmf)))
    ot1_added = mu1
    ot2_added = mu2
    ot2_share = w2
    n_1ot_est = int(round(n1_eff))
    n_2ot_est = int(round(n2_eff))

    return {
        "source": "fold_empirical_df",
        "is_fallback": False,
        "sample_size_label": f"fold n={n_ot} OT games ({n_1ot_est} 1OT, {n_2ot_est} 2OT+) out of {n_total}",
        "n_total_games": n_total,
        "n_ot_games": n_ot,
        "n_1ot_games": n_1ot_est,
        "n_2ot_games": n_2ot_est,
        "n_3ot_plus_games": 0,
        "ot_rate": float(n_ot / n_total),
        "ot2_share": ot2_share,
        "reg_mean_total": reg_mean,
        "reg_std_total": reg_std,
        "ot1_mean_total": reg_mean + ot1_added,
        "ot1_std_total": 6.2,
        "ot1_added_points_mean": ot1_added,
        "ot2_mean_total": reg_mean + ot2_added,
        "ot2_std_total": 9.0,
        "ot2_added_points_mean": ot2_added,
        "ot_added_points_mean": mean_added,
        "ot_added_points_std": std_added,
        "points_pmf": {int(k): float(p) for k, p in zip(grid, pmf)},
    }


def ot_adjusted_win_prob(
    pregame_mu_margin: float,
    home_fouled_out_rapm: float = 0.0,
    away_fouled_out_rapm: float = 0.0,
    home_five_foul_starters: int = 0,
    away_five_foul_starters: int = 0,
    pregame_sigma_margin: float = 13.8,
) -> float:
    """5-minute OT-period home win probability with personal-foul carryover.

    Incorporates:
    - Base 5/48 scaled pregame team-strength margin.
    - Fouled-out star cliff: summed RAPM (pts/100 poss) of fouled-out players
      permanently unavailable for OT (positive = good player lost).
    - 5-foul starter penalty: starters carrying 5 fouls must defend conservatively
      and risk fouling out mid-OT (~0.28 pts per 5-foul starter over 5 min).
    - Foul-trouble bonus variance expansion.
    """
    ot_frac = 5.0 / 48.0
    mu_base = float(pregame_mu_margin) * ot_frac
    sigma_base = max(0.5, float(pregame_sigma_margin) * np.sqrt(ot_frac))

    # Fouled-out star cliff (replacement gap amplifies slightly in high-leverage OT).
    fo_diff = float(home_fouled_out_rapm) - float(away_fouled_out_rapm)
    delta_fo = -fo_diff * ot_frac * 1.15

    # 5-foul starter carryover penalty.
    f5_home = max(0, int(home_five_foul_starters))
    f5_away = max(0, int(away_five_foul_starters))
    delta_5f = -float(f5_home - f5_away) * 0.28

    mu_ot = mu_base + delta_fo + delta_5f

    # Bonus-foul / disrupted-lineup variance expansion.
    var_mult = (
        1.0
        + 0.04 * (abs(float(home_fouled_out_rapm)) + abs(float(away_fouled_out_rapm))) / 5.0
        + 0.03 * float(f5_home + f5_away)
    )
    sigma_ot = max(0.5, sigma_base * var_mult)

    return float(clip_prob(norm.cdf(mu_ot / sigma_ot)))


def wilson_ci(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if n <= 0:
        return 0.0, 1.0
    p = float(np.clip(k / n, 0.0, 1.0))
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = z * float(np.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def ot_calibration_by_bucket(
    df: pd.DataFrame,
    ot_col: str = "is_ot",
    p_ot_col: str = "p_ot",
    spread_col: str = "mu_margin",
    n_buckets: int = 6,
    min_bucket_games: int = 150,
) -> dict[str, Any]:
    """Gate 7a: OT probability calibration across |spread| buckets.

    Merges sparse buckets (< min_bucket_games, default 150), computes Wilson 95% CIs
    per bucket, and passes when pooled ECE < 0.02 and no populated bucket is off by > 2x.
    """
    if df is None or len(df) == 0:
        return {
            "ece": 0.0,
            "max_bucket_ratio": 1.0,
            "passed": False,
            "n_games": 0,
            "overall_pred_ot_rate": 0.0,
            "overall_actual_ot_rate": 0.0,
            "buckets": [],
        }

    work = df.copy()
    y = pd.to_numeric(work[ot_col], errors="coerce").to_numpy(dtype=float)
    p = pd.to_numeric(work[p_ot_col], errors="coerce").to_numpy(dtype=float)
    if spread_col in work.columns:
        abs_sp = np.abs(pd.to_numeric(work[spread_col], errors="coerce").to_numpy(dtype=float))
    else:
        abs_sp = p.copy()

    valid = np.isfinite(y) & np.isfinite(p) & np.isfinite(abs_sp)
    y = y[valid]
    p = p[valid]
    abs_sp = abs_sp[valid]
    n_total = len(y)
    if n_total == 0:
        return {
            "ece": 0.0,
            "max_bucket_ratio": 1.0,
            "passed": False,
            "n_games": 0,
            "overall_pred_ot_rate": 0.0,
            "overall_actual_ot_rate": 0.0,
            "buckets": [],
        }

    k = max(1, min(int(n_buckets), n_total))
    edges = np.quantile(abs_sp, np.linspace(0.0, 1.0, k + 1))
    edges = np.unique(edges)
    if len(edges) <= 1:
        bucket_ids = np.zeros(n_total, dtype=int)
    else:
        bucket_ids = np.digitize(abs_sp, edges[1:-1], right=False)

    # Merge sparse buckets (< min_bucket_games) into adjacent buckets when n_total >= min_bucket_games
    groups: list[np.ndarray] = [np.flatnonzero(bucket_ids == b) for b in sorted(set(bucket_ids.tolist()))]
    groups = [g for g in groups if len(g) > 0]
    if n_total >= min_bucket_games:
        while len(groups) > 1:
            sizes = [len(g) for g in groups]
            min_idx = int(np.argmin(sizes))
            if sizes[min_idx] >= min_bucket_games:
                break
            # Merge with smaller adjacent neighbor
            if min_idx == 0:
                target = 1
            elif min_idx == len(groups) - 1:
                target = len(groups) - 2
            else:
                target = min_idx - 1 if sizes[min_idx - 1] <= sizes[min_idx + 1] else min_idx + 1
            lo_i, hi_i = min(min_idx, target), max(min_idx, target)
            merged = np.concatenate([groups[lo_i], groups[hi_i]])
            groups = groups[:lo_i] + [merged] + groups[hi_i + 1 :]

    buckets: list[dict[str, Any]] = []
    ece = 0.0
    max_ratio = 1.0

    for b, idx_arr in enumerate(groups):
        n_b = int(len(idx_arr))
        if n_b == 0:
            continue
        pred_rate = float(np.mean(p[idx_arr]))
        k_ot = float(np.sum(y[idx_arr]))
        actual_rate = float(k_ot / n_b)
        ci_low, ci_high = wilson_ci(k_ot, n_b)
        abs_err = abs(actual_rate - pred_rate)
        ece += (n_b / n_total) * abs_err

        if pred_rate > 1e-6 and actual_rate > 1e-6:
            ratio = actual_rate / pred_rate
            symmetric_ratio = max(ratio, 1.0 / ratio)
        elif pred_rate <= 1e-6 and actual_rate <= 1e-6:
            ratio = 1.0
            symmetric_ratio = 1.0
        else:
            ratio = float("inf")
            symmetric_ratio = float("inf")

        if n_b >= 20:
            max_ratio = max(max_ratio, symmetric_ratio)

        buckets.append(
            {
                "bucket": int(b),
                "spread_min": float(np.min(abs_sp[idx_arr])),
                "spread_max": float(np.max(abs_sp[idx_arr])),
                "n": n_b,
                "n_ot": int(round(k_ot)),
                "pred_ot_rate": pred_rate,
                "actual_ot_rate": actual_rate,
                "wilson_ci_low": ci_low,
                "wilson_ci_high": ci_high,
                "pred_in_wilson_ci": bool(ci_low <= pred_rate <= ci_high),
                "abs_err": abs_err,
                "ratio": ratio,
            }
        )

    passed = bool((ece < 0.02) and (max_ratio <= 2.0))
    return {
        "ece": float(ece),
        "max_bucket_ratio": float(max_ratio),
        "passed": passed,
        "n_games": n_total,
        "overall_pred_ot_rate": float(np.mean(p)),
        "overall_actual_ot_rate": float(np.mean(y)),
        "buckets": buckets,
    }


def tight_spread_under_calibration(
    df: pd.DataFrame,
    tight_threshold: float = 4.0,
) -> dict[str, Any]:
    """Gate 7c: Under-rate calibration on tight-spread games (|spread| <= tight_threshold)."""
    if df is None or len(df) == 0:
        return {
            "n_tight_games": 0,
            "tight_threshold": float(tight_threshold),
            "pred_under_rate": 0.0,
            "actual_under_rate": 0.0,
            "under_bias": 0.0,
            "abs_under_bias": 0.0,
            "ot_rate_tight": 0.0,
            "brier_under": None,
            "passed": False,
        }

    work = df.copy()

    # Resolve spread column (include m1_mu_margin so eval_df is actually filtered!).
    n_total_input = len(work)
    spread_col = None
    for cand in ("m1_mu_margin", "mu_margin", "spread", "closing_spread", "close_spread", "abs_spread"):
        if cand in work.columns:
            spread_col = cand
            break
    if spread_col is not None:
        abs_sp = np.abs(pd.to_numeric(work[spread_col], errors="coerce"))
        tight = work[abs_sp <= float(tight_threshold)].copy()
    else:
        tight = work.copy()

    n_tight = len(tight)
    if n_total_input >= 100 and spread_col is not None:
        max_abs_sp = float(np.nanmax(abs_sp)) if len(abs_sp) > 0 and np.any(np.isfinite(abs_sp)) else 0.0
        tight_sanity_ok = bool((n_tight < 0.45 * n_total_input) or (max_abs_sp <= float(tight_threshold)))
    elif n_total_input >= 100:
        tight_sanity_ok = False
    else:
        tight_sanity_ok = True
    if n_tight == 0:
        return {
            "n_tight_games": 0,
            "tight_threshold": float(tight_threshold),
            "pred_under_rate": 0.0,
            "actual_under_rate": 0.0,
            "under_bias": 0.0,
            "abs_under_bias": 0.0,
            "ot_rate_tight": 0.0,
            "brier_under": None,
            "passed": False,
        }

    # Resolve actual under indicator.
    if "went_under" in tight.columns:
        y_under = pd.to_numeric(tight["went_under"], errors="coerce").to_numpy(dtype=float)
    elif "final_total" in tight.columns:
        ft = pd.to_numeric(tight["final_total"], errors="coerce").to_numpy(dtype=float)
        line_col = None
        for cand in ("total_line", "line", "exp_total", "mu_total"):
            if cand in tight.columns:
                line_col = cand
                break
        if line_col is not None:
            ln = pd.to_numeric(tight[line_col], errors="coerce").to_numpy(dtype=float)
        else:
            ln = np.full(n_tight, float(np.nanmedian(ft)))
        y_under = (ft < ln).astype(float)
    else:
        y_under = np.zeros(n_tight, dtype=float)

    # Resolve predicted under probability.
    if "p_under" in tight.columns:
        p_under = pd.to_numeric(tight["p_under"], errors="coerce").to_numpy(dtype=float)
    elif "fair_under_prob" in tight.columns:
        p_under = pd.to_numeric(tight["fair_under_prob"], errors="coerce").to_numpy(dtype=float)
    elif "p_over" in tight.columns:
        p_under = 1.0 - pd.to_numeric(tight["p_over"], errors="coerce").to_numpy(dtype=float)
    elif "fair_over_prob" in tight.columns:
        p_under = 1.0 - pd.to_numeric(tight["fair_over_prob"], errors="coerce").to_numpy(dtype=float)
    else:
        p_under = np.full(n_tight, 0.5, dtype=float)

    valid = np.isfinite(y_under) & np.isfinite(p_under)
    y_under = y_under[valid]
    p_under = p_under[valid]
    if len(y_under) == 0:
        return {
            "n_tight_games": 0,
            "tight_threshold": float(tight_threshold),
            "pred_under_rate": 0.0,
            "actual_under_rate": 0.0,
            "under_bias": 0.0,
            "abs_under_bias": 0.0,
            "ot_rate_tight": 0.0,
            "brier_under": None,
            "passed": False,
        }

    pred_rate = float(np.mean(p_under))
    actual_rate = float(np.mean(y_under))
    bias = actual_rate - pred_rate
    brier = float(np.mean((y_under - p_under) ** 2))
    ot_rate_tight = (
        float(np.mean(pd.to_numeric(tight["is_ot"], errors="coerce").fillna(0.0)))
        if "is_ot" in tight.columns
        else 0.0
    )

    return {
        "n_tight_games": int(len(y_under)),
        "n_total_input": int(n_total_input),
        "spread_col_used": spread_col,
        "tight_sanity_ok": bool(tight_sanity_ok),
        "tight_threshold": float(tight_threshold),
        "pred_under_rate": pred_rate,
        "actual_under_rate": actual_rate,
        "under_bias": bias,
        "abs_under_bias": abs(bias),
        "ot_rate_tight": ot_rate_tight,
        "brier_under": brier,
        "passed": bool(abs(bias) < 0.03 and tight_sanity_ok),
    }


ALT_TOTAL_LINES: tuple[float, ...] = (235.5, 245.5, 255.5, 265.5)


def conditional_total_tail_calibration(
    df: pd.DataFrame,
    *,
    alt_lines: tuple[float, ...] = ALT_TOTAL_LINES,
    spread_buckets: tuple[tuple[float, float], ...] = DEFAULT_SPREAD_BUCKETS,
    min_events: int = 30,
    min_cell_games: int = 30,
    sigma_total_reg: float = 17.8,
    ot_points_pmf: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Gate 7c: Conditional (spread_bucket x line_distance) bins vs empirical frequencies."""
    if df is None or len(df) == 0:
        return {"passed": False, "n_games": 0, "cells": [], "populated_cells": 0, "max_abs_err": None}

    total_col = next((c for c in ("total_pts", "final_total") if c in df.columns), None)
    mu_col = next((c for c in ("m1_mu_total_reg", "mu_total_reg", "close_total") if c in df.columns), None)
    spread_col = next((c for c in ("m1_mu_margin", "mu_margin", "close_spread", "spread") if c in df.columns), None)
    pot_col = next((c for c in ("m1_p_ot", "p_ot") if c in df.columns), None)

    if total_col is None or mu_col is None:
        return {"passed": False, "n_games": 0, "cells": [], "populated_cells": 0, "max_abs_err": None}

    totals = pd.to_numeric(df[total_col], errors="coerce").to_numpy(dtype=float)
    mu_tot = pd.to_numeric(df[mu_col], errors="coerce").to_numpy(dtype=float)
    abs_sp = (
        np.abs(pd.to_numeric(df[spread_col], errors="coerce").fillna(0.0).to_numpy(dtype=float))
        if spread_col is not None
        else np.zeros(len(df), dtype=float)
    )
    p_ot = (
        np.clip(pd.to_numeric(df[pot_col], errors="coerce").fillna(0.055).to_numpy(dtype=float), 0.0, 0.5)
        if pot_col is not None
        else np.full(len(df), 0.055, dtype=float)
    )

    valid = np.isfinite(totals) & np.isfinite(mu_tot)
    totals = totals[valid]
    mu_tot = mu_tot[valid]
    abs_sp = abs_sp[valid]
    p_ot = p_ot[valid]
    if len(totals) == 0:
        return {"passed": False, "n_games": 0, "cells": [], "populated_cells": 0, "max_abs_err": None}

    used_fallback_pmf = ot_points_pmf is None or not ot_points_pmf.get("points_pmf")
    pmf_src = _fallback_ot_points_pmf()["points_pmf"] if used_fallback_pmf else ot_points_pmf["points_pmf"]
    pts_grid = np.array(sorted(pmf_src.keys()), dtype=float)
    pts_probs = np.array([pmf_src[int(k)] for k in pts_grid], dtype=float)
    pts_probs = pts_probs / pts_probs.sum()

    b_idx_arr = np.array([_bucket_index(x, spread_buckets) for x in abs_sp], dtype=int)
    cells: list[dict[str, Any]] = []
    populated_errs: list[float] = []
    all_cells_ok = True

    for b_idx, (lo, hi) in enumerate(spread_buckets):
        mask = b_idx_arr == b_idx
        n_b = int(mask.sum())
        if n_b == 0:
            continue
        tot_b = totals[mask]
        mu_b = mu_tot[mask]
        pot_b = p_ot[mask]
        for line in alt_lines:
            y_over = (tot_b > float(line)).astype(float)
            n_ev = int(y_over.sum())
            emp_freq = float(np.mean(y_over))
            p_reg = 1.0 - norm.cdf((float(line) - mu_b) / sigma_total_reg)
            p_ot_over = (1.0 - norm.cdf((float(line) - (mu_b[:, None] + pts_grid[None, :])) / sigma_total_reg)) @ pts_probs
            pred_freq = float(np.mean((1.0 - pot_b) * p_reg + pot_b * p_ot_over))
            ci_lo, ci_hi = wilson_ci(n_ev, n_b)
            abs_err = abs(emp_freq - pred_freq)
            rel_err = abs_err / max(emp_freq, 1e-6)
            in_ci = bool(ci_lo <= pred_freq <= ci_hi)
            sufficient = bool((n_b >= min_cell_games) and (n_ev >= min_events))
            cell_ok = bool(in_ci or rel_err < 0.25) if sufficient else True
            if sufficient:
                populated_errs.append(abs_err)
                all_cells_ok = all_cells_ok and cell_ok
            cells.append(
                {
                    "spread_bucket": f"[{lo}, {hi})",
                    "alt_line": float(line),
                    "mean_line_distance": float(np.mean(float(line) - mu_b)),
                    "n": n_b,
                    "n_events": n_ev,
                    "sufficient_events": sufficient,
                    "pred_over_rate": pred_freq,
                    "actual_over_rate": emp_freq,
                    "wilson_ci_low": ci_lo,
                    "wilson_ci_high": ci_hi,
                    "pred_in_wilson_ci": in_ci,
                    "rel_err": rel_err,
                    "cell_ok": cell_ok,
                    "abs_err": abs_err,
                }
            )

    max_err = float(max(populated_errs)) if populated_errs else None
    # Empty bins = FAIL (no vacuous passes!)
    passed = bool(len(populated_errs) > 0 and all_cells_ok)
    return {
        "passed": passed,
        "used_fallback_pmf": bool(used_fallback_pmf),
        "n_games": int(len(totals)),
        "populated_cells": int(len(populated_errs)),
        "max_abs_err": max_err,
        "cells": cells,
    }


__all__ = [
    "ADJUSTED_MARGINS",
    "ALT_TOTAL_LINES",
    "DEFAULT_SPREAD_BUCKETS",
    "DiscreteContinuousMarginPMF",
    "conditional_total_tail_calibration",
    "estimate_empirical_ot_points_pmf",
    "fit_empirical_ot_points_pmf_from_df",
    "fit_margin_pmf_model",
    "load_margin_games_from_duckdb",
    "ot_adjusted_win_prob",
    "ot_calibration_by_bucket",
    "tight_spread_under_calibration",
    "wilson_ci",
]
