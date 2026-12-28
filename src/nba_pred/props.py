"""Walk-forward Player Props feature builder, TimesFM XReg + 9-Quantile CDF engine, and OOS evaluator."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from nba_lab.core import DATA, db
from nba_pred.audit import brier_score, expected_calibration_error, log_loss
from nba_pred.simulator import build_player_prop_pmf, simulate_game_possessions
from nba_pred.timesfm_primitives import PooledXRegQuantileForecaster

PROP_BASE_COVARIATES = [
    "is_home_num",
    "delta_vacant_minutes",
    "opp_def_rating_ema10",
    "expected_game_pace",
    "expected_team_ortg",
    "rest_hours",
    "is_b2b_num",
    "player_rest_days",
    "games_in_4d",
    "is_playoff",
    "games_prior",
    "min_ema",
    "min_std",
    "pts_pm_ema",
    "reb_pm_ema",
    "ast_pm_ema",
    "fg3m_pm_ema",
    "pf_pm_ema",
    "usg_pct_ema",
    "fga_ema",
]

PROP_XREG_CORE = [
    "is_home_num",
    "delta_vacant_minutes",
    "opp_def_rating_ema10",
    "expected_game_pace",
    "expected_team_ortg",
    "rest_hours",
    "is_b2b_num",
    "player_rest_days",
    "is_playoff",
    "min_ema",
    "min_std",
]

_PROP_TARGETS = (
    ("pts", "pts_ema", "pts_std", 3.0, 0.12),
    ("pra", "pra_ema", "pra_std", 4.0, 0.12),
    ("min", "min_ema", "min_std", 2.5, 0.0),
)


def _prop_model_cols(target: str) -> tuple[list[str], list[str]]:
    xreg_cols = list(dict.fromkeys(PROP_XREG_CORE + [f"{target}_trend_5_30", "min_trend_5_30", f"{target}_roll_ema_gap"]))
    feat_cols = list(
        dict.fromkeys(
            PROP_BASE_COVARIATES
            + xreg_cols
            + [
                f"{target}_ema",
                f"{target}_ema5",
                f"{target}_ema30",
                f"{target}_std",
                f"{target}_roll20_mean",
                f"{target}_roll20_std",
                f"{target}_lag1",
                "min_ema5",
            ]
        )
    )
    return xreg_cols, feat_cols


def make_prop_forecaster(target: str) -> PooledXRegQuantileForecaster:
    """Create configured TimesFM XReg + 9-Quantile forecaster for `pts`, `pra`, or `min`."""
    meta = {t: (ema, emp_w) for t, ema, _std, _fl, emp_w in _PROP_TARGETS}
    if target not in meta:
        raise ValueError(f"Unsupported prop target: {target}")
    ema_col, emp_w = meta[target]
    xreg_cols, feat_cols = _prop_model_cols(target)
    return PooledXRegQuantileForecaster(
        target_col=target,
        ema_col=ema_col,
        xreg_cols=xreg_cols,
        feature_cols=feat_cols,
        emp_blend_weight=emp_w,
    )


def _compute_player_rolling_columns(plogs: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly lagged masked-causal player stats (no DNP linear interpolation)."""
    df = plogs.sort_values(["player_id", "game_date", "game_id"]).reset_index(drop=True)
    safe_min = df["min"].clip(lower=1.0)
    df["pts_pm"] = df["pts"] / safe_min
    df["reb_pm"] = df["reb"] / safe_min
    df["ast_pm"] = df["ast"] / safe_min
    df["fg3m_pm"] = df["fg3m"] / safe_min
    df["pf_pm"] = df["pf"] / safe_min
    df["pra"] = df["pts"] + df["reb"] + df["ast"]

    grp = df.groupby("player_id", sort=False)
    df["games_prior"] = grp.cumcount()
    gdates = pd.to_datetime(df["game_date"])
    df["player_rest_days"] = gdates.groupby(df["player_id"]).diff().dt.days.fillna(5.0).clip(1.0, 14.0)

    pid_idx = df["player_id"]
    for col, span in [
        ("min", 10),
        ("pts", 12),
        ("reb", 12),
        ("ast", 12),
        ("fg3m", 12),
        ("pra", 12),
        ("pts_pm", 15),
        ("reb_pm", 15),
        ("ast_pm", 15),
        ("fg3m_pm", 15),
        ("pf_pm", 15),
        ("usg_pct", 12),
        ("fga", 12),
    ]:
        s = grp[col].shift(1)
        sg = s.groupby(pid_idx)
        df[f"{col}_ema"] = sg.ewm(span=span, min_periods=3).mean().reset_index(level=0, drop=True)
        df[f"{col}_std"] = sg.rolling(15, min_periods=5).std().reset_index(level=0, drop=True)
        if col in ("min", "pts", "pra"):
            df[f"{col}_ema5"] = sg.ewm(span=5, min_periods=2).mean().reset_index(level=0, drop=True)
            df[f"{col}_ema30"] = sg.ewm(span=30, min_periods=3).mean().reset_index(level=0, drop=True)
            df[f"{col}_roll20_mean"] = sg.rolling(20, min_periods=5).mean().reset_index(level=0, drop=True)
            df[f"{col}_roll20_std"] = sg.rolling(20, min_periods=5).std().reset_index(level=0, drop=True)
            df[f"{col}_lag1"] = s
            df[f"{col}_trend_5_30"] = df[f"{col}_ema5"] - df[f"{col}_ema30"]
            df[f"{col}_roll_ema_gap"] = df[f"{col}_roll20_mean"] - df[f"{col}_ema"]
    return df


def build_player_prop_features(min_season: int = 2023, min_avg_minutes: float = 16.0) -> pd.DataFrame:
    """Build strictly lagged point-in-time player prop features joined with team vacant minutes and ASOF covariates."""
    con = db(DATA / "nba.duckdb", read_only=True)
    plogs = con.execute(
        """
        SELECT p.game_id, p.season, p.game_date, p.player_id, COALESCE(dp.full_name, p.player_id) AS player_name,
               p.team_id, p.opp_team_id, COALESCE(p.is_home, p.team_id = g.home_team_id) AS is_home,
               p.min, p.pts, p.reb, p.ast, p.fg3m, p.pf, p.usg_pct, p.fga,
               g.scheduled_start, g.game_type
        FROM player_game_logs p
        JOIN games g ON g.game_id = p.game_id
        LEFT JOIN dim_players dp ON dp.player_id = p.player_id
        WHERE p.season >= ?
          AND p.min > 0
          AND COALESCE(g.game_type, 'regular_season') IN ('regular_season', 'playoffs', 'play_in', 'nba_cup')
        ORDER BY p.player_id, p.game_date, p.game_id
        """,
        [min_season - 1],
    ).df()

    tlogs = con.execute(
        """
        SELECT t.game_id, t.team_id, t.game_date, t.off_rating, t.def_rating, t.pace
        FROM team_game_logs t
        JOIN games g ON g.game_id = t.game_id
        WHERE t.season >= ?
          AND COALESCE(g.game_type, 'regular_season') IN ('regular_season', 'playoffs', 'play_in', 'nba_cup')
        ORDER BY t.team_id, t.game_date, t.game_id
        """,
        [min_season - 1],
    ).df()

    travel = con.execute(
        """
        SELECT game_id, team_id, rest_hours, is_b2b, games_in_4d
        FROM travel_context
        WHERE known_at IS NOT NULL
        """
    ).df()

    # Compute vacant teammate minutes strictly from ASOF availability (known_at <= scheduled_start - 60m)
    vacant = con.execute(
        """
        WITH game_cutoffs AS (
            SELECT game_id, season, scheduled_start - INTERVAL '60 minutes' AS decision_time
            FROM games
            WHERE season >= ? AND scheduled_start IS NOT NULL
        ), latest_avail AS (
            SELECT a.game_id, a.player_id, a.team_id, a.status,
                   ROW_NUMBER() OVER (PARTITION BY a.game_id, a.player_id ORDER BY a.known_at DESC, a.record_id) AS rn
            FROM availability a
            JOIN game_cutoffs gc ON gc.game_id = a.game_id
            WHERE a.known_at IS NOT NULL AND a.known_at <= gc.decision_time
        ), player_prior_min AS (
            SELECT player_id, season, AVG(min) AS avg_min
            FROM player_game_logs
            WHERE season >= ? AND min > 0
            GROUP BY player_id, season
        )
        SELECT la.game_id, la.team_id,
               SUM(COALESCE(pm.avg_min, 18.0) * CASE
                   WHEN LOWER(la.status) IN ('out', 'suspension') THEN 1.0
                   WHEN LOWER(la.status) = 'doubtful' THEN 0.75
                   WHEN LOWER(la.status) = 'questionable' THEN 0.25
                   ELSE 0.0 END) AS vacant_team_minutes
        FROM latest_avail la
        JOIN game_cutoffs gc ON gc.game_id = la.game_id
        LEFT JOIN player_prior_min pm ON pm.player_id = la.player_id AND pm.season = gc.season - 1
        WHERE la.rn = 1
        GROUP BY la.game_id, la.team_id
        """,
        [min_season, min_season - 1],
    ).df()
    con.close()

    if plogs.empty:
        return plogs

    plogs = _compute_player_rolling_columns(plogs)

    # Strictly lagged team & opponent ratings/pace
    if not tlogs.empty:
        tlogs = tlogs.sort_values(["team_id", "game_date", "game_id"]).reset_index(drop=True)
        for col in ("off_rating", "def_rating", "pace"):
            s = tlogs.groupby("team_id")[col].shift(1)
            tlogs[f"team_{col}_ema10"] = s.groupby(tlogs["team_id"]).ewm(span=10, min_periods=1).mean().reset_index(level=0, drop=True)
        team_feats = tlogs[["game_id", "team_id", "team_off_rating_ema10", "team_def_rating_ema10", "team_pace_ema10"]]
        opp_feats = team_feats.rename(
            columns={
                "team_id": "opp_team_id",
                "team_off_rating_ema10": "opp_off_rating_ema10",
                "team_def_rating_ema10": "opp_def_rating_ema10",
                "team_pace_ema10": "opp_pace_ema10",
            }
        )
        plogs = plogs.merge(team_feats, on=["game_id", "team_id"], how="left")
        plogs = plogs.merge(opp_feats, on=["game_id", "opp_team_id"], how="left")
    else:
        for c in ("team_off_rating_ema10", "opp_def_rating_ema10", "team_pace_ema10", "opp_pace_ema10"):
            plogs[c] = np.nan

    if not travel.empty:
        plogs = plogs.merge(travel, on=["game_id", "team_id"], how="left")
    else:
        plogs["rest_hours"] = 48.0
        plogs["is_b2b"] = False
        plogs["games_in_4d"] = 1.0

    if not vacant.empty:
        plogs = plogs.merge(vacant, on=["game_id", "team_id"], how="left")
    else:
        plogs["vacant_team_minutes"] = 0.0
    plogs["vacant_team_minutes"] = plogs["vacant_team_minutes"].fillna(0.0)

    # Center vacant minutes against the team's own trailing 10-game baseline
    team_vac_baseline = (
        plogs[["game_id", "team_id", "game_date", "vacant_team_minutes"]]
        .drop_duplicates()
        .sort_values(["team_id", "game_date", "game_id"])
        .reset_index(drop=True)
    )
    tv_s = team_vac_baseline.groupby("team_id")["vacant_team_minutes"].shift(1)
    team_vac_baseline["team_vacant_ema"] = (
        tv_s.groupby(team_vac_baseline["team_id"]).ewm(span=10, min_periods=1).mean().reset_index(level=0, drop=True)
        .fillna(team_vac_baseline["vacant_team_minutes"].median())
    )
    plogs = plogs.merge(team_vac_baseline[["game_id", "team_id", "team_vacant_ema"]], on=["game_id", "team_id"], how="left")
    plogs["delta_vacant_minutes"] = (plogs["vacant_team_minutes"] - plogs["team_vacant_ema"]).clip(lower=-12.0, upper=36.0)

    plogs["is_home_num"] = plogs["is_home"].fillna(True).astype(float)
    plogs["is_b2b_num"] = plogs["is_b2b"].fillna(False).astype(float)
    plogs["rest_hours"] = plogs["rest_hours"].fillna(48.0).clip(upper=144.0)
    plogs["games_in_4d"] = plogs["games_in_4d"].fillna(1.0)
    plogs["opp_def_rating_ema10"] = plogs["opp_def_rating_ema10"].fillna(113.0)
    plogs["opp_pace_ema10"] = plogs["opp_pace_ema10"].fillna(99.0)
    plogs["team_pace_ema10"] = plogs["team_pace_ema10"].fillna(99.0)
    plogs["team_off_rating_ema10"] = plogs["team_off_rating_ema10"].fillna(113.0)
    plogs["expected_game_pace"] = 0.5 * (plogs["team_pace_ema10"] + plogs["opp_pace_ema10"])
    plogs["expected_team_ortg"] = 0.5 * (plogs["team_off_rating_ema10"] + plogs["opp_def_rating_ema10"])
    plogs["is_playoff"] = (plogs["game_type"] == "playoffs").astype(float)

    out = plogs[(plogs["season"] >= min_season) & (plogs["games_prior"] >= 10) & (plogs["min_ema"] >= min_avg_minutes)].copy()
    return (
        out.dropna(subset=["min_ema", "pts_pm_ema", "pts_std", "pra_std", "min_std"])
        .sort_values(["game_date", "game_id", "player_id"])
        .reset_index(drop=True)
    )


def build_upcoming_player_snapshots(
    player_ids: list[str],
    *,
    as_of_date: str,
    is_home: bool,
    opp_def_rating_ema10: float,
    expected_game_pace: float,
    expected_team_ortg: float,
    rest_hours: float,
    is_b2b: bool,
    delta_vacant_minutes: float,
    is_playoff: bool = False,
    min_season: int = 2025,
) -> pd.DataFrame:
    """Build point-in-time feature rows prior to `as_of_date` for upcoming slate scoring."""
    if not player_ids:
        return pd.DataFrame()
    con = db(DATA / "nba.duckdb", read_only=True)
    placeholders = ", ".join(["?"] * len(player_ids))
    plogs = con.execute(
        f"""
        SELECT p.game_id, p.season, p.game_date, p.player_id, COALESCE(dp.full_name, p.player_id) AS player_name,
               p.team_id, p.opp_team_id, p.is_home, p.min, p.pts, p.reb, p.ast, p.fg3m, p.pf, p.usg_pct, p.fga
        FROM player_game_logs p
        LEFT JOIN dim_players dp ON dp.player_id = p.player_id
        WHERE p.player_id IN ({placeholders})
          AND p.season >= ?
          AND p.game_date < ?::DATE
          AND p.min > 0
        ORDER BY p.player_id, p.game_date, p.game_id
        """,
        [*player_ids, min_season - 1, as_of_date],
    ).df()
    con.close()
    if plogs.empty:
        return plogs

    # Append one unplayed placeholder row per player so shift(1) produces exact latest lagged EMA/rolling state
    latest = plogs.groupby("player_id", as_index=False).last()
    placeholders_df = latest.copy()
    placeholders_df["game_id"] = "UPCOMING"
    placeholders_df["game_date"] = pd.to_datetime(as_of_date)
    placeholders_df["min"] = np.nan
    placeholders_df["pts"] = np.nan
    placeholders_df["reb"] = np.nan
    placeholders_df["ast"] = np.nan
    placeholders_df["fg3m"] = np.nan
    placeholders_df["pf"] = np.nan
    placeholders_df["usg_pct"] = np.nan
    placeholders_df["fga"] = np.nan
    combined = pd.concat([plogs, placeholders_df], ignore_index=True)
    rolled = _compute_player_rolling_columns(combined)
    snap = rolled[rolled["game_id"] == "UPCOMING"].copy()
    if snap.empty:
        return snap

    snap["is_home_num"] = 1.0 if is_home else 0.0
    snap["delta_vacant_minutes"] = float(np.clip(delta_vacant_minutes, -12.0, 36.0))
    snap["opp_def_rating_ema10"] = float(opp_def_rating_ema10)
    snap["expected_game_pace"] = float(expected_game_pace)
    snap["expected_team_ortg"] = float(expected_team_ortg)
    snap["rest_hours"] = float(np.clip(rest_hours, 12.0, 144.0))
    snap["is_b2b_num"] = 1.0 if is_b2b else 0.0
    snap["games_in_4d"] = 2.0 if is_b2b else 1.0
    snap["is_playoff"] = 1.0 if is_playoff else 0.0
    return snap.reset_index(drop=True)


def fit_production_prop_models(min_season: int = 2021) -> dict[str, PooledXRegQuantileForecaster]:
    """Fit full-history TimesFM XReg + 9-Quantile models for `pts`, `pra`, and `min`."""
    df = build_player_prop_features(min_season=min_season)
    if df.empty:
        return {}
    return {target: make_prop_forecaster(target).fit(df) for target, *_ in _PROP_TARGETS}


def detect_bimodal_role(recent_logs: pd.DataFrame, recent_games: int = 12) -> dict[str, object]:
    """Flag role players with large bench<->starter swings where lagged EMAs mislead."""
    if recent_logs is None or recent_logs.empty:
        return {"is_bimodal": False, "min_std": 0.0, "pts_std": 0.0, "min_mean": 0.0}
    sub = recent_logs.tail(int(recent_games))
    min_s = pd.to_numeric(sub["min"], errors="coerce").dropna() if "min" in sub.columns else pd.Series(dtype=float)
    pts_s = pd.to_numeric(sub["pts"], errors="coerce").dropna() if "pts" in sub.columns else pd.Series(dtype=float)
    min_std = float(min_s.std(ddof=1)) if len(min_s) > 1 else 0.0
    pts_std = float(pts_s.std(ddof=1)) if len(pts_s) > 1 else 0.0
    min_mean = float(min_s.mean()) if len(min_s) > 0 else 0.0
    is_bimodal = bool(((min_std > 7.5) or (pts_std > 9.0)) and (min_mean < 31.0))
    # Continuous role-swing shrinkage weight (replaces hard cliff for borderline players like min_std=7.0)
    disp_score = max((min_std - 4.0) / 4.0, (pts_std - 5.0) / 5.0)
    role_weight = float(np.clip(disp_score, 0.0, 1.0)) if min_mean < 32.0 else float(np.clip(0.5 * disp_score, 0.0, 0.5))
    return {
        "is_bimodal": is_bimodal,
        "role_weight": round(role_weight, 4),
        "min_std": round(min_std, 2),
        "pts_std": round(pts_std, 2),
        "min_mean": round(min_mean, 2),
    }


def predict_prop_prob_over(
    model: PooledXRegQuantileForecaster,
    snap_row: pd.DataFrame,
    line: float,
    recent_logs: pd.DataFrame | None = None,
    *,
    target: str = "pts",
    starter_min_threshold: float = 28.0,
) -> dict[str, Any]:
    """Predict P(target > line) with continuous bimodal shrinkage & script-conditioned rate × minutes.

    Computes ``rate | script`` and ``minutes | script`` separately for starter (``min >= 28``)
    and bench (``min < 28``) scripts, mixes the resulting CDF probabilities by recent start
    frequency, and shrinks smoothly toward that two-script mixture using ``role_weight``
    (max blend 0.65) instead of a hard binary cutoff. Does NOT average quantiles.
    """
    from scipy.stats import norm

    p_base = float(np.clip(model.predict_prob_over(snap_row, np.array([float(line)]))[0], 0.01, 0.99))
    bimodal = detect_bimodal_role(recent_logs if recent_logs is not None else pd.DataFrame())
    role_w = float(bimodal.get("role_weight", 0.0))
    if role_w <= 0.05 or recent_logs is None or recent_logs.empty:
        return {
            "p_over": p_base,
            "is_bimodal": bool(bimodal.get("is_bimodal", False)),
            "role_weight": role_w,
            "p_base": p_base,
            "bimodal_info": bimodal,
            "mixture_applied": False,
        }

    sub = recent_logs.tail(12).copy()
    if target == "pra":
        vals = (
            pd.to_numeric(sub.get("pts"), errors="coerce").fillna(0.0)
            + pd.to_numeric(sub.get("reb"), errors="coerce").fillna(0.0)
            + pd.to_numeric(sub.get("ast"), errors="coerce").fillna(0.0)
        )
    else:
        vals = pd.to_numeric(sub.get(target), errors="coerce")
    mins = pd.to_numeric(sub.get("min"), errors="coerce")
    valid = vals.notna() & mins.notna() & (mins > 0)
    vals = vals[valid]
    mins = mins[valid]
    if len(vals) < 6:
        return {
            "p_over": p_base,
            "is_bimodal": bool(bimodal.get("is_bimodal", False)),
            "role_weight": role_w,
            "p_base": p_base,
            "bimodal_info": bimodal,
            "mixture_applied": False,
        }

    starter_mask = mins >= starter_min_threshold
    bench_mask = ~starter_mask
    if starter_mask.sum() < 2 or bench_mask.sum() < 2:
        return {
            "p_over": p_base,
            "is_bimodal": bool(bimodal.get("is_bimodal", False)),
            "role_weight": role_w,
            "p_base": p_base,
            "bimodal_info": bimodal,
            "mixture_applied": False,
        }

    # Condition BOTH rate AND minutes on the SAME script (fixes bench-rate * starter-minutes bug)
    def _script_dist(v_s: pd.Series, m_s: pd.Series, min_sd_floor: float) -> tuple[float, float, float, float]:
        rates = (v_s / m_s).to_numpy(dtype=float)
        mv = m_s.to_numpy(dtype=float)
        r_mu = float(np.mean(rates))
        r_sd = float(np.std(rates, ddof=1)) if len(rates) > 1 else 0.12
        m_mu = float(np.mean(mv))
        m_sd = float(np.std(mv, ddof=1)) if len(mv) > 1 else 3.0
        mu = r_mu * m_mu
        # Var(R * M) approx mu_M^2 * var_R + mu_R^2 * var_M
        sd = float(np.sqrt(max(min_sd_floor ** 2, (m_mu ** 2) * (r_sd ** 2) + (r_mu ** 2) * (m_sd ** 2))))
        return mu, sd, r_mu, m_mu

    p_start = float(starter_mask.mean())
    s_mu, s_sd, s_rate, s_min = _script_dist(vals[starter_mask], mins[starter_mask], 3.5)
    b_mu, b_sd, b_rate, b_min = _script_dist(vals[bench_mask], mins[bench_mask], 3.0)
    p_over_start = float(norm.sf(float(line), loc=s_mu, scale=s_sd))
    p_over_bench = float(norm.sf(float(line), loc=b_mu, scale=b_sd))
    p_mix_cdf = p_start * p_over_start + (1.0 - p_start) * p_over_bench

    blend = float(np.clip(0.65 * role_w, 0.0, 0.65))
    p_final = float(np.clip((1.0 - blend) * p_base + blend * p_mix_cdf, 0.01, 0.99))
    return {
        "p_over": p_final,
        "is_bimodal": bool(bimodal.get("is_bimodal", False)),
        "role_weight": role_w,
        "blend_weight": round(blend, 4),
        "p_base": p_base,
        "p_start_freq": round(p_start, 3),
        "starter_rate_pm": round(s_rate, 4),
        "starter_min_mean": round(s_min, 2),
        "bench_rate_pm": round(b_rate, 4),
        "bench_min_mean": round(b_min, 2),
        "p_mix_cdf": round(p_mix_cdf, 5),
        "bimodal_info": bimodal,
        "mixture_applied": True,
    }


def apply_ot_minutes_branch(
    base_mean: float,
    base_std: float,
    p_ot: float,
    ot_bonus_min: float = 4.3,
    rate_per_min: float = 0.7,
    is_starter: bool = True,
    line: float | None = None,
) -> dict:
    """Explicit overtime mixture branch for player prop mean/std and Over probability.

    Models a two-component mixture between regulation (weight ``1 - p_ot``) and
    overtime (weight ``p_ot``). Starters receive the full ``ot_bonus_min`` share
    in OT while bench players receive a smaller rotation share (35%).
    """
    from scipy.stats import norm

    p = float(np.clip(p_ot, 0.0, 1.0))
    mu_reg = float(base_mean)
    sd_reg = max(float(base_std), 1e-6)
    bonus = max(float(ot_bonus_min), 0.0)
    rate = max(float(rate_per_min), 0.0)

    bench_share = 0.35
    eff_ot_min = bonus if is_starter else bonus * bench_share
    delta_mean = eff_ot_min * rate
    mu_ot = mu_reg + delta_mean
    # Additional minutes variance in the OT branch
    sd_ot = float(np.sqrt(sd_reg**2 + (0.35 * delta_mean) ** 2))

    mu_mix = (1.0 - p) * mu_reg + p * mu_ot
    var_mix = (
        (1.0 - p) * (sd_reg**2 + (mu_reg - mu_mix) ** 2)
        + p * (sd_ot**2 + (mu_ot - mu_mix) ** 2)
    )
    std_mix = float(np.sqrt(max(var_mix, 1e-12)))

    eval_line = float(np.floor(mu_reg) + 0.5) if line is None else float(line)
    p_over_reg = float(np.clip(norm.sf(eval_line, loc=mu_reg, scale=sd_reg), 0.001, 0.999))
    p_over_ot = float(np.clip(norm.sf(eval_line, loc=mu_ot, scale=sd_ot), 0.001, 0.999))
    p_over_mix = float(np.clip((1.0 - p) * p_over_reg + p * p_over_ot, 0.001, 0.999))

    return {
        "base_mean": mu_reg,
        "base_std": sd_reg,
        "p_ot": p,
        "is_starter": bool(is_starter),
        "ot_minutes_added": float(eff_ot_min),
        "ot_stat_lift": float(delta_mean),
        "ot_branch_mean": float(mu_ot),
        "ot_branch_std": sd_ot,
        "mean_mix": float(mu_mix),
        "std_mix": std_mix,
        "line": eval_line,
        "p_over_reg": p_over_reg,
        "p_over_ot": p_over_ot,
        "p_over_mix": p_over_mix,
        "over_lift": float(p_over_mix - p_over_reg),
    }


def evaluate_player_props_oos(min_season: int = 2024, max_eval_samples: int = 2500) -> dict:
    """Purged walk-forward OOS evaluation: TimesFM XReg+9-Quantile CDF vs Gaussian & 3-layer generative PMF."""
    train_start = min(min_season - 3, 2021)
    df = build_player_prop_features(min_season=train_start)
    if df.empty:
        return {"error": "No prop rows available"}

    eval_pool = df[df["season"] >= min_season + 1].copy()
    if eval_pool.empty:
        return {"error": "No eval prop rows available"}

    from scipy.stats import norm

    eval_seasons = sorted(eval_pool["season"].unique().astype(int))
    dates = pd.to_datetime(df["game_date"])

    # Fit strict purged walk-forward XReg+9-Quantile models per season (< eval_season - 2d embargo)
    oof_probs: dict[str, pd.Series] = {
        t: pd.Series(np.nan, index=eval_pool.index, dtype=float) for t, *_ in _PROP_TARGETS
    }
    for s in eval_seasons:
        va_mask = (eval_pool["season"] == s).to_numpy()
        va_sub = eval_pool.loc[va_mask]
        cutoff = dates[df["season"] == s].min() - pd.Timedelta(days=2)
        tr_sub = df[(df["season"] < s) & (dates <= cutoff)]
        if len(tr_sub) < 500 or va_sub.empty:
            continue
        for target, ema_col, _std_col, _floor, _w in _PROP_TARGETS:
            model = make_prop_forecaster(target).fit(tr_sub)
            lines = np.floor(va_sub[ema_col].to_numpy(dtype=float)) + 0.5
            oof_probs[target].loc[va_sub.index] = model.predict_prob_over(va_sub, lines)

    eval_df = eval_pool.copy()
    for target in oof_probs:
        eval_df[f"{target}_xreg_q9_p"] = oof_probs[target]
    eval_df = eval_df.dropna(subset=["pts_xreg_q9_p", "pra_xreg_q9_p", "min_xreg_q9_p"]).copy()
    if eval_df.empty:
        return {"full_oos_player_games": 0, "status": "insufficient_oos_props_sample"}

    # Score full OOS set on fast vectorized TimesFM XReg+Q9 vs Gaussian, and subsample for Monte Carlo PMF comparator
    full_metrics: dict[str, float | int] = {"full_oos_player_games": int(len(eval_df))}
    for target, ema_col, std_col, floor, _w in _PROP_TARGETS:
        lines_full = np.floor(eval_df[ema_col].to_numpy(dtype=float)) + 0.5
        y_full = (eval_df[target].to_numpy(dtype=float) > lines_full).astype(float)
        px = eval_df[f"{target}_xreg_q9_p"].to_numpy(dtype=float)
        sd_full = np.maximum(eval_df[std_col].to_numpy(dtype=float), floor)
        pg_full = np.clip(1.0 - norm.cdf((lines_full - eval_df[ema_col].to_numpy(dtype=float)) / sd_full), 0.01, 0.99)
        full_metrics[f"{target}_xreg_quantile_logloss"] = log_loss(y_full, px)
        full_metrics[f"{target}_xreg_quantile_ece"] = expected_calibration_error(y_full, px)
        full_metrics[f"{target}_xreg_quantile_brier"] = brier_score(y_full, px)
        full_metrics[f"{target}_gaussian_full_logloss"] = log_loss(y_full, pg_full)

    if len(eval_df) > max_eval_samples:
        sample_df = eval_df.sample(n=max_eval_samples, random_state=42).sort_values(["game_date", "game_id"])
    else:
        sample_df = eval_df

    p_gen_pts, p_gau_pts, p_xq_pts, y_pts = [], [], [], []
    p_gen_pra, p_gau_pra, p_xq_pra, y_pra = [], [], [], []

    for idx_g, (_gid, gdf) in enumerate(sample_df.groupby("game_id", sort=False)):
        sim = simulate_game_possessions(1.13, 1.11, 99.0, n_sims=1000, seed=5000 + idx_g)
        for r in gdf.itertuples():
            pmf = build_player_prop_pmf(
                base_minutes=float(r.min_ema),
                pts_per_min=float(r.pts_pm_ema),
                reb_per_min=float(r.reb_pm_ema),
                ast_per_min=float(r.ast_pm_ema),
                fg3m_per_min=float(r.fg3m_pm_ema),
                pf_per_min=float(r.pf_pm_ema),
                sim_game=sim,
                is_home=bool(r.is_home) if pd.notna(r.is_home) else True,
                vacant_team_minutes=float(r.delta_vacant_minutes),
                seed=7000 + int(r.Index),
            )
            pts_line = np.floor(r.pts_ema) + 0.5
            pra_line = np.floor(r.pra_ema) + 0.5
            p_gen_pts.append(float(np.clip(np.mean(pmf["pts"] > pts_line), 0.01, 0.99)))
            p_gau_pts.append(float(np.clip(1.0 - norm.cdf((pts_line - r.pts_ema) / max(r.pts_std, 3.0)), 0.01, 0.99)))
            p_xq_pts.append(float(r.pts_xreg_q9_p))
            y_pts.append(1.0 if r.pts > pts_line else 0.0)

            p_gen_pra.append(float(np.clip(np.mean(pmf["pra"] > pra_line), 0.01, 0.99)))
            p_gau_pra.append(float(np.clip(1.0 - norm.cdf((pra_line - r.pra_ema) / max(r.pra_std, 4.0)), 0.01, 0.99)))
            p_xq_pra.append(float(r.pra_xreg_q9_p))
            y_pra.append(1.0 if r.pra > pra_line else 0.0)

    y_pts_arr, y_pra_arr = np.asarray(y_pts), np.asarray(y_pra)
    pg_pts, pn_pts, px_pts = np.asarray(p_gen_pts), np.asarray(p_gau_pts), np.asarray(p_xq_pts)
    pg_pra, pn_pra, px_pra = np.asarray(p_gen_pra), np.asarray(p_gau_pra), np.asarray(p_xq_pra)

    return {
        "eval_player_games": int(len(sample_df)),
        "pts_xreg_quantile_logloss": log_loss(y_pts_arr, px_pts),
        "pts_xreg_quantile_ece": expected_calibration_error(y_pts_arr, px_pts),
        "pts_xreg_quantile_brier": brier_score(y_pts_arr, px_pts),
        "pts_generative_logloss": log_loss(y_pts_arr, pg_pts),
        "pts_gaussian_logloss": log_loss(y_pts_arr, pn_pts),
        "pts_generative_ece": expected_calibration_error(y_pts_arr, pg_pts),
        "pts_generative_brier": brier_score(y_pts_arr, pg_pts),
        "pra_xreg_quantile_logloss": log_loss(y_pra_arr, px_pra),
        "pra_xreg_quantile_ece": expected_calibration_error(y_pra_arr, px_pra),
        "pra_xreg_quantile_brier": brier_score(y_pra_arr, px_pra),
        "pra_generative_logloss": log_loss(y_pra_arr, pg_pra),
        "pra_gaussian_logloss": log_loss(y_pra_arr, pn_pra),
        "pra_generative_ece": expected_calibration_error(y_pra_arr, pg_pra),
        "pra_generative_brier": brier_score(y_pra_arr, pg_pra),
        "full_oos_player_games": full_metrics["full_oos_player_games"],
        "pts_xreg_quantile_full_logloss": full_metrics["pts_xreg_quantile_logloss"],
        "pts_xreg_quantile_full_ece": full_metrics["pts_xreg_quantile_ece"],
        "pra_xreg_quantile_full_logloss": full_metrics["pra_xreg_quantile_logloss"],
        "pra_xreg_quantile_full_ece": full_metrics["pra_xreg_quantile_ece"],
        "min_xreg_quantile_full_logloss": full_metrics["min_xreg_quantile_logloss"],
        "min_xreg_quantile_full_ece": full_metrics["min_xreg_quantile_ece"],
        "min_gaussian_full_logloss": full_metrics["min_gaussian_full_logloss"],
    }
