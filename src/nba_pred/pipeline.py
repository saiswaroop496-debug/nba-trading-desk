"""End-to-end purged walk-forward training, decoupled market-anchored residual stacking,
player-props OOS evaluation, upcoming slate pricing, and 6-gate audit.
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd

from collectors.audit import audit as run_warehouse_audit
from nba_lab.core import DATA, ROOT, db, sha256
from nba_pred.audit import brier_score, expected_calibration_error, log_loss, paired_bootstrap_delta_logloss, run_six_gate_audit
from nba_pred.elasticity import compute_with_without_elasticity
from nba_pred.features import build_game_feature_table
from nba_pred.live_engine import price_live_state
from nba_pred.market import clip_prob, maker_quote_prices
from nba_pred.meta import ResidualMetaLearner, purged_walk_forward_splits, should_abstain_sides_vs_close
from nba_pred.models import CalibratedClassifierBase, M1RatingsMixtureModel
from nba_pred.props import apply_ot_minutes_branch, build_upcoming_player_snapshots, evaluate_player_props_oos, fit_production_prop_models
from nba_pred.rl_timing import recommend_timing_action
from nba_pred.self_improve import (
    apply_online_calibrator,
    archive_slate_predictions,
    load_online_calibrator,
    load_rl_policy,
)
from nba_pred.simulator import build_player_prop_pmf, simulate_game_possessions


def _elo_win_prob(df: pd.DataFrame, hca: float = 70.0) -> np.ndarray:
    adj = np.where(df["neutral_site"].fillna(False), 0.0, hca)
    diff = df["home_elo_pre"].to_numpy(dtype=float) + adj - df["away_elo_pre"].to_numpy(dtype=float)
    return clip_prob(1.0 / (1.0 + 10.0 ** (-diff / 400.0)))


def _run_m2_batch(df_slice: pd.DataFrame, sim_draws: int, seed_base: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Center M2 PPP on M1's predicted regulation margin & total so HCA/Elo/rest/injuries carry through cleanly."""
    p_home, p_ot, mu_tot = [], [], []
    for idx_r, r in enumerate(df_slice.itertuples()):
        pace = float(np.clip(r.expected_pace, 88.0, 112.0))
        mu_tot_reg = float(np.clip(r.m1_mu_total_reg, 185.0, 260.0))
        mu_m = float(np.clip(r.m1_mu_margin, -25.0, 25.0))
        mid_ppp = 0.5 * mu_tot_reg / pace
        half_diff = 0.5 * mu_m / pace
        h_ppp = float(np.clip(mid_ppp + half_diff, 0.85, 1.38))
        a_ppp = float(np.clip(mid_ppp - half_diff, 0.85, 1.38))
        sim = simulate_game_possessions(h_ppp, a_ppp, pace, n_sims=sim_draws, seed=seed_base + idx_r)
        p_home.append(clip_prob(sim.prob_home_win()))
        p_ot.append(sim.prob_ot())
        mu_tot.append(float(np.mean(sim.total_pts)))
    return np.asarray(p_home), np.asarray(p_ot), np.asarray(mu_tot)


def run_walkforward_evaluation(min_season: int = 2019, sim_draws: int = 1200) -> dict:
    """Execute purged walk-forward training, decoupled fundamental & market-anchored stacking, props OOS, and 6-gate audit."""
    df = build_game_feature_table(min_season=min_season, include_unplayed=False)
    if df.empty:
        raise RuntimeError("No games found in warehouse. Run collectors.bootstrap first.")

    df["elo_p_home"] = _elo_win_prob(df)

    oof_chunks = []
    for eval_season, tr_idx, va_idx in purged_walk_forward_splits(df, min_train_seasons=2, embargo_days=2):
        tr_df = df.iloc[tr_idx]
        va_df = df.iloc[va_idx].copy()

        m1 = M1RatingsMixtureModel().fit(tr_df)
        m1_p = m1.predict_params(va_df)

        m3_lgb = CalibratedClassifierBase(kind="lgbm", calibration="none", symmetric_flip=True).fit(tr_df, "home_win")
        m3b_rf = CalibratedClassifierBase(kind="rf", calibration="platt", symmetric_flip=True).fit(tr_df, "home_win")

        va_df["m1_p_home"] = m1_p["p_home"].to_numpy()
        va_df["m1_mu_margin"] = m1_p["mu_margin"].to_numpy()
        va_df["m1_mu_total_reg"] = m1_p["mu_total_reg"].to_numpy()
        va_df["m1_mu_total_exp"] = m1_p["mu_total_expected"].to_numpy()
        va_df["m1_p_ot"] = m1_p["p_ot"].to_numpy()
        va_df["m3_p_home"] = m3_lgb.predict_proba(va_df)
        va_df["m3b_p_home"] = m3b_rf.predict_proba(va_df)

        m2_ph, m2_ot, m2_tot = _run_m2_batch(va_df, sim_draws=sim_draws, seed_base=1000 + eval_season * 10000)
        va_df["m2_p_home"] = m2_ph
        va_df["m2_p_ot"] = m2_ot
        va_df["m2_mu_total"] = m2_tot

        has_tot = va_df["close_total"].notna().to_numpy()
        va_df["m1_p_over_mix"] = np.nan
        va_df["m1_p_over_gauss"] = np.nan
        if np.any(has_tot):
            lines = va_df.loc[has_tot, "close_total"].to_numpy(dtype=float)
            va_df.loc[has_tot, "m1_p_over_mix"] = m1.prob_over_mixture(
                va_df.loc[has_tot, "m1_mu_total_reg"].to_numpy(),
                va_df.loc[has_tot, "m1_p_ot"].to_numpy(),
                lines,
            )
            va_df.loc[has_tot, "m1_p_over_gauss"] = m1.prob_over_gaussian(
                va_df.loc[has_tot, "m1_mu_total_exp"].to_numpy(),
                lines,
            )
        oof_chunks.append(va_df)

    oof_df = pd.concat(oof_chunks, ignore_index=True)

    # 1. Fundamental Stacker (anchored at M1, zero market leakage) across all OOF seasons
    meta_eval_chunks = []
    oof_seasons = sorted(oof_df["season"].unique().astype(int))
    fund_base_names = ["m2_p_home", "m3_p_home", "m3b_p_home"]
    all_base_names = ["m1_p_home", "m2_p_home", "m3_p_home", "m3b_p_home"]

    for s in oof_seasons[1:]:
        m_tr = oof_df[oof_df["season"] < s]
        m_va = oof_df[oof_df["season"] == s].copy()
        if len(m_tr) < 200 or len(m_va) < 20:
            continue
        meta = ResidualMetaLearner(l2_c=0.02, disagreement_cap=0.65).fit(
            {k: m_tr[k].to_numpy() for k in fund_base_names},
            m_tr["m1_p_home"].to_numpy(),
            m_tr["home_win"].to_numpy(dtype=float),
            m_tr,
        )
        p_meta, disag, abstain = meta.predict(
            {k: m_va[k].to_numpy() for k in fund_base_names},
            m_va["m1_p_home"].to_numpy(),
            m_va,
        )
        m_va["meta_p_home"] = p_meta
        m_va["ensemble_disagreement"] = disag
        m_va["meta_abstain"] = abstain
        meta_eval_chunks.append(m_va)

    eval_df = pd.concat(meta_eval_chunks, ignore_index=True) if meta_eval_chunks else oof_df.assign(
        meta_p_home=oof_df["m1_p_home"], ensemble_disagreement=0.0, meta_abstain=False
    )

    y_all = eval_df["home_win"].to_numpy(dtype=float)
    metrics = {
        "eval_games": int(len(eval_df)),
        "eval_seasons": [int(s) for s in sorted(eval_df["season"].unique())],
        "elo_logloss": log_loss(y_all, eval_df["elo_p_home"].to_numpy()),
        "m1_logloss": log_loss(y_all, eval_df["m1_p_home"].to_numpy()),
        "m2_logloss": log_loss(y_all, eval_df["m2_p_home"].to_numpy()),
        "m3_lgb_logloss": log_loss(y_all, eval_df["m3_p_home"].to_numpy()),
        "m3b_rf_logloss": log_loss(y_all, eval_df["m3b_p_home"].to_numpy()),
        "meta_logloss": log_loss(y_all, eval_df["meta_p_home"].to_numpy()),
        "meta_brier": brier_score(y_all, eval_df["meta_p_home"].to_numpy()),
        "meta_ece": expected_calibration_error(y_all, eval_df["meta_p_home"].to_numpy()),
        "ot_empirical_rate": float(eval_df["is_ot"].mean()),
        "m1_ot_pred_mean": float(eval_df["m1_p_ot"].mean()),
        "m2_ot_pred_mean": float(eval_df["m2_p_ot"].mean()),
        "abstain_rate": float(eval_df["meta_abstain"].mean()),
    }

    # 2. Pure Market-Anchored Residual Model strictly on TRUE open_ml_prob + close_ml_prob games (zero close==open leak!)
    sides_zero_weight = True
    true_mkt = oof_df[oof_df["open_ml_prob"].notna() & oof_df["close_ml_prob"].notna()].copy()
    if len(true_mkt) >= 200:
        # Walk-forward split by half/date inside true open/close window
        split_idx = int(len(true_mkt) * 0.5)
        tm_tr = true_mkt.iloc[:split_idx]
        tm_va = true_mkt.iloc[split_idx:].copy()
        mkt_meta = ResidualMetaLearner(l2_c=0.05, disagreement_cap=0.65).fit(
            {k: tm_tr[k].to_numpy() for k in all_base_names},
            tm_tr["open_ml_prob"].to_numpy(),
            tm_tr["home_win"].to_numpy(dtype=float),
            tm_tr,
        )
        p_mkt_meta, _, _ = mkt_meta.predict(
            {k: tm_va[k].to_numpy() for k in all_base_names},
            tm_va["open_ml_prob"].to_numpy(),
            tm_va,
        )
        ym = tm_va["home_win"].to_numpy(dtype=float)
        close_probs = tm_va["close_ml_prob"].to_numpy()
        sides_zero_weight = should_abstain_sides_vs_close(ym, p_mkt_meta, close_probs)
        metrics["true_open_close_games_total"] = int(len(true_mkt))
        metrics["true_open_close_oos_games"] = int(len(tm_va))
        metrics["open_ml_logloss"] = log_loss(ym, tm_va["open_ml_prob"].to_numpy())
        metrics["close_ml_logloss"] = log_loss(ym, close_probs)
        metrics["mkt_residual_meta_logloss"] = log_loss(ym, p_mkt_meta)
        metrics["mkt_residual_vs_open_bootstrap"] = paired_bootstrap_delta_logloss(
            ym, p_mkt_meta, tm_va["open_ml_prob"].to_numpy()
        )
        edges = p_mkt_meta - tm_va["open_ml_prob"].to_numpy()
        take_h = edges >= 0.015
        take_a = edges <= -0.015
        clv_vals = np.concatenate([
            tm_va.loc[take_h, "close_ml_prob"].to_numpy() - tm_va.loc[take_h, "open_ml_prob"].to_numpy(),
            (1.0 - tm_va.loc[take_a, "close_ml_prob"].to_numpy()) - (1.0 - tm_va.loc[take_a, "open_ml_prob"].to_numpy()),
        ])
        metrics["paper_open_bets"] = int(len(clv_vals))
        metrics["paper_avg_clv_vs_open"] = float(np.mean(clv_vals)) if len(clv_vals) > 0 else None
    metrics["sides_zero_weight"] = bool(sides_zero_weight)

    # 3. Totals evaluation (Mixture vs Naive Gaussian)
    tot_sub = eval_df[eval_df["close_total"].notna() & (eval_df["total_pts"] != eval_df["close_total"])].copy()
    if len(tot_sub) >= 50:
        y_over = (tot_sub["total_pts"] > tot_sub["close_total"]).astype(float).to_numpy()
        metrics["totals_eval_games"] = int(len(tot_sub))
        metrics["totals_mix_logloss"] = log_loss(y_over, tot_sub["m1_p_over_mix"].to_numpy())
        metrics["totals_gauss_logloss"] = log_loss(y_over, tot_sub["m1_p_over_gauss"].to_numpy())

    # 4. Ablation audit on fundamental stacker
    ablation = {}
    for drop_col in fund_base_names:
        kept = [c for c in fund_base_names if c != drop_col]
        ab_chunks = []
        for s in oof_seasons[1:]:
            m_tr = oof_df[oof_df["season"] < s]
            m_va = oof_df[oof_df["season"] == s]
            if len(m_tr) < 200 or len(m_va) < 20:
                continue
            mm = ResidualMetaLearner(l2_c=0.02).fit(
                {k: m_tr[k].to_numpy() for k in kept},
                m_tr["m1_p_home"].to_numpy(),
                m_tr["home_win"].to_numpy(dtype=float),
                m_tr,
            )
            pm, _, _ = mm.predict({k: m_va[k].to_numpy() for k in kept}, m_va["m1_p_home"].to_numpy(), m_va)
            ab_chunks.append((m_va["home_win"].to_numpy(dtype=float), pm))
        if ab_chunks:
            ya = np.concatenate([x[0] for x in ab_chunks])
            pa = np.concatenate([x[1] for x in ab_chunks])
            ablation[f"drop_{drop_col}"] = {"logloss": log_loss(ya, pa), "delta_vs_full": log_loss(ya, pa) - metrics["meta_logloss"]}

    # 5. Sharpening A: Alt-Line Mixture vs Gaussian verification table
    latest_m1 = M1RatingsMixtureModel().fit(df)
    alt_rows = []
    sample_mu_reg = np.array([220.0])
    sample_p_ot = np.array([0.08])
    ot_add = (1.0 - latest_m1.ot2_share) * latest_m1.ot1_pts_mean + latest_m1.ot2_share * latest_m1.ot2_pts_mean
    sample_mu_exp = sample_mu_reg + sample_p_ot * ot_add
    for alt_line in (235.5, 245.5, 255.5, 265.5):
        pmix = float(latest_m1.prob_over_mixture(sample_mu_reg, sample_p_ot, np.array([alt_line]))[0])
        pgau = float(latest_m1.prob_over_gaussian(sample_mu_exp, np.array([alt_line]))[0])
        alt_rows.append(
            {
                "alt_line": alt_line,
                "mixture_p_over": round(pmix, 5),
                "gaussian_p_over": round(pgau, 5),
                "mixture_over_gaussian_ratio": round(pmix / max(pgau, 1e-6), 2),
            }
        )
    alt_df = pd.DataFrame(alt_rows)

    # 6. Player Props Walk-Forward OOS Evaluation
    props_eval = evaluate_player_props_oos(min_season=2024, max_eval_samples=2000)

    # 7. Fit final production bundle & freeze
    final_m1 = M1RatingsMixtureModel().fit(df)
    final_m3 = CalibratedClassifierBase(kind="lgbm", calibration="none", symmetric_flip=True).fit(df, "home_win")
    final_m3b = CalibratedClassifierBase(kind="rf", calibration="platt", symmetric_flip=True).fit(df, "home_win")
    final_meta = ResidualMetaLearner(l2_c=0.02, disagreement_cap=0.65).fit(
        {k: oof_df[k].to_numpy() for k in fund_base_names},
        oof_df["m1_p_home"].to_numpy(),
        oof_df["home_win"].to_numpy(dtype=float),
        oof_df,
    )
    props_models = fit_production_prop_models(min_season=2021)

    models_dir = ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = models_dir / "nba_desk_bundle.joblib"
    prev_bundle_path = models_dir / "nba_desk_bundle.prev.joblib"
    had_prev = bundle_path.exists()
    if had_prev:
        shutil.copy2(bundle_path, prev_bundle_path)

    joblib.dump(
        {
            "m1": final_m1,
            "m3_lgb": final_m3,
            "m3b_rf": final_m3b,
            "meta": final_meta,
            "fund_base_names": fund_base_names,
            "props_models": props_models,
            "sides_zero_weight": bool(sides_zero_weight),
        },
        bundle_path,
    )
    candidate_hash = sha256(bundle_path)

    wh_audit = run_warehouse_audit()
    gates = run_six_gate_audit(
        wh_audit["quality_checks"],
        eval_df,
        alt_df,
        ot_points_pmf=final_m1.ot_points_pmf,
    )
    gate_keys = [f"gate_{i}" for i in range(1, 10)]
    all_gates_passed = True
    for gk in gate_keys:
        matched = [v for k, v in gates.items() if k == gk or k.startswith(f"{gk}_")]
        if not matched:
            if int(gk.split("_")[1]) <= 7:
                all_gates_passed = False
                break
            continue
        if not all(isinstance(v, dict) and v.get("passed") is True for v in matched):
            all_gates_passed = False
            break

    bundle_rolled_back = False
    if not all_gates_passed:
        if had_prev and prev_bundle_path.exists():
            shutil.copy2(prev_bundle_path, bundle_path)
            bundle_rolled_back = True
        elif bundle_path.exists():
            bundle_path.replace(models_dir / "nba_desk_bundle.failed.joblib")
    active_bundle_hash = sha256(bundle_path) if bundle_path.exists() else None

    live_demo = price_live_state(
        period=4, clock_seconds=95.0, home_score=104, away_score=102,
        pregame_mu_margin=2.0, pregame_mu_total=222.0, target_total_line=224.5, is_dead_ball_or_break=True,
    )

    summary = {
        "bundle_hash": active_bundle_hash,
        "candidate_bundle_hash": candidate_hash,
        "bundle_rolled_back": bundle_rolled_back,
        "all_gates_passed": all_gates_passed,
        "metrics": metrics,
        "ablation": ablation,
        "alt_line_mixture_vs_gaussian": alt_rows,
        "props_oos_eval": props_eval,
        "six_gates": gates,
        "seven_gates": gates,
        "live_demo": live_demo.__dict__,
    }
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "model_evaluation.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    return summary


def score_upcoming_slate(min_season: int = 2027, sim_draws: int = 3000) -> list[dict]:
    """Score upcoming unplayed games with the frozen bundle, ASOF injuries, maker quotes, and top props."""
    bundle_path = ROOT / "models" / "nba_desk_bundle.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError("Run `nba-pred train` first to create models/nba_desk_bundle.joblib")
    bundle = joblib.load(bundle_path)
    m1: M1RatingsMixtureModel = bundle["m1"]
    m3: CalibratedClassifierBase = bundle["m3_lgb"]
    m3b: CalibratedClassifierBase = bundle["m3b_rf"]
    meta: ResidualMetaLearner = bundle["meta"]
    fund_base_names: list[str] = bundle["fund_base_names"]
    props_models: dict = bundle.get("props_models", {})

    full_df = build_game_feature_table(min_season=min_season - 1, include_unplayed=True)
    unplayed = full_df[(full_df["season"] >= min_season) & full_df["home_pts"].isna()].copy()
    now_utc_filter = datetime.now(timezone.utc)
    sched_utc = pd.to_datetime(unplayed["scheduled_start"], utc=True, errors="coerce")
    played_dates = pd.to_datetime(full_df.loc[full_df["home_pts"].notna(), "game_date"], errors="coerce")
    cutoff_date = played_dates.max() if not played_dates.dropna().empty else pd.Timestamp(now_utc_filter.date())
    date_mask = pd.to_datetime(unplayed["game_date"], errors="coerce") >= cutoff_date
    live_window_mask = sched_utc.notna() & (sched_utc >= (now_utc_filter - timedelta(hours=4)))
    unplayed = unplayed[live_window_mask | (sched_utc.isna() & date_mask)].sort_values(
        ["scheduled_start", "game_date", "game_id"], na_position="last"
    )
    upcoming = unplayed.head(36).copy()
    if upcoming.empty:
        return []

    con = db(DATA / "nba.duckdb", read_only=True)
    team_rows = con.execute("SELECT team_id, abbreviation, full_name, arena_name FROM dim_teams").fetchall()
    abbr_map = {str(tid): str(abbr) for tid, abbr, _fn, _ar in team_rows}
    name_map = {str(tid): str(fn) for tid, _abbr, fn, _ar in team_rows}
    arena_map = {str(tid): str(ar) for tid, _abbr, _fn, ar in team_rows}
    # Top active rotation players per team (anchored to live dim_players active squads + trailing rates)
    player_priors = con.execute(
        """
        WITH per_player_team AS (
            SELECT p.team_id, p.player_id, COALESCE(dp.full_name, p.player_id) AS player_name,
                   MAX(p.game_date) AS last_game_date,
                   COUNT(*) AS gp,
                   AVG(p.min) AS avg_min,
                   SUM(p.pts) / NULLIF(SUM(p.min), 0) AS pts_pm,
                   SUM(p.reb) / NULLIF(SUM(p.min), 0) AS reb_pm,
                   SUM(p.ast) / NULLIF(SUM(p.min), 0) AS ast_pm,
                   SUM(p.fg3m) / NULLIF(SUM(p.min), 0) AS fg3m_pm,
                   SUM(p.pf) / NULLIF(SUM(p.min), 0) AS pf_pm
            FROM player_game_logs p
            LEFT JOIN dim_players dp ON dp.player_id = p.player_id
            WHERE p.season >= ? AND p.min > 0
            GROUP BY p.team_id, p.player_id, dp.full_name
        ), latest_team AS (
            SELECT ppt.player_id,
                   COALESCE(CASE WHEN dp.is_active AND dp.team_id IS NOT NULL THEN dp.team_id END, ppt.team_id) AS current_team_id
            FROM per_player_team ppt
            LEFT JOIN dim_players dp ON dp.player_id = ppt.player_id
            QUALIFY ROW_NUMBER() OVER (PARTITION BY ppt.player_id ORDER BY ppt.last_game_date DESC, ppt.gp DESC) = 1
        ), overall_rates AS (
            SELECT p.player_id, COALESCE(dp.full_name, p.player_id) AS player_name,
                   COUNT(*) AS gp,
                   AVG(p.min) AS avg_min,
                   SUM(p.pts) / NULLIF(SUM(p.min), 0) AS pts_pm,
                   SUM(p.reb) / NULLIF(SUM(p.min), 0) AS reb_pm,
                   SUM(p.ast) / NULLIF(SUM(p.min), 0) AS ast_pm,
                   SUM(p.fg3m) / NULLIF(SUM(p.min), 0) AS fg3m_pm,
                   SUM(p.pf) / NULLIF(SUM(p.min), 0) AS pf_pm
            FROM player_game_logs p
            LEFT JOIN dim_players dp ON dp.player_id = p.player_id
            WHERE p.season >= ? AND p.min > 0
            GROUP BY p.player_id, dp.full_name
            HAVING COUNT(*) >= 5 AND AVG(p.min) >= 24.0
        )
        SELECT lt.current_team_id AS team_id, o.*
        FROM overall_rates o
        JOIN latest_team lt ON lt.player_id = o.player_id
        ORDER BY o.avg_min DESC
        """,
        [min_season - 1, min_season - 1],
    ).df()
    game_ids = [str(gid) for gid in upcoming["game_id"].tolist()]
    placeholders = ", ".join(["?"] * len(game_ids))
    avail_df = con.execute(
        f"""
        WITH game_cutoffs AS (
            SELECT game_id, scheduled_start - INTERVAL '60 minutes' AS decision_time
            FROM games
            WHERE game_id IN ({placeholders}) AND scheduled_start IS NOT NULL
        ), latest_avail AS (
            SELECT a.game_id, a.team_id, a.player_id,
                   LOWER(a.status) AS status,
                   ROW_NUMBER() OVER (PARTITION BY a.game_id, a.player_id ORDER BY a.known_at DESC, a.record_id) AS rn
            FROM availability a
            JOIN game_cutoffs gc ON gc.game_id = a.game_id
            WHERE a.known_at IS NOT NULL AND a.known_at <= gc.decision_time
        )
        SELECT game_id, team_id, player_id, status
        FROM latest_avail
        WHERE rn = 1 AND status IN ('out', 'doubtful', 'suspension')
        """,
        game_ids,
    ).df()
    anchor_df = con.execute(
        f"""
        WITH all_quotes AS (
            SELECT game_id, known_at FROM daily_odds WHERE game_id IN ({placeholders}) AND known_at IS NOT NULL
            UNION ALL
            SELECT game_id, known_at FROM market_quotes
            WHERE game_id IN ({placeholders}) AND known_at IS NOT NULL AND COALESCE(is_live, FALSE) = FALSE
            UNION ALL
            SELECT game_id, known_at FROM exchange_orderbook
            WHERE game_id IN ({placeholders}) AND known_at IS NOT NULL AND mid_prob IS NOT NULL
        )
        SELECT game_id, MAX(known_at) AS latest_known_at
        FROM all_quotes
        GROUP BY game_id
        """,
        game_ids + game_ids + game_ids,
    ).df()
    mkt_h2h_df = con.execute(
        f"""
        SELECT game_id, bookmaker, decimal_price, known_at
        FROM market_quotes
        WHERE game_id IN ({placeholders})
          AND market = 'h2h'
          AND COALESCE(period, 'full_game') = 'full_game'
          AND COALESCE(is_live, FALSE) = FALSE
          AND selection IN ('1', 'home')
          AND bookmaker IN ('pinnacle', '1xbet')
          AND decimal_price > 1.01
        ORDER BY known_at DESC
        """,
        game_ids,
    ).df()
    con.close()

    mkt_home_prob_by_game: dict[str, float] = {}
    if not mkt_h2h_df.empty:
        for gid_k, grp in mkt_h2h_df.groupby("game_id"):
            pin_rows = grp[grp["bookmaker"] == "pinnacle"]
            pick = pin_rows.iloc[0] if not pin_rows.empty else grp.iloc[0]
            mkt_home_prob_by_game[str(gid_k)] = float(np.clip(1.0 / float(pick["decimal_price"]), 0.02, 0.98))

    bundle_hash = sha256(bundle_path)
    online_cal = load_online_calibrator()
    cal_hash_ok = bool(
        online_cal
        and online_cal.get("active")
        and (not online_cal.get("bundle_hash") or str(online_cal.get("bundle_hash")) == str(bundle_hash))
    )
    rl_policy = load_rl_policy()
    ist_tz = ZoneInfo("Asia/Kolkata")
    et_tz = ZoneInfo("America/New_York")

    now_utc = datetime.now(timezone.utc)
    anchor_info: dict[str, tuple[str, float | None]] = {}
    for arow in anchor_df.itertuples():
        ts = pd.to_datetime(arow.latest_known_at, utc=True, errors="coerce")
        if pd.isna(ts):
            continue
        age_min = max(0.0, (now_utc - ts.to_pydatetime()).total_seconds() / 60.0)
        status = "fresh" if age_min <= 60.0 else "stale"
        anchor_info[str(arow.game_id)] = (status, round(age_min, 1))

    sides_zero_weight = bool(bundle.get("sides_zero_weight", False))

    absent_by_game_team: dict[tuple[str, str], list[str]] = {}
    for row in avail_df.itertuples():
        if row.team_id and row.player_id:
            absent_by_game_team.setdefault((str(row.game_id), str(row.team_id)), []).append(str(row.player_id))

    m1_p = m1.predict_params(upcoming)
    upcoming["m1_p_home"] = m1_p["p_home"].to_numpy()
    upcoming["m1_mu_margin"] = m1_p["mu_margin"].to_numpy()
    upcoming["m1_mu_total_reg"] = m1_p["mu_total_reg"].to_numpy()
    upcoming["m1_mu_total_exp"] = m1_p["mu_total_expected"].to_numpy()
    upcoming["m1_p_ot"] = m1_p["p_ot"].to_numpy()
    upcoming["m3_p_home"] = m3.predict_proba(upcoming)
    upcoming["m3b_p_home"] = m3b.predict_proba(upcoming)

    m2_ph, m2_ot, m2_tot = _run_m2_batch(upcoming, sim_draws=sim_draws, seed_base=90000)
    upcoming["m2_p_home"] = m2_ph
    upcoming["m2_p_ot"] = m2_ot
    upcoming["m2_mu_total"] = m2_tot

    p_meta, disag, abstain = meta.predict(
        {k: upcoming[k].to_numpy() for k in fund_base_names},
        upcoming["m1_p_home"].to_numpy(),
        upcoming,
    )
    upcoming["meta_p_home"] = p_meta
    upcoming["disagreement"] = disag
    upcoming["abstain"] = abstain

    results = []
    for idx_r, r in enumerate(upcoming.itertuples()):
        # Simulate game & top 2 rotation props per team
        pace = float(np.clip(r.expected_pace, 88.0, 112.0))
        mid_ppp = 0.5 * float(r.m1_mu_total_reg) / pace
        half_diff = 0.5 * float(r.m1_mu_margin) / pace
        h_ppp = float(np.clip(mid_ppp + half_diff, 0.80, 1.45))
        a_ppp = float(np.clip(mid_ppp - half_diff, 0.80, 1.45))
        sim = simulate_game_possessions(h_ppp, a_ppp, pace, n_sims=2000, seed=95000 + idx_r)

        top_props = []
        game_elasticity = []
        for tid, is_h, vac in [(str(r.home_team_id), True, float(r.home_missing_rapm) * 10.0), (str(r.away_team_id), False, float(r.away_missing_rapm) * 10.0)]:
            team_abbr = abbr_map.get(tid, tid)
            absent_ids = absent_by_game_team.get((str(r.game_id), tid), [])
            el_df = (
                compute_with_without_elasticity(
                    team_id=tid,
                    absent_player_ids=absent_ids,
                    before_date=str(r.game_date)[:10],
                )
                if absent_ids
                else pd.DataFrame()
            )
            el_by_player: dict[str, dict] = {}
            if not el_df.empty:
                for el_row in el_df.itertuples():
                    el_entry = {
                        "team": team_abbr,
                        "player_id": str(el_row.player_id),
                        "player": str(el_row.player_name),
                        "n_with": int(el_row.n_with),
                        "n_wo": int(el_row.n_wo),
                        "delta_min_shrunk": round(float(el_row.delta_min_shrunk), 2),
                        "delta_pts_pm_shrunk": round(float(el_row.delta_pts_pm_shrunk), 4),
                        "delta_ast_pm_shrunk": round(float(el_row.delta_ast_pm_shrunk), 4),
                        "est_pts_delta": round(float(el_row.est_pts_delta), 2),
                    }
                    el_by_player[str(el_row.player_id)] = el_entry
                for el_row in el_df.head(3).itertuples():
                    game_elasticity.append(el_by_player[str(el_row.player_id)])

            sub_p = player_priors[player_priors["team_id"] == tid].head(2)
            snap_by_pid: dict[str, pd.Series] = {}
            if props_models and not sub_p.empty:
                def _safe_num(attr: str, default: float) -> float:
                    v = getattr(r, attr, default)
                    return default if v is None or pd.isna(v) else float(v)

                opp_def = _safe_num("away_def_rating_ema10" if is_h else "home_def_rating_ema10", 113.0)
                exp_ortg = _safe_num("expected_home_ortg" if is_h else "expected_away_ortg", 113.0)
                rest_h = _safe_num("home_rest_hours" if is_h else "away_rest_hours", 48.0)
                b2b_flag = bool(_safe_num("home_b2b_flag" if is_h else "away_b2b_flag", 0.0))
                snaps = build_upcoming_player_snapshots(
                    [str(x) for x in sub_p["player_id"].tolist()],
                    as_of_date=str(r.game_date)[:10],
                    is_home=is_h,
                    opp_def_rating_ema10=opp_def,
                    expected_game_pace=pace,
                    expected_team_ortg=exp_ortg,
                    rest_hours=rest_h,
                    is_b2b=b2b_flag,
                    delta_vacant_minutes=vac,
                    is_playoff=bool(_safe_num("is_playoff", 0.0)),
                    min_season=min_season,
                )
                if not snaps.empty:
                    for tgt in ("pts", "pra", "min"):
                        if tgt in props_models:
                            tsum = props_models[tgt].predict_summary(snaps)
                            for col_k in ("mean", "q10", "q50", "q90"):
                                snaps[f"{tgt}_{col_k}"] = tsum[col_k].to_numpy()
                    for srow_idx in range(len(snaps)):
                        srow = snaps.iloc[srow_idx]
                        snap_by_pid[str(srow["player_id"])] = srow

            for pr in sub_p.itertuples():
                el_info = el_by_player.get(str(pr.player_id))
                base_min = float(pr.avg_min)
                pts_pm = float(pr.pts_pm or 0.5)
                ast_pm = float(pr.ast_pm or 0.15)
                est_pts_delta = 0.0
                delta_min_shrunk = 0.0
                if el_info is not None:
                    delta_min_shrunk = float(el_info["delta_min_shrunk"])
                    est_pts_delta = float(el_info["est_pts_delta"])
                    base_min = float(np.clip(base_min + delta_min_shrunk, 1.0, 48.0))
                    pts_pm = max(0.05, pts_pm + float(el_info["delta_pts_pm_shrunk"]))
                    ast_pm = max(0.01, ast_pm + float(el_info["delta_ast_pm_shrunk"]))
                pmf = build_player_prop_pmf(
                    base_min, pts_pm, float(pr.reb_pm or 0.15),
                    ast_pm, float(pr.fg3m_pm or 0.06), float(pr.pf_pm or 0.06),
                    sim, is_home=is_h, vacant_team_minutes=vac, seed=1000 + idx_r,
                )
                snap_row = snap_by_pid.get(str(pr.player_id))
                if snap_row is not None and pd.notna(snap_row.get("pts_ema")) and {"pts_mean", "pra_mean", "min_mean"}.issubset(snap_row.index):
                    raw_pts_mean = float(snap_row["pts_mean"]) + 0.5 * est_pts_delta
                    raw_pra_mean = float(snap_row["pra_mean"]) + 0.5 * est_pts_delta
                    raw_min_mean = float(np.clip(float(snap_row["min_mean"]) + 0.5 * delta_min_shrunk, 1.0, 48.0))
                    is_starter = base_min >= 24.0
                    pts_std_est = max(3.0, (float(snap_row["pts_q90"]) - float(snap_row["pts_q10"])) / 2.563)
                    pts_ot = apply_ot_minutes_branch(
                        raw_pts_mean,
                        pts_std_est,
                        p_ot=float(r.m1_p_ot),
                        rate_per_min=max(0.1, pts_pm),
                        is_starter=is_starter,
                    )
                    pts_mean_v = round(float(pts_ot["mean_mix"]), 1)
                    pra_mean_v = round(raw_pra_mean, 1)
                    min_mean_v = round(raw_min_mean, 1)
                    q_extra = {
                        "pts_q10": round(float(snap_row["pts_q10"]), 1),
                        "pts_q50": round(float(snap_row["pts_q50"]), 1),
                        "pts_q90": round(float(snap_row["pts_q90"]), 1),
                        "pts_ot_lift": round(float(pts_ot["mean_mix"] - raw_pts_mean), 2),
                        "pts_p_over_mix": round(float(pts_ot["p_over_mix"]), 4),
                        "pra_q50": round(float(snap_row["pra_q50"]), 1),
                        "min_q50": round(float(snap_row["min_q50"]), 1),
                        "prop_primary_model": "xreg_q9_ot_mixture",
                    }
                else:
                    pts_mean_v = round(float(np.mean(pmf["pts"])), 1)
                    pra_mean_v = round(float(np.mean(pmf["pra"])), 1)
                    min_mean_v = round(float(np.mean(pmf["minutes"])), 1)
                    q_extra = {"prop_primary_model": "generative_mc_fallback"}
                top_props.append({
                    "team": team_abbr,
                    "player": pr.player_name,
                    "pts_mean": pts_mean_v,
                    "pra_mean": pra_mean_v,
                    "min_mean": min_mean_v,
                    "vacant_team_minutes": round(vac, 2),
                    "delta_min_shrunk": round(delta_min_shrunk, 2),
                    "est_pts_delta": round(est_pts_delta, 2),
                    **q_extra,
                })

        h_id_str = str(r.home_team_id)
        a_id_str = str(r.away_team_id)
        h_abbr = abbr_map.get(h_id_str, h_id_str)
        a_abbr = abbr_map.get(a_id_str, a_id_str)
        h_name = name_map.get(h_id_str, h_abbr)
        a_name = name_map.get(a_id_str, a_abbr)
        # Sides simplification: M1 is strictly cleaner than M2/M3/M3b in ablation
        p_home_raw = float(r.m1_p_home) if sides_zero_weight else float(r.meta_p_home)
        p_home = apply_online_calibrator(p_home_raw, online_cal, bundle_hash=bundle_hash) if cal_hash_ok else p_home_raw
        p_away = 1.0 - p_home
        mu_m = float(r.m1_mu_margin)
        mu_t = float(r.m1_mu_total_reg) + (float(online_cal.get("total_bias_pts", 0.0)) if cal_hash_ok else 0.0)
        bid, ask = maker_quote_prices(p_home, half_spread=0.012, commission_rate=0.015, adverse_buffer=0.005)
        alt_235 = float(m1.prob_over_mixture(np.array([mu_t]), np.array([r.m1_p_ot]), np.array([235.5]))[0])
        alt_245 = float(m1.prob_over_mixture(np.array([mu_t]), np.array([r.m1_p_ot]), np.array([245.5]))[0])
        exp_h_pts = 0.5 * (mu_t + mu_m)
        exp_a_pts = 0.5 * (mu_t - mu_m)
        fav_is_home = p_home >= 0.5
        a_status, a_age_min = anchor_info.get(str(r.game_id), ("absent", None))
        no_fresh_anchor = a_status != "fresh"
        sides_abstain = bool(r.abstain) or no_fresh_anchor or sides_zero_weight
        totals_main_abstain = bool(r.abstain) or no_fresh_anchor
        forced_abstain = bool(r.abstain) or no_fresh_anchor

        ts_sched = pd.to_datetime(r.scheduled_start, utc=True, errors="coerce")
        if pd.notna(ts_sched):
            dt_utc = ts_sched.to_pydatetime()
            dt_ist = dt_utc.astimezone(ist_tz)
            dt_et = dt_utc.astimezone(et_tz)
            game_date_ist = dt_ist.date().isoformat()
            tip_ist = dt_ist.strftime("%d %b · %I:%M %p IST")
            tip_et = dt_et.strftime("%d %b · %I:%M %p ET")
            hours_to_tip = round((dt_utc - now_utc).total_seconds() / 3600.0, 2)
        else:
            game_date_ist = str(r.game_date)[:10]
            tip_ist = f"{game_date_ist} IST"
            tip_et = f"{str(r.game_date)[:10]} ET"
            hours_to_tip = None

        mkt_home_p = mkt_home_prob_by_game.get(str(r.game_id))
        edge_for_rl = abs(p_home - mkt_home_p) if mkt_home_p is not None else 0.0
        snap_rem = max(0, int((hours_to_tip or 0.0) / 2.0)) if hours_to_tip is not None else 1
        rl_adv = recommend_timing_action(
            edge=float(edge_for_rl) if not sides_abstain else 0.0,
            toxicity_score=0.10 if a_status == "fresh" else 0.55,
            is_dead_ball=(hours_to_tip is None or hours_to_tip > 0.0),
            snapshots_remaining=snap_rem,
            policy_bundle=rl_policy,
        )

        results.append({
            "game_id": r.game_id,
            "game_date": str(r.game_date)[:10],
            "game_date_ist": game_date_ist,
            "tip_ist": tip_ist,
            "tip_et": tip_et,
            "hours_to_tip": hours_to_tip,
            "scheduled_start": str(r.scheduled_start),
            "arena_name": getattr(r, "arena_name", None) or arena_map.get(h_id_str, ""),
            "home_team_id": h_id_str,
            "away_team_id": a_id_str,
            "home_abbr": h_abbr,
            "away_abbr": a_abbr,
            "home_name": h_name,
            "away_name": a_name,
            "m1_p_home": round(float(r.m1_p_home), 4),
            "meta_p_home": round(p_home, 4),
            "meta_p_away": round(p_away, 4),
            "favored_abbr": h_abbr if fav_is_home else a_abbr,
            "favored_name": h_name if fav_is_home else a_name,
            "favored_prob": round(p_home if fav_is_home else p_away, 4),
            "expected_home_pts": round(exp_h_pts, 1),
            "expected_away_pts": round(exp_a_pts, 1),
            "m1_mu_margin": round(mu_m, 2),
            "m1_mu_total_reg": round(mu_t, 2),
            "m1_p_ot": round(float(r.m1_p_ot), 4),
            "m2_p_ot": round(float(r.m2_p_ot), 4),
            "p_over_235_5_mix": round(alt_235, 4),
            "p_over_245_5_mix": round(alt_245, 4),
            "home_bid_prob": bid,
            "home_ask_prob": ask,
            "mkt_home_prob": round(mkt_home_p, 4) if mkt_home_p is not None else None,
            "rl_advice": rl_adv,
            "online_cal_active": bool(online_cal and online_cal.get("active")),
            "home_missing_rapm": round(float(r.home_missing_rapm), 3),
            "away_missing_rapm": round(float(r.away_missing_rapm), 3),
            "disagreement": round(float(r.disagreement), 4),
            "anchor_status": a_status,
            "anchor_age_minutes": a_age_min,
            "sides_zero_weight": sides_zero_weight,
            "sides_abstain": sides_abstain,
            "totals_main_abstain": totals_main_abstain,
            "abstain": forced_abstain,
            "top_props": top_props,
            "elasticity": game_elasticity,
        })

    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "upcoming_slate_predictions.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    archive_slate_predictions(results)
    return results
