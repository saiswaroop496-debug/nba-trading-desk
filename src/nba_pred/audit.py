"""Evaluation metrics (Log-loss, Brier, ECE, CLV) and 6-gate institutional audit."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nba_pred.clutch_policy import eval_clutch_replay_vs_brownian
from nba_pred.gate6_real import evaluate_gate6
from nba_pred.market import clip_prob
from nba_pred.overtime import (
    conditional_total_tail_calibration,
    ot_calibration_by_bucket,
    tight_spread_under_calibration,
)


def log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p_c = clip_prob(p)
    return float(-np.mean(y * np.log(p_c) + (1.0 - y) * np.log(1.0 - p_c)))


def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (p >= bins[i]) & (p <= bins[i + 1])
        else:
            mask = (p >= bins[i]) & (p < bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


def paired_bootstrap_delta_logloss(
    y: np.ndarray,
    p_model: np.ndarray,
    p_baseline: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Negative delta means model beats baseline in log-loss."""
    rng = np.random.default_rng(seed)
    pm = clip_prob(p_model)
    pb = clip_prob(p_baseline)
    loss_m = -(y * np.log(pm) + (1.0 - y) * np.log(1.0 - pm))
    loss_b = -(y * np.log(pb) + (1.0 - y) * np.log(1.0 - pb))
    diff = loss_m - loss_b
    n = len(diff)
    boots = np.array([np.mean(diff[rng.integers(0, n, size=n)]) for _ in range(n_boot)])
    return {
        "mean_delta": float(np.mean(diff)),
        "ci_low": float(np.percentile(boots, 2.5)),
        "ci_high": float(np.percentile(boots, 97.5)),
        "p_model_better": float(np.mean(boots < 0.0)),
    }


def run_six_gate_audit(
    warehouse_checks: dict,
    eval_df: pd.DataFrame,
    alt_comparison: pd.DataFrame,
    *,
    clutch_db_path: Path | str | None = None,
    ot_points_pmf: dict | None = None,
) -> dict[str, dict]:
    """6-Gate Institutional Audit + Gate 7 OT & Clutch Policy matching nfl-pred governance standards."""
    gates = {}

    # Gate 1: Bi-Temporal Leakage Quarantine (fail closed on missing keys)
    g1_ok = (
        warehouse_checks.get("retrospective_rows_with_invented_knowledge", 1) == 0
        and warehouse_checks.get("travel_missing_known_at", 1) == 0
        and warehouse_checks.get("availability_post_game_rows", 1) == 0
    )
    gates["gate_1_temporal_quarantine"] = {"passed": bool(g1_ok), "details": warehouse_checks}

    # Gate 2: Warehouse Crosswalk & Geo Completeness
    g2_ok = (
        warehouse_checks.get("dim_teams_count", 0) == 30
        and warehouse_checks.get("games_with_team_logs", 0) > 5000
        and warehouse_checks.get("venues_missing_geo", 99) <= 5
    )
    gates["gate_2_warehouse_integrity"] = {
        "passed": bool(g2_ok),
        "dim_teams": warehouse_checks.get("dim_teams_count"),
        "games_with_team_logs": warehouse_checks.get("games_with_team_logs"),
        "venues_missing_geo": warehouse_checks.get("venues_missing_geo"),
    }

    # Gate 3: OOS Skill vs Elo Benchmark
    if not eval_df.empty and {"home_win", "meta_p_home", "elo_p_home"}.issubset(eval_df.columns):
        y = eval_df["home_win"].to_numpy(dtype=float)
        ll_meta = log_loss(y, eval_df["meta_p_home"].to_numpy())
        ll_elo = log_loss(y, eval_df["elo_p_home"].to_numpy())
        boot = paired_bootstrap_delta_logloss(y, eval_df["meta_p_home"].to_numpy(), eval_df["elo_p_home"].to_numpy())
        g3_ok = ll_meta < ll_elo
        gates["gate_3_beats_elo_oos"] = {
            "passed": bool(g3_ok),
            "meta_logloss": ll_meta,
            "elo_logloss": ll_elo,
            "delta": ll_meta - ll_elo,
            **boot,
        }
    else:
        gates["gate_3_beats_elo_oos"] = {"passed": False, "reason": "No evaluation rows"}

    # Gate 4: Probability Calibration (ECE < 0.035 with minimum sample floor)
    if not eval_df.empty and len(eval_df) >= 200:
        y = eval_df["home_win"].to_numpy(dtype=float)
        ece = expected_calibration_error(y, eval_df["meta_p_home"].to_numpy())
        brier = brier_score(y, eval_df["meta_p_home"].to_numpy())
        gates["gate_4_calibration"] = {"passed": bool(ece < 0.035), "ece": ece, "brier": brier, "n_games": int(len(eval_df))}
    else:
        gates["gate_4_calibration"] = {"passed": False, "n_games": int(len(eval_df))}

    # Gate 5: OT Mixture Tail Sensitivity (Sharpening A verification)
    g5_ok = not alt_comparison.empty and bool((alt_comparison["mixture_over_gaussian_ratio"] > 1.05).any())
    gates["gate_5_ot_mixture_tails"] = {
        "passed": g5_ok,
        "alt_table": alt_comparison.to_dict("records") if not alt_comparison.empty else [],
    }

    # Gate 6: Real functional Execution & Sizing Guardrails (never hardcoded True)
    gates["gate_6_risk_guardrails"] = evaluate_gate6()

    # Gate 7: OT Calibration, Feed-Observable Clutch Replay, and Conditional Total Tails
    if not eval_df.empty and "is_ot" in eval_df.columns:
        p_ot_col = "m1_p_ot" if "m1_p_ot" in eval_df.columns else ("p_ot" if "p_ot" in eval_df.columns else None)
        spread_col = "m1_mu_margin" if "m1_mu_margin" in eval_df.columns else ("mu_margin" if "mu_margin" in eval_df.columns else "close_spread")
        if p_ot_col is not None:
            g7a = ot_calibration_by_bucket(
                eval_df,
                ot_col="is_ot",
                p_ot_col=p_ot_col,
                spread_col=spread_col,
                min_bucket_games=150,
            )
        else:
            g7a = {"passed": False, "reason": "Missing p_ot column"}
    else:
        g7a = {"passed": False, "reason": "No evaluation rows or missing is_ot"}

    g7b_consistency = eval_clutch_replay_vs_brownian(
        n_states=120,
        seed=42,
        n_eval_sims=250,
        db_path=clutch_db_path,
    )
    # Count real PBP clutch games in DuckDB — synthetic-on-itself is a consistency check, NEVER a promotion gate!
    real_pbp_clutch_games = 0
    try:
        from nba_lab.core import DATA, db

        db_file = DATA / "nba.duckdb"
        if db_file.exists():
            con = db(db_file, read_only=True)
            try:
                real_pbp_clutch_games = int(
                    con.execute(
                        "SELECT COUNT(DISTINCT game_id) FROM possessions WHERE period = 4 AND clock_start <= 180"
                    ).fetchone()[0]
                )
            finally:
                con.close()
    except Exception:
        real_pbp_clutch_games = 0

    g7b_has_min_pbp = real_pbp_clutch_games >= 300
    if g7b_has_min_pbp:
        try:
            from scripts.gate7b_real_replay import run_replay as run_real_pbp_replay

            real_rep = run_real_pbp_replay()
            g7b = {
                **real_rep,
                "status": "real_pbp_replay",
                "consistency_check_only": False,
                "real_pbp_clutch_games": real_pbp_clutch_games,
                "min_real_pbp_games": 300,
                "passed": bool(real_rep.get("win_ll_vs_brownian", {}).get("beats_baseline", False)),
            }
        except Exception as exc:
            g7b = {
                **g7b_consistency,
                "status": f"real_pbp_error:{exc}",
                "consistency_check_only": True,
                "real_pbp_clutch_games": real_pbp_clutch_games,
                "min_real_pbp_games": 300,
                "passed": False,
            }
    else:
        g7b = {
            **g7b_consistency,
            "status": "pending_pbp_backfill",
            "consistency_check_only": True,
            "real_pbp_clutch_games": real_pbp_clutch_games,
            "min_real_pbp_games": 300,
            "passed": False,
        }

    if not eval_df.empty:
        g7c_df = eval_df.copy()
        if "p_under" not in g7c_df.columns and "m1_p_over_mix" in g7c_df.columns:
            g7c_df["p_under"] = 1.0 - pd.to_numeric(g7c_df["m1_p_over_mix"], errors="coerce")
        if "went_under" not in g7c_df.columns and {"total_pts", "close_total"}.issubset(g7c_df.columns):
            tot = pd.to_numeric(g7c_df["total_pts"], errors="coerce")
            ln = pd.to_numeric(g7c_df["close_total"], errors="coerce")
            g7c_df["went_under"] = np.where(tot.notna() & ln.notna() & (tot != ln), (tot < ln).astype(float), np.nan)
        tight_under = tight_spread_under_calibration(g7c_df, tight_threshold=4.0)
        cond_tails = conditional_total_tail_calibration(g7c_df, ot_points_pmf=ot_points_pmf)
        g7c_ok = bool(tight_under.get("passed", False) and cond_tails.get("passed", False))
    else:
        tight_under = {"passed": False, "n_tight_games": 0}
        cond_tails = {"passed": False, "n_games": 0}
        g7c_ok = False

    g7_ok = bool(g7a.get("passed", False) and g7b.get("passed", False) and g7c_ok)
    gates["gate_7_ot_policy"] = {
        "passed": g7_ok,
        "gate_7a_ot_calibration": g7a,
        "gate_7b_clutch_replay": g7b,
        "gate_7c_tight_and_tail": {
            "passed": g7c_ok,
            "tight_spread_under": tight_under,
            "conditional_total_tails": cond_tails,
        },
    }

    # Gate 8: RL State Causality (close_p forbidden, plus real-trajectory asof dtype parity)
    from nba_pred.self_improve import FORBIDDEN_STATE_COLS, STATE_COLS

    overlap = sorted(set(STATE_COLS) & FORBIDDEN_STATE_COLS)
    # Also verify pandas datetime as_unit("ns") causality invariant in live environment
    ns_check_ok = False
    try:
        ts_arr = pd.to_datetime(["2026-12-26T10:00:00Z", "2026-12-26T11:00:00Z"], utc=True).dt.as_unit("ns").astype("int64").to_numpy()
        t_cur_ns = int(pd.Timestamp("2026-12-26T10:00:00Z").as_unit("ns").value)
        ns_check_ok = int(np.searchsorted(ts_arr, t_cur_ns, side="right") - 1) == 0
    except Exception:
        ns_check_ok = False
    g8_ok = len(overlap) == 0 and len(STATE_COLS) >= 10 and ns_check_ok
    gates["gate_8_rl_state_causality"] = {
        "passed": bool(g8_ok),
        "state_cols": list(STATE_COLS),
        "forbidden_overlap": overlap,
        "ns_searchsorted_causal": ns_check_ok,
    }

    # Gate 9: Ledger Parity & Hash Chain + onebet_unresolved visibility
    from nba_pred.ledger_artifact import verify_ledger_chain

    ledger_check = verify_ledger_chain()
    unresolved_count = 0
    try:
        from nba_lab.core import DATA, db

        db_file = DATA / "nba.duckdb"
        if db_file.exists():
            con = db(db_file, read_only=True)
            try:
                tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
                if "onebet_unresolved" in tables:
                    unresolved_count = int(con.execute("SELECT COUNT(*) FROM onebet_unresolved").fetchone()[0])
            finally:
                con.close()
    except Exception:
        unresolved_count = -1
    gates["gate_9_ledger_parity"] = {
        "passed": bool(ledger_check.get("passed", False) and unresolved_count >= 0),
        "ledger": ledger_check,
        "onebet_unresolved_count": unresolved_count,
    }
    return gates
