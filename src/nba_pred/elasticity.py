"""Empirical Bayes With/Without Star Minutes & Usage Elasticity Engine (Doubt 3 fix).
Estimates shrunk per-teammate deltas (delta_min, delta_pts_pm, delta_ast_pm, delta_reb_pm)
strictly from historical player_game_logs prior to decision_date.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from nba_lab.core import DATA, db


def compute_with_without_elasticity(
    *,
    team_id: str,
    absent_player_ids: list[str],
    before_date: str,
    min_season: int = 2024,
    shrinkage_k: float = 15.0,
) -> pd.DataFrame:
    """Estimate how remaining rotation players' minutes and per-minute rates shift when `absent_player_ids` sit."""
    if not absent_player_ids:
        return pd.DataFrame()
    con = db(DATA / "nba.duckdb", read_only=True)
    logs = con.execute(
        """
        SELECT p.game_id, p.game_date, p.player_id, COALESCE(dp.full_name, p.player_id) AS player_name,
               p.min, p.pts, p.reb, p.ast, p.fg3m
        FROM player_game_logs p
        LEFT JOIN dim_players dp ON dp.player_id = p.player_id
        WHERE p.team_id = ?
          AND p.season >= ?
          AND p.game_date < ?::DATE
          AND p.min > 0
        ORDER BY p.game_date
        """,
        [str(team_id), min_season, before_date],
    ).df()
    con.close()
    if logs.empty:
        return pd.DataFrame()

    # Identify historical games where at least one of `absent_player_ids` did NOT play (or played 0 min)
    games_played_by_absent = set(logs[logs["player_id"].isin([str(x) for x in absent_player_ids])]["game_id"])
    all_team_games = set(logs["game_id"])
    wo_games = all_team_games - games_played_by_absent
    if len(wo_games) < 2 or len(games_played_by_absent) < 3:
        return pd.DataFrame()

    logs["is_wo"] = logs["game_id"].isin(wo_games)
    logs["pts_pm"] = logs["pts"] / logs["min"].clip(lower=1.0)
    logs["ast_pm"] = logs["ast"] / logs["min"].clip(lower=1.0)
    logs["reb_pm"] = logs["reb"] / logs["min"].clip(lower=1.0)

    active = logs[~logs["player_id"].isin([str(x) for x in absent_player_ids])]
    agg = active.groupby(["player_id", "player_name", "is_wo"], as_index=False).agg(
        n=("game_id", "count"),
        min_avg=("min", "mean"),
        pts_pm=("pts_pm", "mean"),
        ast_pm=("ast_pm", "mean"),
        reb_pm=("reb_pm", "mean"),
    )
    w_df = agg[~agg["is_wo"]].set_index("player_id")
    wo_df = agg[agg["is_wo"]].set_index("player_id")
    both = w_df.merge(wo_df, left_index=True, right_index=True, suffixes=("_with", "_wo"), how="inner")
    both = both[(both["n_with"] >= 5) & (both["min_avg_with"] >= 14.0)].copy()
    if both.empty:
        return pd.DataFrame()

    # Empirical Bayes shrinkage: shrink raw delta toward 0 by n_wo / (n_wo + k)
    shrink = both["n_wo"] / (both["n_wo"] + shrinkage_k)
    both["delta_min_shrunk"] = shrink * (both["min_avg_wo"] - both["min_avg_with"])
    both["delta_pts_pm_shrunk"] = shrink * (both["pts_pm_wo"] - both["pts_pm_with"])
    both["delta_ast_pm_shrunk"] = shrink * (both["ast_pm_wo"] - both["ast_pm_with"])
    both["delta_reb_pm_shrunk"] = shrink * (both["reb_pm_wo"] - both["reb_pm_with"])
    both["est_pts_delta"] = (both["min_avg_with"] + both["delta_min_shrunk"]) * (both["pts_pm_with"] + both["delta_pts_pm_shrunk"]) - (both["min_avg_with"] * both["pts_pm_with"])
    return both.reset_index()[
        ["player_id", "player_name_with", "n_with", "n_wo", "min_avg_with", "delta_min_shrunk", "delta_pts_pm_shrunk", "delta_ast_pm_shrunk", "est_pts_delta"]
    ].rename(columns={"player_name_with": "player_name"}).sort_values("est_pts_delta", ascending=False)
