"""Strict point-in-time NBA feature builder from DuckDB warehouse (supports historical + unplayed slate)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nba_lab.core import DATA, db
from nba_pred.market import devig_power

COMPETITIVE_GAME_TYPES = ("regular_season", "playoffs", "play_in", "cup_final", "nba_cup")
REF_FSM_FEATURES: tuple[str, ...] = (
    "ref_crew_pf_fsm",
    "ref_crew_fta_fsm",
    "ref_crew_pts_fsm",
    "ref_crew_margin_fsm",
)


def _compute_elo_series(games_df: pd.DataFrame, k: float = 20.0, hca: float = 70.0, carryover: float = 0.75) -> pd.DataFrame:
    """Compute strictly pre-game Elo ratings with margin-of-victory multiplier and season regression."""
    elo: dict[str, float] = {}
    last_season: int | None = None
    h_pre, a_pre = [], []

    for row in games_df.itertuples():
        season = int(row.season)
        if last_season is not None and season != last_season:
            for tid in list(elo):
                elo[tid] = carryover * elo[tid] + (1.0 - carryover) * 1500.0
        last_season = season

        ht, at = str(row.home_team_id), str(row.away_team_id)
        eh = elo.get(ht, 1500.0)
        ea = elo.get(at, 1500.0)
        h_pre.append(eh)
        a_pre.append(ea)

        if pd.notna(row.home_pts) and pd.notna(row.away_pts):
            margin = float(row.home_pts - row.away_pts)
            win = 1.0 if margin > 0 else 0.0
            adj_hca = 0.0 if getattr(row, "neutral_site", False) else hca
            exp_h = 1.0 / (1.0 + 10.0 ** (-(eh + adj_hca - ea) / 400.0))
            mov_mult = ((abs(margin) + 3.0) ** 0.8) / (7.5 + 0.006 * abs(eh - ea))
            delta = k * mov_mult * (win - exp_h)
            elo[ht] = eh + delta
            elo[at] = ea - delta

    return pd.DataFrame({"home_elo_pre": h_pre, "away_elo_pre": a_pre}, index=games_df.index)


def _compute_rolling_team_features(team_logs: pd.DataFrame) -> pd.DataFrame:
    """Strictly lagged (shift(1)) exponential moving averages per team over competitive games only."""
    df = team_logs.sort_values(["team_id", "game_date", "game_id"]).copy()
    df["fg3_rate"] = df["fg3a"] / df["fga"].clip(lower=1)
    df["ft_rate"] = df["fta"] / df["fga"].clip(lower=1)
    df["fg3_pct"] = df["fg3m"] / df["fg3a"].clip(lower=1)
    df["tov_pct"] = df["tov"] / df["poss"].clip(lower=1)
    df["oreb_pct"] = df["oreb"] / (df["oreb"] + df["dreb"]).clip(lower=1)

    metrics = [
        "off_rating", "def_rating", "net_rating", "pace",
        "efg_pct", "ts_pct", "fg3_rate", "fg3_pct", "ft_rate", "tov_pct", "oreb_pct", "pts",
    ]
    for col in metrics:
        shifted = df.groupby("team_id")[col].shift(1)
        df[f"{col}_ema10"] = shifted.groupby(df["team_id"]).transform(lambda s: s.ewm(span=10, min_periods=1).mean())
        df[f"{col}_ema25"] = shifted.groupby(df["team_id"]).transform(lambda s: s.ewm(span=25, min_periods=1).mean())

    # Season progress computed strictly on regular-season games
    df["is_rs"] = (df["game_type"] == "regular_season").astype(int)
    df["season_games_played"] = df.groupby(["season", "team_id"])["is_rs"].transform(lambda s: s.shift(1).expanding().sum()).fillna(0.0)
    rs_wins = np.where(df["is_rs"] == 1, df["win"].astype(float), 0.0)
    df["_rs_win"] = rs_wins
    df["season_wins_prior"] = df.groupby(["season", "team_id"])["_rs_win"].transform(lambda s: s.shift(1).expanding().sum()).fillna(0.0)
    df["season_win_pct_prior"] = np.where(df["season_games_played"] > 0, df["season_wins_prior"] / df["season_games_played"], 0.5)
    df["fg3_hot_streak"] = (df["fg3_pct_ema10"] - df["fg3_pct_ema25"]).fillna(0.0)
    return df


def _compute_injury_impact(con, games_df: pd.DataFrame) -> pd.DataFrame:
    """Point-in-time ASOF availability join (known_at <= scheduled_start - 60m) weighted by prior RAPM & minutes."""
    if games_df.empty:
        return pd.DataFrame(index=games_df.index)

    avail = con.execute(
        """
        WITH game_cutoffs AS (
            SELECT game_id, season, home_team_id, away_team_id,
                   scheduled_start - INTERVAL '60 minutes' AS decision_time
            FROM games
            WHERE scheduled_start IS NOT NULL
        ), latest_avail AS (
            SELECT a.game_id, a.player_id, a.team_id, a.status,
                   ROW_NUMBER() OVER (PARTITION BY a.game_id, a.player_id ORDER BY a.known_at DESC, a.record_id) AS rn
            FROM availability a
            JOIN game_cutoffs gc ON gc.game_id = a.game_id
            WHERE a.known_at IS NOT NULL AND a.known_at <= gc.decision_time
        ), player_prior_min AS (
            SELECT player_id, season, AVG(min) AS avg_min
            FROM player_game_logs
            WHERE min > 0
            GROUP BY player_id, season
        )
        SELECT la.game_id, la.player_id, la.team_id, la.status,
               r.rating AS prior_rapm,
               COALESCE(pm.avg_min, 12.0) AS prior_min
        FROM latest_avail la
        JOIN game_cutoffs gc ON gc.game_id = la.game_id
        LEFT JOIN openrapm r ON r.player_id = la.player_id AND r.season = gc.season - 1
        LEFT JOIN player_prior_min pm ON pm.player_id = la.player_id AND pm.season = gc.season - 1
        WHERE la.rn = 1
        """
    ).df()

    status_prob = {
        "out": 1.0,
        "doubtful": 0.75,
        "questionable": 0.25,
        "probable": 0.05,
        "available": 0.0,
    }
    if avail.empty:
        return pd.DataFrame(
            {"home_missing_rapm": 0.0, "away_missing_rapm": 0.0, "home_out_count": 0.0, "away_out_count": 0.0},
            index=games_df.index,
        )

    avail["out_prob"] = avail["status"].astype(str).str.lower().map(lambda s: status_prob.get(s, 0.0))
    # When prior_rapm is missing (e.g. 2019 or rookies), approximate impact from prior minutes share
    fallback_impact = (avail["prior_min"] - 14.0).clip(lower=0.0, upper=22.0) * 0.14
    effective_rapm = avail["prior_rapm"].fillna(fallback_impact).clip(lower=-0.5, upper=7.0)
    avail["impact_loss"] = avail["out_prob"] * effective_rapm * (avail["prior_min"].clip(lower=4.0, upper=36.0) / 28.0)
    # Count only meaningful rotation absences (>= 12 prior mpg)
    avail["is_out"] = ((avail["out_prob"] >= 0.75) & (avail["prior_min"] >= 12.0)).astype(float)

    by_team = avail.groupby(["game_id", "team_id"], as_index=False).agg(
        missing_rapm=("impact_loss", "sum"),
        out_count=("is_out", "sum"),
    )

    h = games_df[["game_id", "home_team_id"]].merge(
        by_team, left_on=["game_id", "home_team_id"], right_on=["game_id", "team_id"], how="left"
    )
    a = games_df[["game_id", "away_team_id"]].merge(
        by_team, left_on=["game_id", "away_team_id"], right_on=["game_id", "team_id"], how="left"
    )
    return pd.DataFrame(
        {
            "home_missing_rapm": h["missing_rapm"].fillna(0.0).to_numpy(),
            "away_missing_rapm": a["missing_rapm"].fillna(0.0).to_numpy(),
            "home_out_count": h["out_count"].fillna(0.0).to_numpy(),
            "away_out_count": a["out_count"].fillna(0.0).to_numpy(),
        },
        index=games_df.index,
    )


def _compute_referee_fsm(con, games_df: pd.DataFrame) -> pd.DataFrame:
    """Strictly ASOF Shrunk Referee FSM features.

    Joins `official_assignments` at `known_at <= scheduled_start - 60m` using actual
    publish `known_at`, computes strictly causal prior season-demeaned deviations for
    (total_pf, total_fta, total_pts, home_margin), and shrinks each official by n / (n + 40).
    """
    zero_df = pd.DataFrame(
        {
            "ref_crew_pf_fsm": 0.0,
            "ref_crew_fta_fsm": 0.0,
            "ref_crew_pts_fsm": 0.0,
            "ref_crew_margin_fsm": 0.0,
            "ref_crew_n_known": 0.0,
        },
        index=games_df.index,
    )
    if games_df.empty:
        return zero_df

    try:
        oa = con.execute(
            """
            SELECT DISTINCT
                oa.game_id,
                oa.official_name
            FROM official_assignments oa
            JOIN games g ON g.game_id = oa.game_id
            WHERE oa.game_id IS NOT NULL
              AND oa.official_name IS NOT NULL
              AND oa.known_at IS NOT NULL
              AND g.scheduled_start IS NOT NULL
              AND oa.known_at <= (g.scheduled_start - INTERVAL '60 minutes')
            """
        ).df()
    except Exception:
        return zero_df

    if oa.empty:
        return zero_df

    # Completed game outcomes for foul/scoring/margin residuals
    try:
        game_stats = con.execute(
            """
            SELECT
                h.game_id,
                (h.pf + a.pf) AS total_pf,
                (h.fta + a.fta) AS total_fta,
                (h.pts + a.pts) AS total_pts,
                (h.pts - a.pts) AS home_margin
            FROM team_game_logs h
            JOIN team_game_logs a ON a.game_id = h.game_id AND a.is_home = FALSE
            WHERE h.is_home = TRUE
              AND h.pts IS NOT NULL AND a.pts IS NOT NULL
            """
        ).df()
    except Exception:
        game_stats = pd.DataFrame(columns=["game_id", "total_pf", "total_fta", "total_pts", "home_margin"])

    # Map game_id -> list of ASOF-known official names
    crew_map: dict[str, list[str]] = {}
    for r in oa.itertuples():
        crew_map.setdefault(str(r.game_id), []).append(str(r.official_name))

    stats_map: dict[str, tuple[float, float, float, float]] = {}
    for r in game_stats.itertuples():
        stats_map[str(r.game_id)] = (
            float(r.total_pf) if pd.notna(r.total_pf) else np.nan,
            float(r.total_fta) if pd.notna(r.total_fta) else np.nan,
            float(r.total_pts) if pd.notna(r.total_pts) else np.nan,
            float(r.home_margin) if pd.notna(r.home_margin) else np.nan,
        )

    # Track strictly causal season means and per-official shrunk cumulative deviations
    season_sums: dict[int, np.ndarray] = {}
    season_cnts: dict[int, int] = {}
    ref_sums: dict[str, np.ndarray] = {}
    ref_cnts: dict[str, int] = {}

    out_rows = np.zeros((len(games_df), 5), dtype=float)
    for pos, r in enumerate(games_df.itertuples()):
        gid = str(r.game_id)
        season = int(r.season)
        refs = crew_map.get(gid, [])
        if refs:
            vals = []
            for ref in refs:
                n_r = ref_cnts.get(ref, 0)
                if n_r > 0:
                    w = n_r / (n_r + 40.0)
                    vals.append(w * (ref_sums[ref] / n_r))
                else:
                    vals.append(np.zeros(4, dtype=float))
            mean_fsm = np.mean(vals, axis=0)
            out_rows[pos, :4] = mean_fsm
            out_rows[pos, 4] = float(len(refs))

        # Update causal season baseline & official histories strictly AFTER this game
        st = stats_map.get(gid)
        if st is not None and all(np.isfinite(x) for x in st):
            vec = np.array(st, dtype=float)
            s_cnt = season_cnts.get(season, 0)
            if s_cnt > 0:
                s_mean = season_sums[season] / s_cnt
            else:
                s_mean = vec
            dev = vec - s_mean
            season_sums[season] = season_sums.get(season, np.zeros(4, dtype=float)) + vec
            season_cnts[season] = s_cnt + 1

            if refs and s_cnt > 0:
                for ref in refs:
                    ref_sums[ref] = ref_sums.get(ref, np.zeros(4, dtype=float)) + dev
                    ref_cnts[ref] = ref_cnts.get(ref, 0) + 1

    return pd.DataFrame(
        {
            "ref_crew_pf_fsm": out_rows[:, 0],
            "ref_crew_fta_fsm": out_rows[:, 1],
            "ref_crew_pts_fsm": out_rows[:, 2],
            "ref_crew_margin_fsm": out_rows[:, 3],
            "ref_crew_n_known": out_rows[:, 4],
        },
        index=games_df.index,
    )


def ablate_ref_features(
    y: np.ndarray,
    p_with_ref: np.ndarray,
    p_without_ref: np.ndarray,
    ref_cols: tuple[str, ...] | list[str] = REF_FSM_FEATURES,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, object]:
    """Drop referee FSM features if paired bootstrap delta log-loss 95% CI includes 0."""
    from nba_pred.audit import paired_bootstrap_delta_logloss

    boot = paired_bootstrap_delta_logloss(y, p_with_ref, p_without_ref, n_boot=n_boot, seed=seed)
    includes_zero = bool(boot["ci_low"] <= 0.0 <= boot["ci_high"])
    keep = bool((not includes_zero) and (boot["ci_high"] < 0.0))
    return {
        "keep_ref_features": keep,
        "dropped_cols": [] if keep else list(ref_cols),
        "includes_zero": includes_zero,
        **boot,
    }


def extract_exchange_anchors(con, game_id: str) -> pd.DataFrame:
    """Pull latest Pinnacle/1xBet quotes from ``market_quotes`` for anchor diagnostics."""
    return con.execute(
        """
        SELECT bookmaker, market, period, selection, player_name, line, decimal_price, known_at
        FROM market_quotes
        WHERE game_id = ? AND bookmaker IN ('pinnacle', '1xbet')
        ORDER BY known_at DESC
        """,
        [str(game_id)],
    ).df()


def _extract_market_benchmarks(con) -> pd.DataFrame:
    """Extract true open vs close lines/probabilities WITHOUT leaking close into open."""
    odds = con.execute(
        """
        SELECT game_id, provider, market, selection, price_role, line, decimal_price
        FROM daily_odds
        WHERE game_id IS NOT NULL
          AND market IN ('spreads', 'totals', 'h2h')
          AND price_role IN ('open', 'close', 'daily_unknown')
        """
    ).df()
    if odds.empty:
        return pd.DataFrame(columns=["game_id"])

    # Pair home/away ML per provider + role before devigging, then take median across providers
    h2h = odds[(odds["market"] == "h2h") & odds["decimal_price"].notna() & (odds["decimal_price"] > 1.0)]
    ml_records: list[dict] = []
    if not h2h.empty:
        piv_ml = h2h.pivot_table(
            index=["game_id", "price_role", "provider"], columns="selection", values="decimal_price", aggfunc="median"
        ).reset_index()
        if {"home", "away"}.issubset(piv_ml.columns):
            piv_ml = piv_ml.dropna(subset=["home", "away"])
            piv_ml["home_prob"] = [devig_power(1.0 / h, 1.0 / a)[0] for h, a in zip(piv_ml["home"], piv_ml["away"])]
            ml_agg = piv_ml.groupby(["game_id", "price_role"], as_index=False)["home_prob"].median()
            for r in ml_agg.itertuples():
                ml_records.append({"game_id": str(r.game_id), "col": f"{r.price_role}_ml_home_prob", "val": float(r.home_prob)})

    piv_rows: dict[str, dict] = {}
    for rec in ml_records:
        piv_rows.setdefault(rec["game_id"], {"game_id": rec["game_id"]})[rec["col"]] = rec["val"]

    lines_agg = (
        odds[odds["line"].notna() & (((odds["market"] == "spreads") & (odds["selection"] == "home")) | ((odds["market"] == "totals") & (odds["selection"] == "over")))]
        .groupby(["game_id", "market", "price_role"], as_index=False)["line"]
        .median()
    )
    for r in lines_agg.itertuples():
        g = piv_rows.setdefault(str(r.game_id), {"game_id": str(r.game_id)})
        suffix = "spread_home" if r.market == "spreads" else "total"
        g[f"{r.price_role}_{suffix}"] = float(r.line)

    out = pd.DataFrame(list(piv_rows.values()))
    if out.empty:
        return out
    # Strictly separate TRUE open vs close (daily_unknown is historical close proxy, NEVER open!)
    out["open_spread"] = out.get("open_spread_home", pd.Series(np.nan, index=out.index))
    out["close_spread"] = out.get("close_spread_home", pd.Series(np.nan, index=out.index)).combine_first(
        out.get("daily_unknown_spread_home", pd.Series(np.nan, index=out.index))
    )
    out["open_total"] = out.get("open_total", pd.Series(np.nan, index=out.index))
    out["close_total"] = out.get("close_total", pd.Series(np.nan, index=out.index)).combine_first(
        out.get("daily_unknown_total", pd.Series(np.nan, index=out.index))
    )
    out["open_ml_prob"] = out.get("open_ml_home_prob", pd.Series(np.nan, index=out.index))
    out["close_ml_prob"] = out.get("close_ml_home_prob", pd.Series(np.nan, index=out.index)).combine_first(
        out.get("daily_unknown_ml_home_prob", pd.Series(np.nan, index=out.index))
    )
    return out


def build_game_feature_table(
    db_path: Path | None = None,
    min_season: int = 2019,
    include_unplayed: bool = False,
) -> pd.DataFrame:
    """Assemble strict point-in-time game modeling dataset from DuckDB."""
    con = db(db_path or (DATA / "nba.duckdb"), read_only=True)
    join_type = "LEFT JOIN" if include_unplayed else "JOIN"
    games_raw = con.execute(
        f"""
        SELECT g.game_id, g.season, g.game_type, g.game_date, g.scheduled_start,
               g.home_team_id, g.away_team_id, g.arena_name, g.neutral_site,
               v.altitude_m,
               ht.pts AS home_pts, awt.pts AS away_pts,
               ht.min AS home_min,
               (ht.pts - awt.pts) AS home_margin,
               (ht.pts + awt.pts) AS total_pts,
               CASE WHEN ht.pts IS NOT NULL AND awt.pts IS NOT NULL THEN (CASE WHEN ht.pts > awt.pts THEN 1 ELSE 0 END) ELSE NULL END AS home_win,
               CASE WHEN ht.min IS NOT NULL AND (ht.min > 245.0 OR (ht.min > 50.0 AND ht.min < 100.0)) THEN 1 ELSE 0 END AS is_ot
        FROM games g
        {join_type} team_game_logs ht ON ht.game_id = g.game_id AND ht.team_id = g.home_team_id
        {join_type} team_game_logs awt ON awt.game_id = g.game_id AND awt.team_id = g.away_team_id
        LEFT JOIN venues v ON LOWER(v.arena_name) = LOWER(g.arena_name)
        WHERE g.season >= ?
          AND COALESCE(g.game_type, 'regular_season') IN ('regular_season', 'playoffs', 'play_in', 'cup_final', 'nba_cup')
        ORDER BY g.game_date, g.scheduled_start, g.game_id
        """,
        [min_season],
    ).df()

    team_logs = con.execute(
        """
        SELECT t.*, COALESCE(g.game_type, 'unknown') AS game_type
        FROM team_game_logs t
        JOIN games g ON g.game_id = t.game_id
        WHERE t.season >= ?
          AND COALESCE(g.game_type, '') IN ('regular_season', 'playoffs', 'play_in', 'cup_final', 'nba_cup')
        """,
        [min_season - 1],
    ).df()

    travel = con.execute(
        """
        SELECT game_id, team_id, rest_hours, is_b2b, games_in_4d, games_in_6d,
               distance_km, timezone_shift_hours, altitude_change_m
        FROM travel_context
        WHERE known_at IS NOT NULL
        """
    ).df()

    inj = _compute_injury_impact(con, games_raw)
    ref_fsm = _compute_referee_fsm(con, games_raw)
    mkt = _extract_market_benchmarks(con)
    con.close()

    if games_raw.empty:
        return games_raw

    elo_df = _compute_elo_series(games_raw)

    # Strictly lagged league scoring drift (rolling 50-game mean total prior to each game)
    games_raw["league_total_ema50"] = (
        games_raw["total_pts"].shift(1).ewm(span=80, min_periods=10).mean().bfill().fillna(224.0)
    )

    # Include unplayed games as placeholder rows for rolling team lookup if include_unplayed=True
    if include_unplayed:
        unplayed = games_raw[games_raw["home_pts"].isna()][["game_id", "season", "game_type", "game_date", "home_team_id", "away_team_id"]]
        extra_logs = []
        for r in unplayed.itertuples():
            extra_logs.append({"game_id": r.game_id, "season": r.season, "game_type": r.game_type, "game_date": r.game_date, "team_id": r.home_team_id, "win": np.nan, "fg3a": 1, "fga": 1, "fg3m": 0, "fta": 0, "tov": 0, "poss": 1, "oreb": 0, "dreb": 1})
            extra_logs.append({"game_id": r.game_id, "season": r.season, "game_type": r.game_type, "game_date": r.game_date, "team_id": r.away_team_id, "win": np.nan, "fg3a": 1, "fga": 1, "fg3m": 0, "fta": 0, "tov": 0, "poss": 1, "oreb": 0, "dreb": 1})
        if extra_logs:
            team_logs = pd.concat([team_logs, pd.DataFrame(extra_logs)], ignore_index=True).drop_duplicates(subset=["game_id", "team_id"], keep="first")

    roll = _compute_rolling_team_features(team_logs)
    keep_cols = [
        "game_id", "team_id", "season_games_played", "season_win_pct_prior", "fg3_hot_streak",
        "off_rating_ema10", "def_rating_ema10", "net_rating_ema10", "pace_ema10", "efg_pct_ema10", "ts_pct_ema10", "fg3_rate_ema10", "ft_rate_ema10", "tov_pct_ema10", "oreb_pct_ema10",
        "off_rating_ema25", "def_rating_ema25", "net_rating_ema25", "pace_ema25",
    ]
    roll_sub = roll[keep_cols]

    df = games_raw.join(elo_df).join(inj).join(ref_fsm)
    df = df.merge(roll_sub.add_prefix("home_"), left_on=["game_id", "home_team_id"], right_on=["home_game_id", "home_team_id"], how="left")
    df = df.merge(roll_sub.add_prefix("away_"), left_on=["game_id", "away_team_id"], right_on=["away_game_id", "away_team_id"], how="left")

    if not travel.empty:
        df = df.merge(travel.add_prefix("home_"), left_on=["game_id", "home_team_id"], right_on=["home_game_id", "home_team_id"], how="left")
        df = df.merge(travel.add_prefix("away_"), left_on=["game_id", "away_team_id"], right_on=["away_game_id", "away_team_id"], how="left")

    if not mkt.empty:
        df = df.merge(mkt, on="game_id", how="left")

    df["elo_diff"] = df["home_elo_pre"] - df["away_elo_pre"]
    df["net_rtg_diff_10"] = (df["home_net_rating_ema10"] - df["away_net_rating_ema10"]).fillna(0.0)
    df["net_rtg_diff_25"] = (df["home_net_rating_ema25"] - df["away_net_rating_ema25"]).fillna(0.0)
    df["expected_pace"] = 0.5 * (df["home_pace_ema10"].fillna(99.0) + df["away_pace_ema10"].fillna(99.0))
    df["expected_home_ortg"] = 0.5 * (df["home_off_rating_ema10"].fillna(113.0) + df["away_def_rating_ema10"].fillna(113.0))
    df["expected_away_ortg"] = 0.5 * (df["away_off_rating_ema10"].fillna(113.0) + df["home_def_rating_ema10"].fillna(113.0))
    df["pace_efficiency_total"] = df["expected_pace"] * (df["expected_home_ortg"] + df["expected_away_ortg"]) / 100.0
    # Symmetric 144h rest fill for season openers
    df["rest_diff_hours"] = df["home_rest_hours"].fillna(144.0).clip(upper=144.0) - df["away_rest_hours"].fillna(144.0).clip(upper=144.0)
    df["home_b2b_flag"] = df["home_is_b2b"].fillna(False).astype(float)
    df["away_b2b_flag"] = df["away_is_b2b"].fillna(False).astype(float)
    df["b2b_diff"] = df["away_b2b_flag"] - df["home_b2b_flag"]
    df["travel_km_diff"] = df["away_distance_km"].fillna(0.0) - df["home_distance_km"].fillna(0.0)
    df["altitude_high_flag"] = (df["altitude_m"].fillna(100.0) >= 1000.0).astype(float)
    df["altitude_fatigue"] = df["altitude_high_flag"] * df["away_b2b_flag"]
    df["injury_rapm_diff"] = df["away_missing_rapm"] - df["home_missing_rapm"]
    df["fg3_streak_diff"] = df["home_fg3_hot_streak"].fillna(0.0) - df["away_fg3_hot_streak"].fillna(0.0)
    df["is_playoff"] = (df["game_type"] == "playoffs").astype(float)
    avg_gp = 0.5 * (df["home_season_games_played"].fillna(0.0) + df["away_season_games_played"].fillna(0.0))
    df["season_progress"] = (avg_gp / 82.0).clip(0.0, 1.0)
    df["late_tank_mismatch"] = np.where(
        (df["season_progress"] > 0.72) & (df["is_playoff"] == 0.0),
        np.abs(df["home_season_win_pct_prior"].fillna(0.5) - df["away_season_win_pct_prior"].fillna(0.5)),
        0.0,
    )
    return df
