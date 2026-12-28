"""Cross-book price diagnostic with 3 sanity filters, XReg+Q9 props fair probs, and EV_raw.

Filters:
1. Freshness: ``book_ts_delta_min = |pinnacle.source_updated_at - 1xbet.source_updated_at| <= 15.0``.
2. Player-team sanity: normalizes ``"Last, First"`` -> ``"First Last"`` and checks ``dim_players`` roster.
3. Injury flag: flags latest ``availability`` status in ``('out', 'doubtful', 'questionable', 'day-to-day')``.

Candidate rule: clean (all 3 filters pass) AND ``closer_to_pinnacle`` AND ``ev_raw >= 0.03``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import duckdb
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nba_lab.reference import normalize_player_name
from nba_pred.market import devig_power
from nba_pred.props import build_upcoming_player_snapshots

DB_PATH = ROOT / "data" / "warehouse" / "nba.duckdb"
SLATE_PATH = ROOT / "reports" / "upcoming_slate_predictions.json"
BUNDLE_PATH = ROOT / "models" / "nba_desk_bundle.joblib"
OUT_PATH = ROOT / "reports" / "cross_book_diagnostic.json"

_INJURY_STATUSES = ("out", "doubtful", "questionable", "day-to-day", "suspension")
_PROP_TARGET_MAP = {
    "player_players_points": "pts",
    "player_players_points_assists_rebounds": "pra",
}


def _norm_player_name(name: str | None) -> str:
    return normalize_player_name(name)


def _family(market: str, player_name: str | None) -> str:
    m = (market or "").lower()
    if player_name or m.startswith("player_"):
        return "props"
    if "teamtotal" in m:
        return "team_totals"
    if "total" in m:
        return "totals"
    if "spread" in m:
        return "spreads"
    if m == "h2h":
        return "h2h"
    return m


def _pair_devig_book(df: pd.DataFrame, book: str) -> pd.DataFrame:
    sub = df[df["bookmaker"] == book].copy()
    if sub.empty:
        return pd.DataFrame()
    sub["player_key"] = sub["player_name"].fillna("")
    sub["line_key"] = pd.to_numeric(sub["line"], errors="coerce")
    sub = sub[sub["line_key"].notna() | ~sub["market"].astype(str).str.contains("total|spread|player_", case=False, na=False)].copy()
    sub["line_key"] = sub["line_key"].fillna(0.0).round(2)
    # Restrict two-way markets to genuine paired opposing sides (exclude milestone '10+'/'15+' one-way props)
    sel_l = sub["selection"].astype(str).str.lower()
    is_milestone = sel_l.str.endswith("+")
    sub = sub[~is_milestone].copy()
    sub = sub.sort_values("known_at", na_position="first").drop_duplicates(
        subset=["game_id", "market", "period", "player_key", "line_key", "selection"],
        keep="last",
    )

    records: list[dict[str, Any]] = []
    grp_cols = ["game_id", "market", "period", "player_key", "line_key"]
    for key, gdf in sub.groupby(grp_cols, sort=False):
        if len(gdf) != 2:
            continue
        gdf = gdf.sort_values("selection")
        r0, r1 = gdf.iloc[0], gdf.iloc[1]
        p0_raw = 1.0 / float(r0["decimal_price"])
        p1_raw = 1.0 / float(r1["decimal_price"])
        if not (0.001 < p0_raw < 0.999 and 0.001 < p1_raw < 0.999):
            continue
        f0, f1 = devig_power(p0_raw, p1_raw)
        gid, mkt, per, pkey, lkey = key
        for row, fair_p in ((r0, f0), (r1, f1)):
            records.append(
                {
                    "game_id": str(gid),
                    "market": str(mkt),
                    "period": str(per),
                    "player_key": str(pkey),
                    "line_key": float(lkey),
                    "selection": str(row["selection"]),
                    f"{book}_dec": float(row["decimal_price"]),
                    f"{book}_fair": float(fair_p),
                    f"{book}_updated_at": row["source_updated_at"],
                }
            )
    return pd.DataFrame(records)


def _load_bundle_and_slate() -> tuple[dict[str, dict], Any, dict]:
    slate_by_gid: dict[str, dict] = {}
    if SLATE_PATH.exists():
        for row in json.loads(SLATE_PATH.read_text(encoding="utf-8")):
            slate_by_gid[str(row["game_id"])] = row
    m1 = None
    props_models: dict = {}
    if BUNDLE_PATH.exists():
        try:
            bundle = joblib.load(BUNDLE_PATH)
            m1 = bundle.get("m1")
            props_models = bundle.get("props_models") or {}
        except Exception:
            m1, props_models = None, {}
    return slate_by_gid, m1, props_models


def _build_prop_snap_cache(
    merged: pd.DataFrame,
    roster_map: dict[str, tuple[str, str]],
    meta_map: dict[str, dict],
    slate_by_gid: dict[str, dict],
) -> dict[tuple[str, str], pd.DataFrame]:
    """Precompute XReg+Q9 input snapshot row once per (game_id, player_id)."""
    needed: dict[tuple[str, str], tuple[str, bool, float]] = {}
    for rec in merged.to_dict("records"):
        mkt = str(rec["market"])
        if mkt not in _PROP_TARGET_MAP:
            continue
        gid = str(rec["game_id"])
        pkey = str(rec["player_key"])
        mm = meta_map.get(gid, {})
        match_p = roster_map.get(_norm_player_name(pkey))
        if match_p is None:
            continue
        pid, tid = match_p
        home_tid = str(mm.get("home_team_id", ""))
        away_tid = str(mm.get("away_team_id", ""))
        if tid not in (home_tid, away_tid):
            continue
        is_home = tid == home_tid
        gdate = str(mm.get("game_date", "2026-12-25"))[:10]
        sl = slate_by_gid.get(gid, {})
        vac = float(sl.get("home_missing_rapm", 0.0) if is_home else sl.get("away_missing_rapm", 0.0)) * 10.0
        needed[(gid, pid)] = (gdate, is_home, vac)

    from nba_pred.prop_context import build_prop_context

    cache: dict[tuple[str, str], pd.DataFrame] = {}
    for (gid, pid) in needed:
        try:
            ctx = build_prop_context(gid, pid)
        except Exception:
            continue
        snaps = build_upcoming_player_snapshots(
            [pid],
            as_of_date=ctx["game_date"],
            is_home=ctx["is_home"],
            opp_def_rating_ema10=ctx["opp_def_rating_ema10"],
            expected_game_pace=ctx["expected_game_pace"],
            expected_team_ortg=ctx["expected_team_ortg"],
            rest_hours=ctx["rest_hours"],
            is_b2b=ctx["is_b2b"],
            delta_vacant_minutes=ctx["delta_vacant_minutes"],
            is_playoff=ctx["is_playoff"],
            min_season=2025,
        )
        if snaps.empty:
            continue
        cache[(gid, pid)] = snaps.iloc[[0]]
    return cache


def run_diagnostic(max_ts_delta_min: float = 15.0, min_ev_raw: float = 0.03) -> dict[str, Any]:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    try:
        qdf = con.execute(
            """
            SELECT q.game_id, CAST(g.game_date AS VARCHAR) AS game_date,
                   g.home_team_id, g.away_team_id,
                   ht.abbreviation AS home_abbr, awt.abbreviation AS away_abbr,
                   q.bookmaker, q.market, q.period, q.selection,
                   q.player_name, q.line, q.decimal_price,
                   q.source_updated_at, q.known_at
            FROM market_quotes q
            JOIN games g ON g.game_id = q.game_id
            JOIN dim_teams ht ON ht.team_id = g.home_team_id
            JOIN dim_teams awt ON awt.team_id = g.away_team_id
            WHERE q.game_id IS NOT NULL
              AND q.bookmaker IN ('pinnacle', '1xbet')
              AND q.decimal_price > 1.01
              AND q.period = 'full_game'
            """
        ).df()

        roster_df = con.execute(
            """
            SELECT dp.player_id, dp.full_name, dp.team_id, COALESCE(dp.is_active, FALSE) AS is_active
            FROM dim_players dp
            LEFT JOIN dim_teams dt ON dt.team_id = dp.team_id
            WHERE dp.full_name IS NOT NULL
              AND COALESCE(dp.player_id, '') NOT LIKE 'espn:%'
              AND dt.team_id IS NOT NULL
            ORDER BY COALESCE(dp.is_active, FALSE) DESC, dp.player_id DESC
            """
        ).df()
        roster_map: dict[str, tuple[str, str]] = {}
        roster_all_by_name: dict[str, list[tuple[str, str]]] = {}
        for r in roster_df.itertuples():
            nm = _norm_player_name(r.full_name)
            if not nm or not r.team_id:
                continue
            entry = (str(r.player_id), str(r.team_id))
            roster_all_by_name.setdefault(nm, []).append(entry)
            if nm not in roster_map and bool(r.is_active):
                roster_map[nm] = entry
        for nm, cands in roster_all_by_name.items():
            if nm not in roster_map and cands:
                roster_map[nm] = cands[0]

        gids_in_q = sorted(qdf["game_id"].dropna().astype(str).unique().tolist())
        injury_map: dict[tuple[str, str], str] = {}
        injury_name_map: dict[tuple[str, str], str] = {}
        if gids_in_q:
            ph = ", ".join(["?"] * len(gids_in_q))
            inj_df = con.execute(
                f"""
                WITH latest AS (
                    SELECT a.game_id, a.player_id, dp.full_name, LOWER(a.status) AS status,
                           ROW_NUMBER() OVER (PARTITION BY a.game_id, a.player_id ORDER BY a.known_at DESC, a.record_id) AS rn
                    FROM availability a
                    LEFT JOIN dim_players dp ON dp.player_id = a.player_id
                    WHERE a.game_id IN ({ph}) AND a.known_at IS NOT NULL
                )
                SELECT game_id, player_id, full_name, status FROM latest WHERE rn = 1
                """,
                gids_in_q,
            ).df()
            for r in inj_df.itertuples():
                injury_map[(str(r.game_id), str(r.player_id))] = str(r.status)
                raw_nm = str(r.player_id).split(":", 1)[1] if str(r.player_id).startswith("espn:") else (r.full_name or "")
                nrm = _norm_player_name(raw_nm)
                if nrm:
                    injury_name_map[(str(r.game_id), nrm)] = str(r.status)
    finally:
        con.close()

    if qdf.empty:
        return {"error": "no_shared_quotes", "rows": []}

    pin = _pair_devig_book(qdf, "pinnacle")
    xb = _pair_devig_book(qdf, "1xbet")
    if pin.empty or xb.empty:
        return {"error": "insufficient_paired_quotes"}

    meta_map = (
        qdf[["game_id", "game_date", "home_abbr", "away_abbr", "home_team_id", "away_team_id"]]
        .drop_duplicates()
        .set_index("game_id")
        .to_dict("index")
    )
    merged = pin.merge(
        xb,
        on=["game_id", "market", "period", "player_key", "line_key", "selection"],
        how="inner",
    )
    if merged.empty:
        return {"error": "zero_overlapping_market_keys"}

    slate_by_gid, m1, props_models = _load_bundle_and_slate()
    snap_cache = _build_prop_snap_cache(merged, roster_map, meta_map, slate_by_gid) if props_models else {}

    rows: list[dict[str, Any]] = []
    filter_counts = {"stale_ts": 0, "roster_mismatch": 0, "injury_flagged": 0}

    for rec in merged.to_dict("records"):
        gid = str(rec["game_id"])
        mkt = str(rec["market"])
        sel = str(rec["selection"])
        pkey = str(rec["player_key"])
        lkey = float(rec["line_key"])
        fam = _family(mkt, pkey or None)
        mm = meta_map.get(gid, {})
        matchup = f"{mm.get('away_abbr', '?')} @ {mm.get('home_abbr', '?')}"
        game_teams = {str(mm.get("home_team_id", "")), str(mm.get("away_team_id", ""))}

        pin_dec = float(rec["pinnacle_dec"])
        pin_fair = float(rec["pinnacle_fair"])
        xb_dec = float(rec["1xbet_dec"])
        xb_fair = float(rec["1xbet_fair"])
        soft_gap = xb_fair - pin_fair

        ts_pin = pd.to_datetime(rec["pinnacle_updated_at"], utc=True, errors="coerce")
        ts_xb = pd.to_datetime(rec["1xbet_updated_at"], utc=True, errors="coerce")
        if pd.notna(ts_pin) and pd.notna(ts_xb):
            ts_delta_min = abs((ts_pin - ts_xb).total_seconds()) / 60.0
            is_fresh = bool(ts_delta_min <= max_ts_delta_min)
        else:
            ts_delta_min = None
            is_fresh = False
        if not is_fresh:
            filter_counts["stale_ts"] += 1

        roster_ok = True
        injury_status: str | None = None
        injury_flagged = False
        pid: str | None = None
        if fam == "props":
            nkey = _norm_player_name(pkey)
            candidates = roster_all_by_name.get(nkey, [])
            match_p = next((c for c in candidates if c[1] in game_teams), roster_map.get(nkey))
            if match_p is None or match_p[1] not in game_teams:
                roster_ok = False
                filter_counts["roster_mismatch"] += 1
            else:
                pid = match_p[0]
                st = injury_map.get((gid, pid)) or injury_name_map.get((gid, nkey))
                injury_status = st
                if st and any(tok in st for tok in _INJURY_STATUSES):
                    injury_flagged = True
                    filter_counts["injury_flagged"] += 1

        # Model fair: h2h (M1), totals (OT mixture), props (XReg+Q9)
        model_fair: float | None = None
        sl = slate_by_gid.get(gid)
        if sl is not None and fam == "h2h":
            if sel == "1":
                model_fair = float(sl["meta_p_home"])
            elif sel == "2":
                model_fair = 1.0 - float(sl["meta_p_home"])
        elif sl is not None and fam == "totals" and m1 is not None and lkey > 150.0:
            p_over = float(
                m1.prob_over_mixture(
                    np.array([float(sl["m1_mu_total_reg"])]),
                    np.array([float(sl["m1_p_ot"])]),
                    np.array([lkey]),
                )[0]
            )
            model_fair = p_over if sel.lower() == "over" else (1.0 - p_over if sel.lower() == "under" else None)
        elif fam == "props" and pid is not None and mkt in _PROP_TARGET_MAP:
            tgt = _PROP_TARGET_MAP[mkt]
            snap_df = snap_cache.get((gid, pid))
            model_obj = props_models.get(tgt)
            if snap_df is not None and model_obj is not None and pd.notna(snap_df.get(f"{tgt}_ema").iloc[0]):
                try:
                    p_over = float(model_obj.predict_prob_over(snap_df, np.array([lkey]))[0])
                    model_fair = p_over if sel.lower() == "over" else (1.0 - p_over if sel.lower() == "under" else None)
                except Exception:
                    model_fair = None

        ev_raw = (model_fair * xb_dec - 1.0) if model_fair is not None else None
        ev_raw_pin = (model_fair * pin_dec - 1.0) if model_fair is not None else None
        model_gap = (model_fair - pin_fair) if model_fair is not None else None
        closer_to_pin = (
            bool(abs(model_fair - pin_fair) < abs(model_fair - xb_fair))
            if model_fair is not None
            else None
        )
        all_filters_ok = bool(is_fresh and roster_ok and not injury_flagged)
        candidate = bool(
            all_filters_ok
            and (closer_to_pin is True)
            and (ev_raw is not None and ev_raw >= min_ev_raw)
        )

        rows.append(
            {
                "game_id": gid,
                "matchup": matchup,
                "family": fam,
                "market": mkt,
                "player": pkey or None,
                "line": lkey,
                "selection": sel,
                "pinnacle_dec": round(pin_dec, 3),
                "pinnacle_fair": round(pin_fair, 4),
                "onebet_dec": round(xb_dec, 3),
                "onebet_fair": round(xb_fair, 4),
                "model_fair": round(model_fair, 4) if model_fair is not None else None,
                "ev_raw": round(ev_raw, 4) if ev_raw is not None else None,
                "ev_raw_pin": round(ev_raw_pin, 4) if ev_raw_pin is not None else None,
                "soft_gap": round(soft_gap, 4),
                "model_gap": round(model_gap, 4) if model_gap is not None else None,
                "ts_delta_min": round(ts_delta_min, 1) if ts_delta_min is not None else None,
                "is_fresh": is_fresh,
                "roster_ok": roster_ok,
                "injury_status": injury_status,
                "injury_flagged": injury_flagged,
                "closer_to_pinnacle": closer_to_pin,
                "candidate": candidate,
            }
        )

    clean_scored = [
        r for r in rows if r["is_fresh"] and r["roster_ok"] and not r["injury_flagged"] and r["ev_raw"] is not None
    ]
    clean_scored.sort(key=lambda x: x["ev_raw"], reverse=True)
    candidates = [r for r in clean_scored if r["candidate"]]

    summary = {
        "n_games": int(merged["game_id"].nunique()),
        "n_matched_outcomes": len(rows),
        "n_with_model_fair": sum(1 for r in rows if r["model_fair"] is not None),
        "n_clean_scored": len(clean_scored),
        "n_clean_positive_ev_raw": sum(1 for r in clean_scored if r["ev_raw"] > 0.0),
        "n_verified_candidates_ge_3pct": len(candidates),
        "filter_counts": filter_counts,
        "min_ev_raw_threshold": min_ev_raw,
        "verified_candidates": candidates[:20],
        "top_clean_by_ev_raw": clean_scored[:15],
        "bottom_clean_by_ev_raw": clean_scored[-5:],
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run_diagnostic(), indent=2))
