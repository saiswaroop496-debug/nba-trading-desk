"""Automated Leakage Scanner & Source-Drift Monitor (Section 4 PIT Governance)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from nba_lab.core import DATA, ROOT, db, now

_ECE_DRIFT_THRESHOLD = 0.03
_STALE_DATA_DAYS = 2


def _count_key_collisions(con: Any) -> dict[str, int]:
    """Check duplicate record_id and natural-key collisions across core warehouse tables."""
    queries = {
        "games_record_id_dups": "SELECT COUNT(*) - COUNT(DISTINCT record_id) FROM games",
        "games_natural_key_dups": "SELECT COUNT(*) FROM (SELECT game_id, COUNT(*) AS n FROM games GROUP BY 1 HAVING n > 1)",
        "team_game_logs_record_id_dups": "SELECT COUNT(*) - COUNT(DISTINCT record_id) FROM team_game_logs",
        "team_game_logs_natural_key_dups": "SELECT COUNT(*) FROM (SELECT game_id, team_id, COUNT(*) AS n FROM team_game_logs GROUP BY 1, 2 HAVING n > 1)",
        "player_game_logs_record_id_dups": "SELECT COUNT(*) - COUNT(DISTINCT record_id) FROM player_game_logs",
        "player_game_logs_natural_key_dups": "SELECT COUNT(*) FROM (SELECT game_id, player_id, COUNT(*) AS n FROM player_game_logs GROUP BY 1, 2 HAVING n > 1)",
        "availability_record_id_dups": "SELECT COUNT(*) - COUNT(DISTINCT record_id) FROM availability",
        "availability_natural_key_dups": "SELECT COUNT(*) FROM (SELECT game_id, player_id, report_time, source_kind, COUNT(*) AS n FROM availability GROUP BY 1, 2, 3, 4 HAVING n > 1)",
        "daily_odds_record_id_dups": "SELECT COUNT(*) - COUNT(DISTINCT record_id) FROM daily_odds",
        "daily_odds_natural_key_dups": "SELECT COUNT(*) FROM (SELECT game_key, game_date, provider, market, selection, price_role, COALESCE(line, -999999.0) AS line_key, COUNT(*) AS n FROM daily_odds GROUP BY 1, 2, 3, 4, 5, 6, 7 HAVING n > 1)",
    }
    return {k: int(con.execute(sql).fetchone()[0]) for k, sql in queries.items()}


def _parse_json_payload(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}


def _recompute_settlement(
    market: str,
    selection: str,
    line: float | None,
    stake: float,
    price: float,
    home_pts: float | None,
    away_pts: float | None,
) -> tuple[str, float | None]:
    if home_pts is None or away_pts is None or pd.isna(home_pts) or pd.isna(away_pts):
        return "OPEN", None
    won = False
    if market == "h2h":
        won = (home_pts > away_pts) if selection == "home" else (away_pts > home_pts)
    elif market == "totals" and line is not None and not pd.isna(line):
        tot = home_pts + away_pts
        won = (tot > line) if selection == "over" else (tot < line)
    pnl = round(float(stake * (price - 1.0) * 0.985 if won else -stake), 2)
    return ("WON" if won else "LOST"), pnl


def _check_settlement_revisions(con: Any, window_days: int = 30) -> dict[str, Any]:
    """Check recent 30d logs/orders for stat/score mismatches vs settled fills."""
    rows = con.execute(
        f"""
        SELECT o.client_order_id, o.game_id, o.market, o.selection, o.line,
               o.payload AS order_payload,
               f.filled_stake, f.fill_decimal_price, f.filled_at, f.payload AS fill_payload,
               g.game_date, g.scheduled_start,
               ht.pts AS home_pts, awt.pts AS away_pts,
               ht.ingested_at AS home_ingested_at, awt.ingested_at AS away_ingested_at
        FROM orders o
        JOIN fills f ON f.client_order_id = o.client_order_id
        LEFT JOIN games g ON g.game_id = o.game_id
        LEFT JOIN team_game_logs ht ON ht.game_id = o.game_id AND ht.team_id = g.home_team_id
        LEFT JOIN team_game_logs awt ON awt.game_id = o.game_id AND awt.team_id = g.away_team_id
        WHERE COALESCE(g.game_date, CAST(f.filled_at AS DATE)) >= CURRENT_DATE - INTERVAL '{int(window_days)} days'
        """
    ).fetchall()

    alerts: list[dict[str, Any]] = []
    for r in rows:
        (
            cid, game_id, market, selection, line, order_payload,
            stake, price, filled_at, fill_payload,
            game_date, scheduled_start, home_pts, away_pts,
            home_ingested_at, away_ingested_at,
        ) = r
        payload = {**_parse_json_payload(order_payload), **_parse_json_payload(fill_payload)}
        cur_status, cur_pnl = _recompute_settlement(
            str(market), str(selection),
            None if line is None else float(line),
            float(stake), float(price), home_pts, away_pts,
        )

        rec_home = payload.get("settled_home_pts", payload.get("home_pts"))
        rec_away = payload.get("settled_away_pts", payload.get("away_pts"))
        if (
            rec_home is not None and rec_away is not None
            and home_pts is not None and away_pts is not None
            and (int(rec_home) != int(home_pts) or int(rec_away) != int(away_pts))
        ):
            alerts.append({
                "client_order_id": str(cid),
                "game_id": str(game_id),
                "reason": "score_revision_mismatch",
                "recorded_score": [int(rec_home), int(rec_away)],
                "current_score": [int(home_pts), int(away_pts)],
            })
            continue

        rec_status = payload.get("settlement_status", payload.get("settled_status"))
        rec_pnl = payload.get("settlement_pnl", payload.get("settled_pnl"))
        cur_stats_hash = hashlib.sha256(
            f"{game_id}|{None if home_pts is None or pd.isna(home_pts) else int(home_pts)}|"
            f"{None if away_pts is None or pd.isna(away_pts) else int(away_pts)}|{cur_status}".encode("utf-8")
        ).hexdigest()[:16]
        rec_stats_hash = payload.get("stats_hash")
        if rec_stats_hash is not None and cur_status != "OPEN" and str(rec_stats_hash) != cur_stats_hash:
            alerts.append({
                "client_order_id": str(cid),
                "game_id": str(game_id),
                "reason": "stats_hash_changed",
                "recorded_hash": str(rec_stats_hash),
                "current_hash": cur_stats_hash,
            })
            continue

        if rec_status is not None and cur_status != "OPEN" and str(rec_status) != cur_status:
            alerts.append({
                "client_order_id": str(cid),
                "game_id": str(game_id),
                "reason": "settlement_outcome_mismatch",
                "recorded_status": str(rec_status),
                "current_status": cur_status,
            })
            continue
        if rec_pnl is not None and cur_pnl is not None and abs(float(rec_pnl) - float(cur_pnl)) > 0.01:
            alerts.append({
                "client_order_id": str(cid),
                "game_id": str(game_id),
                "reason": "settlement_pnl_mismatch",
                "recorded_pnl": float(rec_pnl),
                "current_pnl": float(cur_pnl),
            })
            continue

    return {
        "window_days": int(window_days),
        "checked_fills": int(len(rows)),
        "alert_count": int(len(alerts)),
        "alerts": alerts,
    }


def _check_ece_drift(eval_path: Path | None = None) -> dict[str, Any]:
    path = eval_path or (ROOT / "reports" / "model_evaluation.json")
    if not path.exists():
        return {"triggered": False, "meta_ece": None, "threshold": _ECE_DRIFT_THRESHOLD, "reason": "model_evaluation.json missing"}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        meta_ece = data.get("metrics", {}).get("meta_ece")
    except Exception as exc:
        return {"triggered": False, "meta_ece": None, "threshold": _ECE_DRIFT_THRESHOLD, "reason": f"eval_read_error: {exc}"}
    if meta_ece is None:
        return {"triggered": False, "meta_ece": None, "threshold": _ECE_DRIFT_THRESHOLD, "reason": "meta_ece missing"}
    val = float(meta_ece)
    triggered = val > _ECE_DRIFT_THRESHOLD
    return {
        "triggered": bool(triggered),
        "meta_ece": val,
        "threshold": _ECE_DRIFT_THRESHOLD,
        "reason": f"meta_ece {val:.4f} > {_ECE_DRIFT_THRESHOLD}" if triggered else None,
    }


def run_leakage_and_drift_monitors(db_path: Path | None = None, eval_path: Path | None = None) -> dict:
    con = db(db_path or (DATA / "nba.duckdb"), read_only=True)

    # 1. Automated Leakage Scanner
    future_avail = con.execute(
        """
        SELECT COUNT(*) FROM availability a
        JOIN games g ON g.game_id = a.game_id
        WHERE a.known_at IS NOT NULL
          AND g.scheduled_start IS NOT NULL
          AND a.known_at > g.scheduled_start + INTERVAL '3 hours'
        """
    ).fetchone()[0]

    retrospective_leaks = con.execute(
        """
        SELECT (SELECT COUNT(*) FROM daily_odds WHERE known_at IS NOT NULL)
             + (SELECT COUNT(*) FROM team_game_logs WHERE known_at IS NOT NULL)
             + (SELECT COUNT(*) FROM player_game_logs WHERE known_at IS NOT NULL)
             + (SELECT COUNT(*) FROM openrapm WHERE known_at IS NOT NULL)
             + (SELECT COUNT(*) FROM player_stints WHERE known_at IS NOT NULL)
             + (SELECT COUNT(*) FROM lineup_intervals WHERE known_at IS NOT NULL)
        """
    ).fetchone()[0]

    b2b_odds_collisions = con.execute(
        """
        SELECT COUNT(*) FROM (
            SELECT game_id, provider, market, selection, price_role, COUNT(*) AS n
            FROM daily_odds
            WHERE game_id IS NOT NULL
            GROUP BY ALL
            HAVING n > 1
        )
        """
    ).fetchone()[0]

    preseason_travel = con.execute(
        """
        SELECT COUNT(*) FROM travel_context tc
        JOIN games g ON g.game_id = tc.previous_game_id
        WHERE COALESCE(g.game_type, '') IN ('preseason', 'all_star', 'allstar')
        """
    ).fetchone()[0]

    key_collisions = _count_key_collisions(con)
    total_key_collisions = sum(key_collisions.values())

    # 2. Source-Drift / Freshness Scanner
    latest_dates = {
        "games_max_date": str(con.execute("SELECT MAX(game_date) FROM team_game_logs").fetchone()[0]),
        "availability_max_known_at": str(con.execute("SELECT MAX(known_at) FROM availability").fetchone()[0]),
        "live_state_max_known_at": str(con.execute("SELECT MAX(known_at) FROM live_game_state").fetchone()[0]),
        "official_refs_max_date": str(con.execute("SELECT MAX(assignment_date) FROM official_assignments").fetchone()[0]),
    }

    # Check injury report lag distribution (scheduled_start - known_at in hours)
    lag_stats = con.execute(
        """
        SELECT AVG(EPOCH(g.scheduled_start - a.known_at) / 3600.0) AS mean_lead_h,
               STDDEV(EPOCH(g.scheduled_start - a.known_at) / 3600.0) AS std_lead_h
        FROM availability a
        JOIN games g ON g.game_id = a.game_id
        WHERE a.known_at IS NOT NULL AND g.scheduled_start IS NOT NULL
          AND a.known_at <= g.scheduled_start
        """
    ).fetchone()

    lag_by_source_rows = con.execute(
        """
        SELECT CASE
                 WHEN LOWER(COALESCE(a.source_kind, '')) LIKE '%browser%'
                   OR LOWER(COALESCE(a.source_kind, '')) LIKE '%scrape%' THEN 'browser_scrape'
                 ELSE 'api'
               END AS source_channel,
               COUNT(*) AS n,
               AVG(EPOCH(g.scheduled_start - a.known_at) / 3600.0) AS mean_lead_h,
               STDDEV(EPOCH(g.scheduled_start - a.known_at) / 3600.0) AS std_lead_h
        FROM availability a
        JOIN games g ON g.game_id = a.game_id
        WHERE a.known_at IS NOT NULL AND g.scheduled_start IS NOT NULL
          AND a.known_at <= g.scheduled_start
        GROUP BY 1
        """
    ).fetchall()
    by_source: dict[str, dict[str, Any]] = {
        "browser_scrape": {"count": 0, "mean": None, "std": None},
        "api": {"count": 0, "mean": None, "std": None},
    }
    for channel, cnt, mean_h, std_h in lag_by_source_rows:
        by_source[str(channel)] = {
            "count": int(cnt),
            "mean": round(float(mean_h), 2) if mean_h is not None else None,
            "std": round(float(std_h), 2) if std_h is not None else None,
        }

    # 3. Settlement-Revision Watcher (recent 30d)
    settlement_revisions = _check_settlement_revisions(con, window_days=30)

    # 4. Exchange orderbook freshness / browser_scrape row count
    try:
        ob_stats = con.execute(
            """
            SELECT COUNT(*) AS n_total,
                   SUM(CASE WHEN LOWER(COALESCE(knowledge_basis, '')) LIKE '%browser%' THEN 1 ELSE 0 END) AS n_browser,
                   MAX(known_at) AS max_known_at
            FROM exchange_orderbook
            WHERE mid_prob IS NOT NULL
            """
        ).fetchone()
    except Exception:
        ob_stats = (0, 0, None)
    con.close()

    ece_alert = _check_ece_drift(eval_path)

    # Wall-clock data staleness check
    max_game_ts = pd.to_datetime(latest_dates.get("games_max_date"), errors="coerce")
    cur_utc = now()
    if pd.notna(max_game_ts):
        games_age_days = float((cur_utc.date() - max_game_ts.date()).days)
        data_stale = games_age_days > _STALE_DATA_DAYS
    else:
        games_age_days = None
        data_stale = True

    leakage_ok = (
        (retrospective_leaks == 0)
        and (future_avail == 0)
        and (b2b_odds_collisions == 0)
        and (preseason_travel == 0)
        and (total_key_collisions == 0)
    )
    out = {
        "checked_at": cur_utc.isoformat(),
        "leakage_scanner": {
            "passed": bool(leakage_ok),
            "retrospective_rows_with_known_at": int(retrospective_leaks),
            "availability_post_game_rows": int(future_avail),
            "daily_odds_b2b_collisions": int(b2b_odds_collisions),
            "preseason_allstar_travel_links": int(preseason_travel),
            "total_key_collisions": int(total_key_collisions),
            "duplicate_key_collisions": key_collisions,
        },
        "source_drift_scanner": {
            **latest_dates,
            "games_age_days": games_age_days,
            "data_stale_alert": bool(data_stale),
            "exchange_orderbook_rows": int(ob_stats[0] or 0),
            "exchange_browser_scrape_rows": int(ob_stats[1] or 0),
            "exchange_max_known_at": str(ob_stats[2]) if ob_stats[2] is not None else None,
            "availability_lead_hours_mean": round(float(lag_stats[0]), 2) if lag_stats[0] is not None else None,
            "availability_lead_hours_std": round(float(lag_stats[1]), 2) if lag_stats[1] is not None else None,
            "availability_lead_hours_by_source": by_source,
            "browser_scrape_lead_hours_mean": by_source["browser_scrape"]["mean"],
            "browser_scrape_lead_hours_std": by_source["browser_scrape"]["std"],
            "api_lead_hours_mean": by_source["api"]["mean"],
            "api_lead_hours_std": by_source["api"]["std"],
            "ece_drift_alert": ece_alert,
        },
        "ece_drift_alert": ece_alert,
        "settlement_revision_alerts": settlement_revisions,
    }
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "monitor_status.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out
