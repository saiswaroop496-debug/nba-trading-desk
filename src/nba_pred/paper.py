"""Paper-trading execution ledger (orders + fills in DuckDB) and CLV/PnL settlement."""
from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from nba_lab.core import DATA, ROOT, db, insert, iso, now, record_id, sha256, temporal
from nba_lab.reference import normalize_player_name
from nba_pred import fees
from nba_pred.risk import fractional_kelly_exchange
from nba_pred.safety_guards import assert_bet_allowed

PAPER_ONLY = True
_MIN_SETTLED_BETS = 300
_MIN_POSITIVE_CLV_FAMILIES = 2
_PROVISIONAL_HOURS = 48.0


def _market_family(market: str) -> str:
    m = (market or "").strip().lower()
    if m.startswith("player_") or "prop" in m:
        return "props"
    return m or "unknown"


def _evaluate_gates_1_to_7(eval_path: Path | None = None) -> tuple[bool, dict[str, Any], list[str]]:
    """Fail-closed check that Gates 1-7 are all present and passing in model_evaluation.json."""
    path = eval_path or (ROOT / "reports" / "model_evaluation.json")
    if not path.exists():
        return False, {}, [f"evaluation_file_missing:{path}"]
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return False, {}, ["evaluation_file_invalid_json"]

    merged: dict[str, Any] = {}
    for container_key in ("six_gates", "seven_gates", "gates"):
        block = data.get(container_key)
        if isinstance(block, dict):
            merged.update(block)
    for k, v in data.items():
        if str(k).startswith("gate_") and isinstance(v, dict):
            merged[k] = v

    gate_status: dict[str, bool] = {}
    reasons: list[str] = []
    for idx in range(1, 8):
        prefix = f"gate_{idx}"
        matches = [k for k in merged if k == prefix or k.startswith(f"{prefix}_")]
        if not matches:
            gate_status[prefix] = False
            reasons.append(f"{prefix}_missing")
            continue
        passed = all(isinstance(merged[m], dict) and merged[m].get("passed") is True for m in matches)
        gate_status[prefix] = bool(passed)
        if not passed:
            reasons.append(f"{prefix}_failed")

    return (len(reasons) == 0), gate_status, reasons


def _current_bundle_and_gates(eval_path: Path | None = None) -> dict[str, Any]:
    bundle_path = ROOT / "models" / "nba_desk_bundle.joblib"
    bundle_hash = sha256(bundle_path) if bundle_path.exists() else None
    try:
        gates_ok, gate_details, _ = _evaluate_gates_1_to_7(eval_path=eval_path)
    except Exception:
        gates_ok, gate_details = False, {}
    return {
        "model_bundle_hash": bundle_hash,
        "gates_passed": bool(gates_ok),
        "gate_details": gate_details,
    }


def _clustered_bootstrap_clv_ci(
    game_ids: list[str],
    clvs: list[float],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Clustered-by-game bootstrap 95% CI for mean CLV."""
    clusters: dict[str, list[float]] = {}
    for gid, clv in zip(game_ids, clvs):
        clusters.setdefault(str(gid), []).append(float(clv))
    n_clusters = len(clusters)
    n_bets = len(clvs)
    mean_clv = float(np.mean(clvs)) if n_bets else 0.0
    if n_clusters < 2 or n_bets < 2:
        return {
            "n_bets": n_bets,
            "n_games": n_clusters,
            "mean_clv": round(mean_clv, 6),
            "ci_low": None,
            "ci_high": None,
            "positive_ci": False,
        }

    cluster_arrays = [np.asarray(v, dtype=float) for v in clusters.values()]
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n_clusters, size=n_clusters)
        sampled = np.concatenate([cluster_arrays[i] for i in idx])
        boot_means[b] = float(np.mean(sampled))

    ci_low = float(np.percentile(boot_means, 2.5))
    ci_high = float(np.percentile(boot_means, 97.5))
    return {
        "n_bets": n_bets,
        "n_games": n_clusters,
        "mean_clv": round(mean_clv, 6),
        "ci_low": round(ci_low, 6),
        "ci_high": round(ci_high, 6),
        "positive_ci": bool(ci_low > 0.0),
    }


def check_live_execution_allowed(
    db_path: Path | None = None,
    eval_path: Path | None = None,
    allow_live_override: bool = False,
) -> dict[str, Any]:
    """M2 Fail-Closed lock: never auto-unlock; requires >=300 settled bets, >=2 CLV families, Gates 1-7, and explicit override."""
    reasons: list[str] = []
    if not allow_live_override:
        reasons.append("allow_live_override_false")

    try:
        target_db = db_path or (DATA / "nba.duckdb")
        if not Path(target_db).exists():
            return {
                "allowed": False,
                "paper_only": bool(PAPER_ONLY),
                "allow_live_override": bool(allow_live_override),
                "settled_bets": 0,
                "min_settled_bets": _MIN_SETTLED_BETS,
                "positive_clv_families": 0,
                "family_clv_ci": {},
                "gates_passed": False,
                "gate_details": {},
                "reasons": reasons + [f"db_missing:{target_db}"],
            }

        con = db(target_db, read_only=True)
        try:
            rows = con.execute(
                """
                SELECT o.game_id, o.market, o.selection, o.line,
                       f.filled_stake, f.fill_decimal_price, f.closing_decimal_price,
                       ht.pts AS home_pts, awt.pts AS away_pts
                FROM orders o
                JOIN fills f ON f.client_order_id = o.client_order_id
                LEFT JOIN games g ON g.game_id = o.game_id
                LEFT JOIN team_game_logs ht ON ht.game_id = g.game_id AND ht.team_id = g.home_team_id
                LEFT JOIN team_game_logs awt ON awt.game_id = g.game_id AND awt.team_id = g.away_team_id
                WHERE o.is_paper = TRUE
                """
            ).fetchall()
        finally:
            con.close()

        settled_bets = 0
        fam_games: dict[str, list[str]] = {}
        fam_clvs: dict[str, list[float]] = {}
        for game_id, market, _sel, _line, _stake, fill_px, close_px, home_pts, away_pts in rows:
            if home_pts is not None and away_pts is not None:
                settled_bets += 1
            if (
                fill_px is not None
                and close_px is not None
                and float(fill_px) > 1.0
                and float(close_px) > 1.0
                and game_id is not None
            ):
                clv = (1.0 / float(close_px)) - (1.0 / float(fill_px))
                fam = _market_family(str(market))
                fam_games.setdefault(fam, []).append(str(game_id))
                fam_clvs.setdefault(fam, []).append(clv)

        if settled_bets < _MIN_SETTLED_BETS:
            reasons.append(f"settled_bets_below_min:{settled_bets}<{_MIN_SETTLED_BETS}")

        family_ci: dict[str, dict[str, Any]] = {}
        positive_families = 0
        for fam in sorted(fam_clvs):
            ci = _clustered_bootstrap_clv_ci(fam_games[fam], fam_clvs[fam])
            family_ci[fam] = ci
            if ci["positive_ci"]:
                positive_families += 1

        if positive_families < _MIN_POSITIVE_CLV_FAMILIES:
            reasons.append(f"positive_clv_families_below_min:{positive_families}<{_MIN_POSITIVE_CLV_FAMILIES}")

        gates_ok, gate_details, gate_reasons = _evaluate_gates_1_to_7(eval_path=eval_path)
        reasons.extend(gate_reasons)

        allowed = (
            bool(allow_live_override)
            and settled_bets >= _MIN_SETTLED_BETS
            and positive_families >= _MIN_POSITIVE_CLV_FAMILIES
            and gates_ok
            and len(reasons) == 0
        )
        return {
            "allowed": bool(allowed),
            "paper_only": bool(PAPER_ONLY),
            "allow_live_override": bool(allow_live_override),
            "settled_bets": int(settled_bets),
            "min_settled_bets": _MIN_SETTLED_BETS,
            "positive_clv_families": int(positive_families),
            "family_clv_ci": family_ci,
            "gates_passed": bool(gates_ok),
            "gate_details": gate_details,
            "reasons": reasons,
        }
    except Exception as exc:
        return {
            "allowed": False,
            "paper_only": bool(PAPER_ONLY),
            "allow_live_override": bool(allow_live_override),
            "settled_bets": 0,
            "min_settled_bets": _MIN_SETTLED_BETS,
            "positive_clv_families": 0,
            "family_clv_ci": {},
            "gates_passed": False,
            "gate_details": {},
            "reasons": reasons + [f"fail_closed_error:{exc}"],
        }


def place_paper_bet(
    *,
    game_id: str,
    exchange: str,
    market: str,
    selection: str,
    fair_prob: float,
    price_prob: float,
    bankroll: float = 10000.0,
    commission_rate: float | None = None,
    disagreement: float = 0.0,
    line: float | None = None,
    db_path: Path | None = None,
    eval_path: Path | None = None,
    anchor_status: str | None = None,
    sides_zero_weight: bool | None = None,
    order_side: str = "taker",
) -> dict:
    """Size via 0.25x exchange Kelly using nonlinear venue fees and log into orders + fills."""
    assert_bet_allowed(
        market,
        game_id,
        anchor_status=anchor_status,
        sides_zero_weight=sides_zero_weight,
    )
    ex_norm = (exchange or "kalshi").strip().lower()
    use_fee_pc = commission_rate is None
    fpc = fees.fee_per_contract(ex_norm, price_prob, side=order_side) if use_fee_pc else None
    eff_comm = (
        float(commission_rate)
        if commission_rate is not None
        else (fpc or 0.0) / max(float(price_prob), 1e-6)
    )
    fee_model = "polymarket_v3" if ex_norm in ("polymarket", "poly") else "kalshi_nonlinear_v1"
    con = db(db_path or (DATA / "nba.duckdb"))
    try:
        used = con.execute(
            "SELECT COALESCE(SUM(requested_stake), 0.0) FROM orders WHERE game_id = ? AND is_paper = TRUE",
            [game_id],
        ).fetchone()[0]
        same_game_used = float(used) / max(bankroll, 1.0)

        dec = fractional_kelly_exchange(
            fair_prob,
            price_prob,
            commission_rate=eff_comm,
            disagreement=disagreement,
            same_game_used=same_game_used,
            fee_per_contract=fpc,
        )
        stake = round(dec.stake_fraction * bankroll, 2)
        if not dec.approved or stake <= 0.0:
            return {"approved": False, "reason": dec.reason if not dec.approved else "STAKE_TOO_SMALL", "ev_effective": dec.ev_effective}

        t = now()
        cid = f"paper-{uuid.uuid4().hex[:12]}"
        dec_price = round(1.0 / max(float(price_prob), 1e-4), 4)
        pin_meta = _current_bundle_and_gates(eval_path=eval_path)
        payload_json = json.dumps(
            {
                "paper_only": bool(PAPER_ONLY),
                "fee_model": fee_model,
                "order_side": order_side,
                "effective_commission_rate": round(eff_comm, 6),
                "model_bundle_hash": pin_meta["model_bundle_hash"],
                "gates_passed": pin_meta["gates_passed"],
            }
        )

        insert(
            con,
            "orders",
            [
                dict(
                    record_id=record_id("paper_order", cid),
                    source_id="nba_pred_paper_desk",
                    client_order_id=cid,
                    game_id=game_id,
                    provider_event_id=game_id,
                    bookmaker=ex_norm,
                    market=market,
                    selection=selection,
                    line=line,
                    requested_decimal_price=dec_price,
                    quoted_decimal_price=dec_price,
                    quote_observed_at=iso(t),
                    requested_stake=stake,
                    currency="USD",
                    max_stake=None,
                    sent_at=iso(t),
                    acknowledged_at=iso(t),
                    status="filled",
                    rejection_code=None,
                    is_paper=True,
                    payload=payload_json,
                    **temporal(t, event_time=t, valid_from=t, known_at=t, basis="collector", precision="ms"),
                )
            ],
        )
        insert(
            con,
            "fills",
            [
                dict(
                    record_id=record_id("paper_fill", cid),
                    source_id="nba_pred_paper_desk",
                    client_order_id=cid,
                    provider_fill_id=f"fill-{cid}",
                    filled_stake=stake,
                    fill_decimal_price=dec_price,
                    closing_decimal_price=None,
                    closing_observed_at=None,
                    filled_at=iso(t),
                    is_paper=True,
                    payload=payload_json,
                    **temporal(t, event_time=t, valid_from=t, known_at=t, basis="collector", precision="ms"),
                )
            ],
        )
    finally:
        con.close()
    return {
        "approved": True,
        "client_order_id": cid,
        "stake": stake,
        "stake_fraction": dec.stake_fraction,
        "ev_effective": dec.ev_effective,
        "decimal_price": dec_price,
        "model_bundle_hash": pin_meta["model_bundle_hash"],
        "gates_passed": pin_meta["gates_passed"],
    }


def _compute_bet_settlement(
    market: str,
    selection: str,
    line: float | None,
    filled_stake: float,
    fill_decimal_price: float,
    home_pts: float | None,
    away_pts: float | None,
    *,
    exchange: str = "kalshi",
    order_side: str = "taker",
) -> tuple[str, float | None]:
    """Return (status, realized_pnl) for one paper fill using nonlinear venue settled_fee."""
    if pd.isna(home_pts) or pd.isna(away_pts):
        return "OPEN", None
    mkt = str(market or "").strip().lower()
    sel = str(selection or "").strip().lower()
    push = False
    won = False
    if mkt in ("h2h", "ml", "moneyline", "money_line"):
        if float(home_pts) == float(away_pts):
            push = True
        else:
            won = (home_pts > away_pts) if sel in ("home", "1") else (away_pts > home_pts)
    elif ("total" in mkt or mkt in ("ou", "over_under")) and pd.notna(line):
        tot = float(home_pts) + float(away_pts)
        ln = float(line)
        if tot == ln:
            push = True
        else:
            won = (tot > ln) if sel.startswith("over") or sel == "o" else (tot < ln)
    elif ("spread" in mkt or mkt in ("ats", "handicap")) and pd.notna(line):
        diff = float(home_pts) - float(away_pts)
        ln = float(line)
        adj = (diff + ln) if sel in ("home", "1") else (-diff + ln)
        if adj == 0.0:
            push = True
        else:
            won = adj > 0.0
    else:
        return "UNSUPPORTED_MARKET", None

    if push:
        return "PUSH", 0.0
    entry_prob = 1.0 / max(float(fill_decimal_price), 1.0001)
    contracts = float(filled_stake) / max(entry_prob, 1e-6)
    fee_usd = fees.settled_fee(exchange, contracts, entry_prob, side=order_side)
    gross_pnl = float(filled_stake) * (float(fill_decimal_price) - 1.0) if won else -float(filled_stake)
    pnl = round(gross_pnl - fee_usd, 2)
    return ("WON" if won else "LOST"), pnl


def _compute_settlement_state(
    status: str,
    game_date: Any,
    scheduled_start: Any = None,
    as_of: datetime | None = None,
) -> str:
    """Return OPEN, PROVISIONAL (<48h from game_date), or FINAL (>=48h from game_date)."""
    if status == "OPEN":
        return "OPEN"
    ref_raw = scheduled_start if (scheduled_start is not None and not pd.isna(scheduled_start)) else game_date
    if ref_raw is None or pd.isna(ref_raw):
        return "PROVISIONAL"
    ref_ts = pd.Timestamp(ref_raw)
    if ref_ts.tzinfo is None:
        ref_ts = ref_ts.tz_localize("UTC")
    cur_ts = pd.Timestamp(as_of or now())
    if cur_ts.tzinfo is None:
        cur_ts = cur_ts.tz_localize("UTC")
    hours_since = (cur_ts - ref_ts).total_seconds() / 3600.0
    return "PROVISIONAL" if hours_since < _PROVISIONAL_HOURS else "FINAL"


def _parse_payload(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str) and raw.strip():
        try:
            obj = json.loads(raw)
            return dict(obj) if isinstance(obj, dict) else {}
        except Exception:
            return {}
    return {}


def paper_ledger_entries(
    limit: int = 200,
    *,
    db_path: Path | None = None,
    as_of: datetime | None = None,
) -> list[dict]:
    """Return individual paper orders/fills with settlement status, T+24-48h state, and realized PnL."""
    con = db(db_path or (DATA / "nba.duckdb"), read_only=True)
    try:
        df = con.execute(
            """
            SELECT o.client_order_id, o.game_id, o.bookmaker AS exchange, o.market, o.selection, o.line,
                   o.quote_observed_at, f.filled_stake, f.fill_decimal_price, f.payload AS fill_payload,
                   ht_dim.abbreviation AS home_abbr, at_dim.abbreviation AS away_abbr,
                   CAST(g.game_date AS VARCHAR) AS game_date, g.scheduled_start,
                   ht.pts AS home_pts, awt.pts AS away_pts
            FROM orders o
            JOIN fills f ON f.client_order_id = o.client_order_id
            LEFT JOIN games g ON g.game_id = o.game_id
            LEFT JOIN dim_teams ht_dim ON ht_dim.team_id = g.home_team_id
            LEFT JOIN dim_teams at_dim ON at_dim.team_id = g.away_team_id
            LEFT JOIN team_game_logs ht ON ht.game_id = g.game_id AND ht.team_id = g.home_team_id
            LEFT JOIN team_game_logs awt ON awt.game_id = g.game_id AND awt.team_id = g.away_team_id
            WHERE o.is_paper = TRUE
            ORDER BY o.quote_observed_at DESC NULLS LAST, o.client_order_id DESC
            LIMIT ?
            """,
            [int(limit)],
        ).df()
    finally:
        con.close()

    rows = []
    for r in df.itertuples():
        payload = _parse_payload(r.fill_payload)
        status, pnl = _compute_bet_settlement(
            str(r.market),
            str(r.selection),
            None if pd.isna(r.line) else float(r.line),
            float(r.filled_stake),
            float(r.fill_decimal_price),
            r.home_pts,
            r.away_pts,
            exchange=str(r.exchange or "kalshi"),
            order_side=str(payload.get("order_side", "taker")),
        )
        settlement_state = _compute_settlement_state(status, r.game_date, r.scheduled_start, as_of=as_of)
        prior_home = payload.get("settled_home_pts")
        prior_away = payload.get("settled_away_pts")
        restated = bool(
            payload.get("restated", False)
            or (
                prior_home is not None
                and prior_away is not None
                and pd.notna(r.home_pts)
                and pd.notna(r.away_pts)
                and (int(prior_home) != int(r.home_pts) or int(prior_away) != int(r.away_pts))
            )
        )
        matchup = f"{r.away_abbr} @ {r.home_abbr}" if pd.notna(r.home_abbr) and pd.notna(r.away_abbr) else str(r.game_id)
        rows.append(
            {
                "client_order_id": str(r.client_order_id),
                "game_id": str(r.game_id),
                "game_date": str(r.game_date) if pd.notna(r.game_date) else None,
                "matchup": matchup,
                "exchange": str(r.exchange),
                "market": str(r.market),
                "selection": str(r.selection),
                "line": None if pd.isna(r.line) else float(r.line),
                "filled_stake": round(float(r.filled_stake), 2),
                "fill_decimal_price": round(float(r.fill_decimal_price), 4),
                "implied_prob": round(1.0 / max(float(r.fill_decimal_price), 1.0001), 4),
                "home_pts": None if pd.isna(r.home_pts) else int(r.home_pts),
                "away_pts": None if pd.isna(r.away_pts) else int(r.away_pts),
                "status": status,
                "settlement_state": settlement_state,
                "restated": restated,
                "pnl": pnl,
                "placed_at": str(r.quote_observed_at) if pd.notna(r.quote_observed_at) else None,
            }
        )
    return rows


def reconcile_paper_settlements(
    db_path: Path | None = None,
    as_of: datetime | None = None,
) -> dict[str, int]:
    """Persist PROVISIONAL/FINAL settlement snapshots into fills.payload and record restatements."""
    entries = paper_ledger_entries(limit=10000, db_path=db_path, as_of=as_of)
    con = db(db_path or (DATA / "nba.duckdb"))
    updated = 0
    restated_count = 0
    try:
        for e in entries:
            if e["status"] == "OPEN":
                continue
            row = con.execute(
                "SELECT record_id, payload FROM fills WHERE client_order_id = ?",
                [e["client_order_id"]],
            ).fetchone()
            if not row:
                continue
            rid, raw_payload = row
            payload = _parse_payload(raw_payload)
            prev_home = payload.get("settled_home_pts")
            prev_away = payload.get("settled_away_pts")
            prev_pnl = payload.get("settlement_pnl")
            changed = (
                prev_home is not None
                and prev_away is not None
                and (int(prev_home) != int(e["home_pts"]) or int(prev_away) != int(e["away_pts"]))
            ) or (prev_pnl is not None and abs(float(prev_pnl) - float(e["pnl"])) > 0.01)

            if changed:
                payload["prior_settlement"] = {
                    "settled_home_pts": prev_home,
                    "settled_away_pts": prev_away,
                    "settlement_pnl": prev_pnl,
                    "settlement_status": payload.get("settlement_status"),
                    "settlement_state": payload.get("settlement_state"),
                }
                payload["restated"] = True
                restated_count += 1

            stats_hash = hashlib.sha256(
                f"{e['game_id']}|{e['home_pts']}|{e['away_pts']}|{e['status']}".encode("utf-8")
            ).hexdigest()[:16]
            payload.update(
                {
                    "settled_home_pts": e["home_pts"],
                    "settled_away_pts": e["away_pts"],
                    "stats_hash": stats_hash,
                    "settlement_status": e["status"],
                    "settlement_pnl": e["pnl"],
                    "settlement_state": e["settlement_state"],
                    "settled_at": iso(as_of or now()),
                }
            )
            con.execute(
                "UPDATE fills SET payload = ? WHERE record_id = ?",
                [json.dumps(payload), rid],
            )
            updated += 1
    finally:
        con.close()
    return {"updated": updated, "restated": restated_count}


def _ensure_onebet_unresolved_table(con) -> None:
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS onebet_unresolved (
            record_id VARCHAR PRIMARY KEY,
            home_abbr VARCHAR,
            away_abbr VARCHAR,
            match_text VARCHAR,
            reason VARCHAR,
            quarantined_at TIMESTAMPTZ
        )
        """
    )


def _resolve_onebet_game_id(
    match_text: str,
    known_at: Any = None,
    db_path: Path | None = None,
) -> str | None:
    """Resolve 'PHI @ LAL' style match text strictly when EXACTLY 1 candidate matches within +/-6h.

    Zero candidates or multiple candidates both return None (never fuzzy-matched).
    """
    target = Path(db_path or (DATA / "nba.duckdb"))
    if not target.exists() or not match_text:
        return None
    parts = [p.strip().upper() for p in str(match_text).split("@")]
    if len(parts) != 2:
        return None
    away_abbr, home_abbr = parts
    ref_ts = pd.Timestamp(known_at) if known_at is not None else pd.Timestamp.now(tz="UTC")
    if ref_ts.tzinfo is None:
        ref_ts = ref_ts.tz_localize("UTC")
    start = (ref_ts - timedelta(hours=6)).to_pydatetime()
    end = (ref_ts + timedelta(hours=6)).to_pydatetime()
    con = db(target, read_only=True)
    try:
        rows = con.execute(
            """
            SELECT g.game_id
            FROM games g
            JOIN dim_teams ht ON ht.team_id = g.home_team_id
            JOIN dim_teams at_dim ON at_dim.team_id = g.away_team_id
            WHERE UPPER(ht.abbreviation) = ? AND UPPER(at_dim.abbreviation) = ?
              AND g.scheduled_start BETWEEN ? AND ?
            """,
            [home_abbr, away_abbr, start, end],
        ).fetchall()
        # Exact match ONLY: ambiguity (len > 1) or miss (len == 0) returns None -> quarantine
        return str(rows[0][0]) if len(rows) == 1 else None
    finally:
        con.close()


def backfill_onebet_game_ids(db_path: Path | None = None) -> dict[str, int]:
    """Backfill NULL game_ids in onebet_odds; quarantine ambiguous/unmatched rows into onebet_unresolved."""
    target = Path(db_path or (DATA / "nba.duckdb"))
    if not target.exists():
        return {"total_null": 0, "fixed": 0, "quarantined": 0}
    con = db(target)
    try:
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        if "onebet_odds" not in tables:
            return {"total_null": 0, "fixed": 0, "quarantined": 0}
        _ensure_onebet_unresolved_table(con)
        null_rows = con.execute(
            "SELECT record_id, match_text, known_at FROM onebet_odds WHERE game_id IS NULL"
        ).fetchall()
    finally:
        con.close()

    resolved_updates: list[tuple[str, str]] = []
    quarantined_rows: list[tuple[str, str, str, str, str]] = []
    for rid, mt, ka in null_rows:
        gid = _resolve_onebet_game_id(mt, ka, target)
        if gid:
            resolved_updates.append((gid, rid))
        else:
            parts = [p.strip().upper() for p in str(mt or "").split("@")]
            away_a, home_a = (parts[0], parts[1]) if len(parts) == 2 else ("", "")
            quarantined_rows.append((str(rid), home_a, away_a, str(mt or ""), "ambiguous_or_unmatched"))

    if resolved_updates or quarantined_rows:
        now_utc = datetime.now(timezone.utc)
        con = db(target)
        try:
            _ensure_onebet_unresolved_table(con)
            for gid, rid in resolved_updates:
                con.execute("UPDATE onebet_odds SET game_id = ? WHERE record_id = ?", [gid, rid])
            for rid, ha, aa, mt, rsn in quarantined_rows:
                con.execute(
                    """
                    INSERT OR REPLACE INTO onebet_unresolved
                    (record_id, home_abbr, away_abbr, match_text, reason, quarantined_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    [rid, ha, aa, mt, rsn, now_utc],
                )
        finally:
            con.close()
    return {
        "total_null": len(null_rows),
        "fixed": len(resolved_updates),
        "quarantined": len(quarantined_rows),
    }


def reconcile_onebet_settlements(db_path: Path | None = None) -> dict[str, int]:
    """Settle open ``onebet_odds`` rows against final ``team_game_logs`` / ``player_game_logs``."""
    backfill_onebet_game_ids(db_path=db_path)
    con = db(db_path or (DATA / "nba.duckdb"))
    updated = 0
    try:
        tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        if "onebet_odds" not in tables:
            return {"updated": 0}
        rows = con.execute(
            """
            SELECT record_id, game_id, match_text, market, selection, line
            FROM onebet_odds
            WHERE COALESCE(settled, FALSE) = FALSE
            """
        ).fetchall()
        for rid, gid, _match_text, market, selection, line in rows:
            if not gid or line is None:
                continue
            m = str(market or "").lower()
            sel = str(selection or "").lower()
            is_over = "over" in sel
            is_under = "under" in sel
            if not (is_over or is_under):
                continue

            if m in ("totals", "total", "game_total"):
                tot_row = con.execute(
                    """
                    SELECT ht.pts + awt.pts
                    FROM games g
                    JOIN team_game_logs ht ON ht.game_id = g.game_id AND ht.team_id = g.home_team_id
                    JOIN team_game_logs awt ON awt.game_id = g.game_id AND awt.team_id = g.away_team_id
                    WHERE g.game_id = ?
                    """,
                    [gid],
                ).fetchone()
                if not tot_row or tot_row[0] is None:
                    continue
                actual = float(tot_row[0])
            elif "player" in m and any(k in m for k in ("points", "pts", "rebounds", "assists", "pra")):
                p_token = normalize_player_name(sel.split(" under")[0].split(" over")[0].strip())
                if not p_token:
                    continue
                logs = con.execute(
                    """
                    SELECT dp.full_name, p.pts, p.reb, p.ast
                    FROM player_game_logs p
                    JOIN dim_players dp ON dp.player_id = p.player_id
                    WHERE p.game_id = ? AND p.min > 0 AND p.pts IS NOT NULL
                    """,
                    [gid],
                ).fetchall()
                matches = []
                for fn, p_pts, p_reb, p_ast in logs:
                    nf = normalize_player_name(fn)
                    if nf == p_token or p_token in nf.split():
                        if "points_assists_rebounds" in m or "pra" in m:
                            matches.append(float(p_pts or 0) + float(p_reb or 0) + float(p_ast or 0))
                        elif "rebounds" in m:
                            matches.append(float(p_reb or 0))
                        elif "assists" in m:
                            matches.append(float(p_ast or 0))
                        else:
                            matches.append(float(p_pts))
                if len(matches) != 1:
                    continue
                actual = float(matches[0])
            else:
                continue

            won = (actual > float(line)) if is_over else (actual < float(line))
            result = "push" if actual == float(line) else ("won" if won else "lost")
            con.execute(
                "UPDATE onebet_odds SET settled = TRUE, result = ? WHERE record_id = ?",
                [result, rid],
            )
            updated += 1
    finally:
        con.close()
    return {"updated": updated}


def paper_ledger_summary(
    *,
    db_path: Path | None = None,
    as_of: datetime | None = None,
) -> dict:
    """Summarize all paper orders/fills and settle completed games against team_game_logs."""
    entries = paper_ledger_entries(limit=10000, db_path=db_path, as_of=as_of)
    if not entries:
        return {
            "total_bets": 0,
            "settled_bets": 0,
            "provisional_bets": 0,
            "final_bets": 0,
            "total_staked": 0.0,
            "realized_pnl": 0.0,
            "roi": 0.0,
        }

    settled_entries = [e for e in entries if e["pnl"] is not None]
    settled_pnls = [e["pnl"] for e in settled_entries]
    provisional_bets = sum(1 for e in entries if e["settlement_state"] == "PROVISIONAL")
    final_bets = sum(1 for e in entries if e["settlement_state"] == "FINAL")
    staked = float(sum(e["filled_stake"] for e in entries))
    settled_staked = float(sum(e["filled_stake"] for e in settled_entries))
    realized = float(sum(settled_pnls))
    roi_denom = settled_staked if settled_staked > 0 else staked
    return {
        "total_bets": int(len(entries)),
        "settled_bets": int(len(settled_pnls)),
        "provisional_bets": int(provisional_bets),
        "final_bets": int(final_bets),
        "total_staked": round(staked, 2),
        "settled_staked": round(settled_staked, 2),
        "realized_pnl": round(realized, 2),
        "roi": round(realized / max(roi_denom, 1.0), 4) if settled_pnls else 0.0,
    }
