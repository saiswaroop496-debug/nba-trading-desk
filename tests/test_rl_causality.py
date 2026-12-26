"""Strict RL causality & anti-leakage tests (Gate 8).

Tests:
1. test_truncation_invariance: State at t from full history == state at t from history <= t.
2. test_future_corruption: Randomising every quote strictly after t leaves state at t unchanged.
3. test_close_is_reward_only: Perturbing close_p leaves states byte-identical and changes rewards.
4. test_no_game_leakage_across_split: Group-aware chronological split has disjoint game_ids and no time overlap.
5. test_scaler_train_only: ref_vol estimated on train fold differs from full-sample ref_vol.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nba_pred.self_improve import (
    STATE_COLS,
    build_causal_states,
    build_rewards,
    chronological_game_split,
)


def _make_synthetic_fixture(n_games: int = 20, quotes_per_game: int = 12):
    rng = np.random.default_rng(123)
    base_time = pd.Timestamp("2026-12-01 00:00:00", tz="UTC")
    games_rows = []
    quotes_rows = []
    oof_rows = []
    close_rows = []

    for g_idx in range(n_games):
        gid = f"G{g_idx:03d}"
        kickoff = base_time + pd.Timedelta(hours=2 * (g_idx + 1))
        games_rows.append({"game_id": gid, "kickoff_utc": kickoff})
        p0 = float(rng.uniform(0.30, 0.70))
        p_path = np.clip(p0 + np.cumsum(rng.normal(0.0, 0.012, size=quotes_per_game)), 0.05, 0.95)
        for q_idx in range(quotes_per_game):
            ts = kickoff - pd.Timedelta(minutes=15 * (quotes_per_game - q_idx))
            p_val = float(p_path[q_idx])
            quotes_rows.append(
                {
                    "game_id": gid,
                    "ts": ts,
                    "side": "home",
                    "p": p_val,
                    "devig_p": float(np.clip(p_val - 0.005, 0.01, 0.99)),
                    "book_dispersion": float(rng.uniform(0.002, 0.025)),
                }
            )
        oof_rows.append(
            {
                "game_id": gid,
                "side": "home",
                "model_p_oof": float(np.clip(p0 + rng.normal(0.0, 0.03), 0.05, 0.95)),
            }
        )
        close_rows.append({"game_id": gid, "side": "home", "close_p": float(p_path[-1])})

    games = pd.DataFrame(games_rows)
    quotes = pd.DataFrame(quotes_rows)
    oof = pd.DataFrame(oof_rows)
    closes = pd.DataFrame(close_rows)
    return games, quotes, oof, closes


def test_truncation_invariance() -> None:
    """State at t built from full history == state at t built from history <= t."""
    games, quotes, oof, _ = _make_synthetic_fixture()
    tr, _ = chronological_game_split(games, quotes, frac=0.80)
    ref_vol = float(tr.sort_values(["game_id", "ts"]).groupby("game_id")["p"].diff().std())
    full = build_causal_states(quotes, oof, games, ref_vol).set_index(["game_id", "ts", "side"])
    cutoffs = quotes["ts"].quantile([0.17, 0.37, 0.57, 0.77]).tolist()
    # Also cut strictly after the first quote of G000 to catch bfill() at row 0
    cutoffs.append(quotes.loc[quotes["game_id"] == "G000", "ts"].min())
    for t in cutoffs:
        trunc = build_causal_states(quotes[quotes["ts"] <= t], oof, games, ref_vol).set_index(
            ["game_id", "ts", "side"]
        )
        common = full.index.intersection(trunc.index)
        assert len(common) > 0, "vacuous intersection: no common rows"
        assert len(common) >= 0.5 * len(trunc), (
            f"vacuous intersection: {len(common)} < 0.5 * {len(trunc)}"
        )
        pd.testing.assert_frame_equal(
            full.loc[common, STATE_COLS],
            trunc.loc[common, STATE_COLS],
            check_exact=True,
        )


def test_future_corruption() -> None:
    """Randomise every quote strictly after t; state at t must not move."""
    games, quotes, oof, _ = _make_synthetic_fixture()
    tr, _ = chronological_game_split(games, quotes, frac=0.80)
    ref_vol = float(tr.sort_values(["game_id", "ts"]).groupby("game_id")["p"].diff().std())
    base = build_causal_states(quotes, oof, games, ref_vol)
    t = quotes["ts"].quantile(0.57)
    mut = quotes.copy()
    m = mut["ts"] > t
    mut.loc[m, "p"] = np.random.default_rng(0).uniform(0.05, 0.95, int(m.sum()))
    after = build_causal_states(mut, oof, games, ref_vol)
    keep = base["ts"] <= t
    pd.testing.assert_frame_equal(
        base.loc[keep].reset_index(drop=True),
        after.loc[keep].reset_index(drop=True),
        check_exact=True,
    )


def test_close_is_reward_only() -> None:
    """Perturb close_p: states byte-identical, rewards must change."""
    games, quotes, oof, closes = _make_synthetic_fixture()
    tr, _ = chronological_game_split(games, quotes, frac=0.80)
    ref_vol = float(tr.sort_values(["game_id", "ts"]).groupby("game_id")["p"].diff().std())
    assert not (set(STATE_COLS) & {"close_p", "dp_to_close", "abs_move_to_close"})
    s1 = build_causal_states(quotes, oof, games, ref_vol)
    r1 = build_rewards(quotes, closes)
    c2 = closes.copy()
    c2["close_p"] = (c2["close_p"] + 0.07).clip(0.01, 0.99)
    s2 = build_causal_states(quotes, oof, games, ref_vol)
    r2 = build_rewards(quotes, c2)
    pd.testing.assert_frame_equal(s1, s2, check_exact=True)
    assert not np.allclose(r1["clv"].to_numpy(), r2["clv"].to_numpy()), (
        "reward did not respond to close — wrong wiring"
    )


def test_no_game_leakage_across_split() -> None:
    """Group-aware chronological split keeps every game strictly in one fold."""
    games, quotes, _, _ = _make_synthetic_fixture()
    tr, te = chronological_game_split(games, quotes, frac=0.80)
    assert len(tr) > 0 and len(te) > 0
    assert set(tr["game_id"]).isdisjoint(set(te["game_id"]))
    tr_max = tr.merge(games, on="game_id")["kickoff_utc"].max()
    te_min = te.merge(games, on="game_id")["kickoff_utc"].min()
    assert tr_max < te_min


def test_scaler_train_only() -> None:
    """ref_vol estimated on train fold must differ from full-sample ref_vol."""
    games, quotes, _, _ = _make_synthetic_fixture()
    tr, _ = chronological_game_split(games, quotes, frac=0.80)
    ref_vol = float(tr.sort_values(["game_id", "ts"]).groupby("game_id")["p"].diff().std())
    full_vol = float(quotes.sort_values(["game_id", "ts"]).groupby("game_id")["p"].diff().std())
    assert ref_vol > 0.0
    assert abs(ref_vol - full_vol) > 1e-9
