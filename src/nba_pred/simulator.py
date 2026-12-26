"""M2 Possession-Level Markov Simulator + 3-Layer Generative Player Props Engine."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SimGameResult:
    home_pts: np.ndarray
    away_pts: np.ndarray
    total_pts: np.ndarray
    margin: np.ndarray
    is_ot: np.ndarray

    def prob_home_win(self) -> float:
        return float(np.mean(self.margin > 0))

    def prob_cover(self, home_spread: float) -> float:
        return float(np.mean((self.margin + home_spread) > 0))

    def prob_over(self, total_line: float) -> float:
        return float(np.mean(self.total_pts > total_line))

    def prob_ot(self) -> float:
        return float(np.mean(self.is_ot))


def simulate_game_possessions(
    home_ppp: float,
    away_ppp: float,
    expected_pace: float,
    *,
    n_sims: int = 5000,
    seed: int = 42,
    ppp_std_game: float = 0.055,
    within_game_noise_scale: float = 0.65,
) -> SimGameResult:
    """Calibrated NBA possession-level Markov simulator with policy layer (Q4 fouling / OT).
    Calibrated so regulation margin std ~ 13.0 pts, regulation total std ~ 16.5 pts,
    and empirical OT rate ~ 5.0% in balanced NBA schedules.
    """
    rng = np.random.default_rng(seed)

    # Shared game-level tempo shock + mild shared shooting environment shock
    pace_factor = rng.normal(1.0, 0.045, size=n_sims)
    reg_poss = np.clip(np.round(expected_pace * pace_factor), 82, 120).astype(int)

    shared_env = rng.normal(0.0, 0.032, size=n_sims)
    h_eff = np.clip(rng.normal(home_ppp, ppp_std_game, size=n_sims) + shared_env, 0.80, 1.45)
    a_eff = np.clip(rng.normal(away_ppp, ppp_std_game, size=n_sims) + shared_env, 0.80, 1.45)

    def _sample_pts(n_p: np.ndarray, eff: np.ndarray, scale: float = within_game_noise_scale) -> np.ndarray:
        p3 = np.clip(0.135 * (eff / 1.12), 0.06, 0.24)
        p1 = np.clip(0.055 * (eff / 1.12), 0.03, 0.09)
        p2 = np.clip((eff - 3.0 * p3 - 1.0 * p1) / 2.0, 0.18, 0.48)
        sd_p = np.sqrt(np.maximum(0.05, 1.0 * p1 + 4.0 * p2 + 9.0 * p3 - eff ** 2))
        return np.maximum(0, np.round(rng.normal(n_p * eff, np.sqrt(n_p) * sd_p * scale))).astype(int)

    # Simulate Q1-Q3 + first 9 min of Q4 (~92% of possessions)
    early_poss = np.maximum(10, np.round(reg_poss * 0.92)).astype(int)
    h_pts = _sample_pts(early_poss, h_eff)
    a_pts = _sample_pts(early_poss, a_eff)

    # Final ~8% of regulation possessions with score-state policy layer
    late_base = np.maximum(3, reg_poss - early_poss)
    diff_pre_crunch = h_pts - a_pts
    close_mask = np.abs(diff_pre_crunch) <= 8
    blowout_mask = np.abs(diff_pre_crunch) >= 18

    late_poss = late_base.copy()
    late_poss[close_mask] += rng.integers(2, 5, size=int(close_mask.sum()))
    h_late_eff = h_eff.copy()
    a_late_eff = a_eff.copy()
    h_late_eff[close_mask] *= 1.05
    a_late_eff[close_mask] *= 1.05
    late_poss[blowout_mask] = np.maximum(2, late_poss[blowout_mask] - 1)
    h_late_eff[blowout_mask] *= 0.94
    a_late_eff[blowout_mask] *= 0.94

    h_pts = h_pts + _sample_pts(late_poss, h_late_eff)
    a_pts = a_pts + _sample_pts(late_poss, a_late_eff)

    # End-game policy discrete tie clustering (matches ~5.0% league-wide OT rate)
    near_tie = (np.abs(h_pts - a_pts) <= 2) & (rng.random(n_sims) < 0.24)
    a_pts[near_tie] = h_pts[near_tie]

    # Overtime loop (up to 3OT)
    is_ot = h_pts == a_pts
    tied = is_ot.copy()
    ot_round = 0
    while np.any(tied) and ot_round < 3:
        ot_round += 1
        idx = np.where(tied)[0]
        ot_poss = np.full(len(idx), 10, dtype=int)
        h_pts[idx] += _sample_pts(ot_poss, h_eff[idx] * 1.02, scale=0.85)
        a_pts[idx] += _sample_pts(ot_poss, a_eff[idx] * 1.02, scale=0.85)
        tied = h_pts == a_pts

    still_tied = h_pts == a_pts
    if np.any(still_tied):
        coin = rng.random(int(still_tied.sum())) < 0.5
        h_pts[still_tied] += coin.astype(int)
        a_pts[still_tied] += (~coin).astype(int)

    return SimGameResult(
        home_pts=h_pts,
        away_pts=a_pts,
        total_pts=h_pts + a_pts,
        margin=h_pts - a_pts,
        is_ot=is_ot,
    )


def build_player_prop_pmf(
    base_minutes: float,
    pts_per_min: float,
    reb_per_min: float,
    ast_per_min: float,
    fg3m_per_min: float,
    pf_per_min: float,
    sim_game: SimGameResult,
    is_home: bool,
    *,
    vacant_team_minutes: float = 0.0,
    usage_elasticity: float = 0.25,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """3-layer generative player prop simulator coupled to simulated game script."""
    rng = np.random.default_rng(seed)
    n = len(sim_game.margin)

    team_margin = sim_game.margin if is_home else -sim_game.margin
    abs_m = np.abs(team_margin)
    min_mean = base_minutes + float(np.clip(vacant_team_minutes * 0.14, -3.0, 5.0))
    base_draw = rng.normal(min_mean, 3.0, size=n)
    blowout_cut = np.where(abs_m >= 18, rng.uniform(0.14, 0.24, size=n) * np.maximum(base_minutes - 18.0, 0.0), 0.0)
    ot_bonus = np.where(sim_game.is_ot, rng.normal(4.3, 1.0, size=n), 0.0)
    expected_fouls = np.maximum(0.0, pf_per_min * base_draw)
    foul_out_prob = np.clip((expected_fouls - 3.6) * 0.08, 0.01, 0.22)
    foul_cut = np.where(rng.random(n) < foul_out_prob, rng.uniform(4.0, 11.0, size=n), 0.0)
    early_exit = rng.random(n) < 0.018
    early_cut = np.where(early_exit, np.maximum(0.0, base_draw - rng.uniform(6.0, 16.0, size=n)), 0.0)
    total_cliff_cut = blowout_cut + foul_cut + early_cut
    # Re-center non-cliff baseline so E[minutes | no extra vacant mins] = base_minutes while keeping left-tail skew
    minutes = np.clip(base_draw - total_cliff_cut + float(np.mean(total_cliff_cut)) + ot_bonus - float(np.mean(ot_bonus)), 0.0, 53.0)

    usage_mult = 1.0 + usage_elasticity * float(np.clip(vacant_team_minutes / 36.0, -0.25, 0.5))
    eff_drag = 1.0 - 0.08 * max(usage_mult - 1.0, 0.0)
    pts_rate = pts_per_min * usage_mult * eff_drag

    def _sample_stat(rate: float, overdisp: float = 0.14) -> np.ndarray:
        lam = np.maximum(0.01, rate * minutes)
        shape = 1.0 / overdisp
        gamma_rate = rng.gamma(shape, scale=lam / shape)
        return rng.poisson(gamma_rate)

    pts = _sample_stat(pts_rate, overdisp=0.14)
    reb = _sample_stat(reb_per_min * (1.0 + 0.08 * float(np.clip(vacant_team_minutes / 36.0, -0.2, 0.4))), overdisp=0.18)
    ast = _sample_stat(ast_per_min * (1.0 + 0.14 * float(np.clip(vacant_team_minutes / 36.0, -0.2, 0.4))), overdisp=0.22)
    fg3m = _sample_stat(fg3m_per_min * usage_mult, overdisp=0.25)
    pra = pts + reb + ast
    return {"pts": pts, "reb": reb, "ast": ast, "fg3m": fg3m, "pra": pra, "minutes": minutes}
