"""M4 Live In-Play Drift-Diffusion State-Space Engine & Passive Exchange Quoting."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

from nba_pred.clutch_policy import lookup_clutch_state
from nba_pred.market import clip_prob, maker_quote_prices
from nba_pred.microstructure import dynamic_quote_adjustment
from nba_pred.overtime import ot_adjusted_win_prob


@dataclass
class LiveStatePrice:
    fair_home_win_prob: float
    fair_over_prob: float
    fair_ot_prob: float
    expected_final_margin: float
    expected_final_total: float
    home_bid_prob: float
    home_ask_prob: float
    over_bid_prob: float
    over_ask_prob: float
    quote_safe: bool
    adverse_selection_note: str


def remaining_game_minutes(period: int, clock_seconds: float) -> float:
    if period <= 0:
        return 48.0
    if period > 4:
        return 0.0
    clk = float(np.clip(clock_seconds, 0.0, 720.0))
    return max(0.0, (4 - period) * 12.0 + clk / 60.0)


def _cond_home_win_non_tie(exp_margin: float, sd_rem_m: float) -> float:
    """Conditional P(Home wins in regulation | final reg margin != 0) without tie-zone anti-home bias."""
    p_home_pos = float(norm.cdf((exp_margin - 0.5) / sd_rem_m))
    p_away_pos = float(norm.cdf((-0.5 - exp_margin) / sd_rem_m))
    denom = p_home_pos + p_away_pos
    if denom <= 1e-12:
        return 0.5 if abs(exp_margin) < 1e-9 else (1.0 if exp_margin > 0 else 0.0)
    return float(p_home_pos / denom)


def price_live_state(
    *,
    period: int,
    clock_seconds: float,
    home_score: int,
    away_score: int,
    pregame_mu_margin: float,
    pregame_mu_total: float,
    pregame_sigma_margin: float = 13.8,
    pregame_sigma_total: float = 17.5,
    target_total_line: float | None = None,
    is_dead_ball_or_break: bool = False,
    commission_rate: float = 0.015,
    possession: str | None = None,
    fouls_to_give: int | None = None,
    ft_bucket: int = 1,
    home_fouled_out_rapm: float = 0.0,
    away_fouled_out_rapm: float = 0.0,
    home_five_foul_starters: int = 0,
    away_five_foul_starters: int = 0,
    quote_toxicity: float | None = None,
    steam_score: float = 0.0,
    ot_params: dict | None = None,
) -> LiveStatePrice:
    """Smooth Brownian-bridge state-space pricer with clutch lookup, 2OT mixture, and OT foul-state win edge."""
    cur_margin = float(home_score - away_score)
    cur_total = float(home_score + away_score)
    clk_clean = float(np.clip(clock_seconds, 0.0, 300.0 if period > 4 else 720.0))
    rem_min = remaining_game_minutes(period, clk_clean)
    frac_rem = float(np.clip(rem_min / 48.0, 0.0, 1.0))

    in_clutch_3m = period == 4 and 0.0 < clk_clean <= 180.0
    in_clutch_2m = period == 4 and 0.0 < clk_clean <= 120.0
    in_ot_active = period > 4 and clk_clean > 0.0
    poss_norm = possession.strip().lower() if isinstance(possession, str) else None
    poss_known = poss_norm in ("home", "away", "dead")
    clutch_state_unknown = (in_clutch_3m and (not poss_known or fouls_to_give is None)) or (
        in_ot_active and clk_clean <= 180.0 and not poss_known
    )

    ot_cfg = ot_params or {}
    ot1_mean = float(ot_cfg.get("ot1_added_points_mean", 20.4))
    ot1_std = float(ot_cfg.get("ot1_std_total", 6.2))
    ot2_share = float(ot_cfg.get("ot2_share", 0.114))
    ot2_mean = float(ot_cfg.get("ot2_added_points_mean", 38.0))
    ot2_std = float(ot_cfg.get("ot2_std_total", 9.0))
    exp_ot_pts = (1.0 - ot2_share) * ot1_mean + ot2_share * ot2_mean
    p_home_given_ot = float(
        clip_prob(
            ot_adjusted_win_prob(
                pregame_mu_margin=pregame_mu_margin,
                home_fouled_out_rapm=home_fouled_out_rapm,
                away_fouled_out_rapm=away_fouled_out_rapm,
                home_five_foul_starters=home_five_foul_starters,
                away_five_foul_starters=away_five_foul_starters,
                pregame_sigma_margin=pregame_sigma_margin,
            )
        )
    )

    if period > 4:
        ot_rem_frac = float(np.clip((clk_clean / 60.0) / 5.0, 0.0, 1.0))
        if ot_rem_frac == 0.0:
            p_home = 1.0 if cur_margin > 0 else (0.0 if cur_margin < 0 else p_home_given_ot)
            exp_margin = cur_margin
            exp_total = cur_total + (0.0 if cur_margin != 0 else exp_ot_pts)
            line = target_total_line if target_total_line is not None else round(exp_total * 2.0) / 2.0
            if cur_margin != 0:
                p_over = 1.0 if cur_total > line else (0.5 if cur_total == line else 0.0)
            else:
                p_over = float(clip_prob((1.0 - ot2_share) * (1.0 - norm.cdf((line - (cur_total + ot1_mean)) / ot1_std)) + ot2_share * (1.0 - norm.cdf((line - (cur_total + ot2_mean)) / ot2_std))))
            p_ot = 1.0
        else:
            mu_rem_m = (pregame_mu_margin / 48.0) * 5.0 * ot_rem_frac
            sd_rem_m = max(0.35, (pregame_sigma_margin / np.sqrt(48.0 / 5.0)) * np.sqrt(ot_rem_frac))
            exp_margin = cur_margin + mu_rem_m
            p_2ot = float(np.clip(1.6 * norm.pdf(exp_margin / sd_rem_m) / max(sd_rem_m, 0.6), 0.0, 0.30))
            p_reg_ot = _cond_home_win_non_tie(exp_margin, sd_rem_m)
            p_home = float(clip_prob((1.0 - p_2ot) * p_reg_ot + p_2ot * p_home_given_ot))
            mu_rem_t = ot1_mean * ot_rem_frac
            sd_rem_t = max(0.4, ot1_std * np.sqrt(ot_rem_frac))
            exp_total = cur_total + mu_rem_t + p_2ot * ot1_mean
            line = target_total_line if target_total_line is not None else round(exp_total * 2.0) / 2.0
            p_over = float(clip_prob((1.0 - p_2ot) * (1.0 - norm.cdf((line - (cur_total + mu_rem_t)) / sd_rem_t)) + p_2ot * (1.0 - norm.cdf((line - (cur_total + mu_rem_t + ot1_mean)) / np.sqrt(sd_rem_t ** 2 + ot1_std ** 2)))))
            p_ot = 1.0
    elif rem_min == 0.0:
        # Exact end of Q4 regulation
        p_ot = 1.0 if cur_margin == 0 else 0.0
        p_home = p_home_given_ot if cur_margin == 0 else (1.0 if cur_margin > 0 else 0.0)
        exp_margin = cur_margin
        exp_total = cur_total + p_ot * exp_ot_pts
        line = target_total_line if target_total_line is not None else round(exp_total * 2.0) / 2.0
        if p_ot == 0.0:
            p_over = 1.0 if cur_total > line else (0.5 if cur_total == line else 0.0)
        else:
            p_over = float(clip_prob((1.0 - ot2_share) * (1.0 - norm.cdf((line - (cur_total + ot1_mean)) / ot1_std)) + ot2_share * (1.0 - norm.cdf((line - (cur_total + ot2_mean)) / ot2_std))))
    else:
        # Smooth Brownian-bridge regulation state (replaced by clutch policy lookup inside last 3:00 Q4 when possession known)
        mu_rem_m = pregame_mu_margin * frac_rem
        sd_rem_m = max(0.35, pregame_sigma_margin * np.sqrt(frac_rem))
        exp_margin = cur_margin + mu_rem_m

        # Tie probability density scales smoothly ~ 1 / sd_rem_m with NBA empirical tie-mass multiplier (~1.85)
        raw_tie_prob = 1.85 * float(norm.pdf(exp_margin / sd_rem_m)) / max(sd_rem_m, 0.8)
        p_ot = float(np.clip(raw_tie_prob, 0.0, 0.48))

        p_reg_win = _cond_home_win_non_tie(exp_margin, sd_rem_m)
        p_home = float(clip_prob((1.0 - p_ot) * p_reg_win + p_ot * p_home_given_ot))

        mu_rem_t = pregame_mu_total * frac_rem
        sd_rem_t = max(0.5, pregame_sigma_total * np.sqrt(frac_rem))
        exp_total_reg = cur_total + mu_rem_t
        exp_total = exp_total_reg + p_ot * exp_ot_pts

        if in_clutch_3m and poss_known:
            clutch = lookup_clutch_state(
                margin=int(round(cur_margin)),
                clock_sec=clk_clean,
                possession=poss_norm,
                fouls_to_give=int(fouls_to_give) if fouls_to_give is not None else 0,
                ft_bucket=int(ft_bucket),
                pregame_mu_margin=float(pregame_mu_margin),
            )
            if clutch is not None:
                p_home = float(clip_prob(clutch["p_home_win"]))
                p_ot = float(np.clip(clutch["p_ot"], 0.0, 1.0))
                exp_total = cur_total + float(clutch["e_rem_total"])
                exp_total_reg = max(cur_total, exp_total - p_ot * exp_ot_pts)

        line = target_total_line if target_total_line is not None else round(exp_total * 2.0) / 2.0

        p_reg_over = 1.0 - norm.cdf((line - exp_total_reg) / sd_rem_t)
        p_ot1_over = 1.0 - norm.cdf((line - (exp_total_reg + ot1_mean)) / np.sqrt(sd_rem_t ** 2 + ot1_std ** 2))
        p_ot2_over = 1.0 - norm.cdf((line - (exp_total_reg + ot2_mean)) / np.sqrt(sd_rem_t ** 2 + ot2_std ** 2))
        p_over = float(clip_prob((1.0 - p_ot) * p_reg_over + p_ot * ((1.0 - ot2_share) * p_ot1_over + ot2_share * p_ot2_over)))

    if clutch_state_unknown:
        adv_buf = 0.06
        quote_safe = False
        adverse_selection_note = "ABSTAIN/WIDE (unknown possession/fouls in clutch)"
    elif in_clutch_2m:
        quote_safe = bool(is_dead_ball_or_break and poss_known and fouls_to_give is not None)
        adv_buf = 0.005 if quote_safe else 0.035
        adverse_selection_note = (
            "SAFE (dead-ball clutch passive)"
            if quote_safe
            else "WIDENED (active clock in last 2:00 Q4 - dead-ball only)"
        )
    else:
        quote_safe = bool(is_dead_ball_or_break or rem_min == 48.0)
        adv_buf = 0.005 if is_dead_ball_or_break else 0.035
        adverse_selection_note = (
            "SAFE (break/pregame passive)"
            if quote_safe
            else "WIDENED (active clock free-feed latency risk)"
        )

    half_spread = 0.012
    if quote_toxicity is not None or float(steam_score) > 0.0:
        adj = dynamic_quote_adjustment(
            base_half_spread=half_spread,
            toxicity_score=float(quote_toxicity if quote_toxicity is not None else 0.0),
            steam_score=float(steam_score),
        )
        half_spread = adj["adjusted_half_spread"]
        adv_buf = max(adv_buf, adj["adverse_buffer"])
        if not adj["quote_safe"]:
            quote_safe = False
            adverse_selection_note = f"{adverse_selection_note} | TOXICITY_WIDENED (tox={adj['toxicity_score']:.2f}, steam={adj['steam_score']:.2f})"
        else:
            adverse_selection_note = f"{adverse_selection_note} | quote_adj(tox={adj['toxicity_score']:.2f}, steam={adj['steam_score']:.2f})"

    h_bid, h_ask = maker_quote_prices(p_home, half_spread=half_spread, commission_rate=commission_rate, adverse_buffer=adv_buf)
    o_bid, o_ask = maker_quote_prices(p_over, half_spread=half_spread, commission_rate=commission_rate, adverse_buffer=adv_buf)

    return LiveStatePrice(
        fair_home_win_prob=p_home,
        fair_over_prob=p_over,
        fair_ot_prob=p_ot,
        expected_final_margin=float(exp_margin),
        expected_final_total=float(exp_total),
        home_bid_prob=h_bid,
        home_ask_prob=h_ask,
        over_bid_prob=o_bid,
        over_ask_prob=o_ask,
        quote_safe=quote_safe,
        adverse_selection_note=adverse_selection_note,
    )
