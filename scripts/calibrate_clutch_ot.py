"""Game-split pooled logistic recalibration for clutch P(OT) (preserves P(home_win)).

Fits ``p_ot_cal = sigmoid(a[bucket] + b * logit(p_ot_raw))`` on a 70% game-level train split
with L2 shrinkage of bucket intercepts toward the pooled intercept, and evaluates strictly
out-of-sample on the held-out 30% games using clustered-by-game bootstrap CIs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from nba_pred.clutch_policy import _brownian_bridge_clutch, lookup_clutch_state
from scripts.gate7b_real_replay import _clustered_bootstrap, _ll, load_real_clutch_states

OUT_MODEL = ROOT / "models" / "clutch_ot_calibrator.json"
OUT_REPORT = ROOT / "reports" / "clutch_ot_calibration_oos.json"

BUCKET_NAMES = ("tie", "1-3", "4-6", "7-12")


def margin_bucket_id(abs_margin: np.ndarray) -> np.ndarray:
    m = np.abs(abs_margin)
    out = np.full(len(m), 3, dtype=int)
    out[m == 0] = 0
    out[(m >= 1) & (m <= 3)] = 1
    out[(m >= 4) & (m <= 6)] = 2
    return out


def _logit_clip(p: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    pc = np.clip(p, eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def apply_ot_calibrator(p_ot_raw: np.ndarray, abs_margin: np.ndarray, params: dict) -> np.ndarray:
    x = _logit_clip(np.asarray(p_ot_raw, dtype=float))
    b_ids = margin_bucket_id(np.asarray(abs_margin, dtype=float))
    b_slope = float(params["slope"])
    a0 = float(params["pooled_intercept"])
    offsets = params["bucket_offsets"]
    a = np.array([a0 + float(offsets[BUCKET_NAMES[i]]) for i in b_ids], dtype=float)
    return np.clip(expit(a + b_slope * x), 1e-5, 1.0 - 1e-5)


def fit_pooled_recalibrator(
    p_raw: np.ndarray,
    abs_margin: np.ndarray,
    y_ot: np.ndarray,
    *,
    game_ids: np.ndarray | None = None,
    l2_offset: float = 10.0,
    l2_slope: float = 100.0,
) -> dict:
    """Fit pooled intercept a0, pooled slope b (bounded & shrunk to 1.0), and shrunk bucket offsets d[k]."""
    x = _logit_clip(p_raw)
    b_ids = margin_bucket_id(abs_margin)
    y = np.asarray(y_ot, dtype=float)
    if game_ids is not None and len(game_ids) == len(y):
        _, inv, counts = np.unique(game_ids, return_inverse=True, return_counts=True)
        w = 1.0 / np.maximum(counts[inv], 1).astype(float)
        w = w / float(np.sum(w))
    else:
        w = np.full(len(y), 1.0 / max(len(y), 1), dtype=float)

    # theta = [a0, b, d_tie, d_1_3, d_4_6, d_7_12]
    def loss(theta: np.ndarray) -> float:
        a0, b = theta[0], theta[1]
        d = theta[2:]
        z = a0 + d[b_ids] + b * x
        ll = float(np.sum(w * (np.logaddexp(0.0, z) - y * z)))
        n_eff = float(len(np.unique(game_ids))) if game_ids is not None else float(max(len(y), 1))
        reg = (l2_offset * np.sum(d ** 2) + l2_slope * (b - 1.0) ** 2) / max(n_eff, 1.0)
        return float(ll + reg)

    theta0 = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    bounds = [(-3.0, 3.0), (0.85, 1.15), (-1.5, 1.5), (-1.5, 1.5), (-1.5, 1.5), (-1.5, 1.5)]
    res = minimize(loss, theta0, method="L-BFGS-B", bounds=bounds)
    a0, b = float(res.x[0]), float(res.x[1])
    d = res.x[2:]
    return {
        "model": "pooled_logistic_bucket_intercepts",
        "pooled_intercept": round(a0, 6),
        "slope": round(b, 6),
        "bucket_offsets": {BUCKET_NAMES[i]: round(float(d[i]), 6) for i in range(4)},
        "l2_offset": l2_offset,
        "l2_slope": l2_slope,
    }


def main(seed: int = 42, save: bool = True) -> dict:
    df = load_real_clutch_states()
    n = len(df)
    lk_ot_raw = np.empty(n, dtype=float)
    lk_win = np.empty(n, dtype=float)
    br_ot = np.empty(n, dtype=float)
    br_win = np.empty(n, dtype=float)

    for i, r in enumerate(df.itertuples()):
        lk = lookup_clutch_state(
            margin=int(r.margin),
            clock_sec=float(r.clock_start),
            possession=str(r.possession),
            fouls_to_give=int(r.fouls_to_give),
            ft_bucket=int(r.ft_bucket),
            apply_calibrator=False,
        )
        lk_ot_raw[i] = lk["p_ot"]
        lk_win[i] = lk["p_home_win"]
        bw, bot = _brownian_bridge_clutch(float(r.margin), float(r.clock_start))
        br_win[i] = bw
        br_ot[i] = bot

    gids = df["game_id"].to_numpy(dtype=str)
    y_ot = df["is_ot"].to_numpy(dtype=float)
    y_win = df["home_win"].to_numpy(dtype=float)
    abs_m = np.abs(df["margin"].to_numpy(dtype=float))

    # 70 / 30 split strictly clustered by game_id
    uniq_games = np.sort(np.unique(gids))
    rng = np.random.default_rng(seed)
    perm = rng.permutation(uniq_games)
    n_fit = int(round(0.70 * len(uniq_games)))
    fit_games = set(perm[:n_fit])
    fit_mask = np.array([g in fit_games for g in gids], dtype=bool)
    val_mask = ~fit_mask

    params = fit_pooled_recalibrator(lk_ot_raw[fit_mask], abs_m[fit_mask], y_ot[fit_mask], game_ids=gids[fit_mask])
    p_ot_val_cal = apply_ot_calibrator(lk_ot_raw[val_mask], abs_m[val_mask], params)

    # Evaluate strictly OOS on held-out 30% games
    val_g = gids[val_mask]
    val_y_ot = y_ot[val_mask]
    val_y_win = y_win[val_mask]
    val_raw_ot = lk_ot_raw[val_mask]
    val_br_ot = br_ot[val_mask]
    val_lk_win = lk_win[val_mask]
    val_br_win = br_win[val_mask]

    ll_raw = _ll(val_raw_ot, val_y_ot)
    ll_cal = _ll(p_ot_val_cal, val_y_ot)
    ll_br = _ll(val_br_ot, val_y_ot)

    boot_cal_vs_raw = _clustered_bootstrap(ll_cal - ll_raw, val_g, seed=11)
    boot_cal_vs_br = _clustered_bootstrap(ll_cal - ll_br, val_g, seed=13)
    boot_win_vs_br = _clustered_bootstrap(_ll(val_lk_win, val_y_win) - _ll(val_br_win, val_y_win), val_g, seed=17)

    val_b_ids = margin_bucket_id(abs_m[val_mask])
    buckets = []
    for k, name in enumerate(BUCKET_NAMES):
        m = val_b_ids == k
        if not np.any(m):
            continue
        buckets.append(
            {
                "abs_margin_bucket": name,
                "n_states": int(m.sum()),
                "actual_ot": round(float(val_y_ot[m].mean()), 4),
                "raw_ot_pred": round(float(val_raw_ot[m].mean()), 4),
                "cal_ot_pred": round(float(p_ot_val_cal[m].mean()), 4),
                "brownian_ot_pred": round(float(val_br_ot[m].mean()), 4),
            }
        )

    # Full-fit params for production ONLY after validating OOS improvement
    oos_improved = bool(boot_cal_vs_raw["mean_delta"] < 0.0 and boot_cal_vs_br["mean_delta"] < 0.0)
    full_params = fit_pooled_recalibrator(lk_ot_raw, abs_m, y_ot, game_ids=gids)
    full_params["oos_fit_games"] = int(n_fit)
    full_params["oos_val_games"] = int(len(uniq_games) - n_fit)
    full_params["oos_val_ot_logloss_raw"] = round(float(ll_raw.mean()), 5)
    full_params["oos_val_ot_logloss_cal"] = round(float(ll_cal.mean()), 5)
    full_params["oos_val_ot_logloss_brownian"] = round(float(ll_br.mean()), 5)

    report = {
        "n_fit_games": int(n_fit),
        "n_val_games": int(len(uniq_games) - n_fit),
        "n_val_states": int(val_mask.sum()),
        "params_fit_split": params,
        "oos_val_ot_ll_raw": round(float(ll_raw.mean()), 5),
        "oos_val_ot_ll_cal": round(float(ll_cal.mean()), 5),
        "oos_val_ot_ll_brownian": round(float(ll_br.mean()), 5),
        "oos_cal_vs_raw": boot_cal_vs_raw,
        "oos_cal_vs_brownian": boot_cal_vs_br,
        "oos_win_vs_brownian_preserved": boot_win_vs_br,
        "oos_val_margin_buckets": buckets,
        "oos_improved": oos_improved,
    }
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if save and oos_improved:
        OUT_MODEL.parent.mkdir(parents=True, exist_ok=True)
        OUT_MODEL.write_text(json.dumps(full_params, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
