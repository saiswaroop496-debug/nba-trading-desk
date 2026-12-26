"""Lightweight TimesFM-inspired forecasting primitives (pure NumPy/scikit-learn/LightGBM).

Audit & walk-forward OOS selection (from google-research/timesfm):
  KEEP (empirically proven OOS wins on NBA data):
    1. Symmetric Flip Invariance (`flip_game_features`): adapted from TimesFM
       `force_flip_invariance` for home/away game perspective symmetry (M1, M3, M3b).
    2. Pooled XReg Residual-Covariate Decomposition (`PooledXRegQuantileForecaster`):
       adapted from TimesFM `xreg_lib` (`"xreg + base"` mode) using StandardScaler + RidgeCV
       on strictly ASOF context covariates (`is_home`, `delta_vacant_minutes`, opp DRtg/pace,
       rest/B2B, trailing trends), without JAX or per-series tiny-sample overfit.
    3. 9-Quantile Forecast Head + Monotonicity + Continuous CDF (`DEFAULT_QUANTILES`,
       `fix_quantile_crossing`, `infer_nonnegative_quantiles`, `quantiles_to_prob_over`):
       adapted from TimesFM 2.5 quantile head `(0.1..0.9)` for non-Gaussian/skewed player
       minutes, points, and PRA distributions.
    4. Masked Causal Running Stats: strictly lagged `shift(1)` stats over played games
       (`min > 0`), never linearly interpolating across DNP/injury absences.

  LEAVE (explicitly rejected after audit / OOS ablation):
    - Pretrained 200M/330M/500M Transformer weights, PyTorch/JAX/Flax/MLX stacks, LoRA/PEFT
    - JAX/XLA solver in `xreg_lib` (`jnp.linalg.pinv`)
    - Unpooled per-player in-context Ridge (hurt OOS on short 15-80 game player histories)
    - Conditional linear detrending (hurt OOS in ablation while adding Python loop latency)
    - Noisy-std RevIN target division on tree quantiles & `signed_sqrt` (hurt OOS vs raw/centered)
    - 11-quantile tail extension `(0.05..0.95)` (no OOS gain over 9-quantile `0.1..0.9`, 22% slower)
    - Quantile head on game totals/margins (lost to Symmetric Ridge M1 + OT Normal-Mixture)
    - Fixed-grid calendar/holiday encodings, linear NaN interpolation, multi-step patch stitching
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Import sklearn/scipy/numpy BEFORE lightgbm on Windows so OpenMP runtime resolves cleanly.
import lightgbm as lgb

DEFAULT_QUANTILES: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

_SYMMETRIC_NEGATE_COLS = (
    "elo_diff",
    "net_rtg_diff_10",
    "net_rtg_diff_25",
    "rest_diff_hours",
    "b2b_diff",
    "travel_km_diff",
    "injury_rapm_diff",
    "fg3_streak_diff",
)
_SYMMETRIC_SWAP_PAIRS = (
    ("expected_home_ortg", "expected_away_ortg"),
    ("home_b2b_flag", "away_b2b_flag"),
    ("home_missing_rapm", "away_missing_rapm"),
)


def flip_game_features(df: pd.DataFrame) -> pd.DataFrame:
    """Swap home/away perspective for TimesFM-style symmetric flip invariance."""
    flipped = df.copy()
    for col in _SYMMETRIC_NEGATE_COLS:
        if col in flipped.columns:
            flipped[col] = -df[col]
    for h_col, a_col in _SYMMETRIC_SWAP_PAIRS:
        if h_col in flipped.columns and a_col in flipped.columns:
            flipped[h_col] = df[a_col]
            flipped[a_col] = df[h_col]
    return flipped


def fix_quantile_crossing(q_vals: np.ndarray, median_idx: int = 4) -> np.ndarray:
    """Enforce monotonic non-crossing quantiles outward from median (TimesFM 2.5 pattern)."""
    q = np.asarray(q_vals, dtype=float).copy()
    was_1d = q.ndim == 1
    if was_1d:
        q = q[None, :]
    n_q = q.shape[1]
    mid = int(np.clip(median_idx, 0, max(n_q - 1, 0)))
    for i in range(mid - 1, -1, -1):
        q[:, i] = np.minimum(q[:, i], q[:, i + 1])
    for i in range(mid + 1, n_q):
        q[:, i] = np.maximum(q[:, i], q[:, i - 1])
    return q[0] if was_1d else q


def infer_nonnegative_quantiles(q_vals: np.ndarray, is_positive: bool = True) -> np.ndarray:
    """Clamp quantiles to >= 0 when series support is non-negative (TimesFM `infer_is_positive`)."""
    q = np.asarray(q_vals, dtype=float)
    return np.maximum(q, 0.0) if is_positive else q


def quantiles_to_prob_over(
    q_vals: np.ndarray,
    lines: np.ndarray | float,
    q_levels: Sequence[float] = DEFAULT_QUANTILES,
    *,
    is_positive: bool = True,
    clip_eps: float = 0.01,
) -> np.ndarray:
    """Convert monotonic quantile forecasts into calibrated continuous CDF tail probabilities P(Y > line)."""
    levels = np.asarray(q_levels, dtype=float)
    q = infer_nonnegative_quantiles(fix_quantile_crossing(q_vals, median_idx=len(levels) // 2), is_positive=is_positive)
    if q.ndim == 1:
        q = q[None, :]
    lines_arr = np.broadcast_to(np.asarray(lines, dtype=float), (q.shape[0],))

    z_low = float(norm.ppf(levels[0]))
    z_high = float(norm.ppf(levels[-1]))
    p_over = np.empty(q.shape[0], dtype=float)

    for i in range(q.shape[0]):
        qi = q[i]
        line = float(lines_arr[i])
        lo_idx = 1 if len(qi) >= 5 else 0
        hi_idx = -2 if len(qi) >= 5 else -1
        iqr_span = max(float(qi[hi_idx] - qi[lo_idx]), 0.5)
        z_span = max(float(norm.ppf(levels[hi_idx]) - norm.ppf(levels[lo_idx])), 0.5)
        sigma_tail = max(iqr_span / z_span, 0.5)

        if line <= qi[0]:
            if is_positive and qi[0] <= 1e-6:
                cdf = 0.0 if line <= 0.0 else float(levels[0]) * min(1.0, line / max(float(qi[1]), 1e-3))
            else:
                cdf = float(norm.cdf(z_low + (line - float(qi[0])) / sigma_tail))
        elif line >= qi[-1]:
            cdf = float(norm.cdf(z_high + (line - float(qi[-1])) / sigma_tail))
        else:
            cdf = float(np.interp(line, qi, levels))
        p_over[i] = 1.0 - cdf

    return np.clip(p_over, clip_eps, 1.0 - clip_eps)


def quantiles_to_mean(q_vals: np.ndarray, q_levels: Sequence[float] = DEFAULT_QUANTILES) -> np.ndarray:
    """Compute expected value by uniform quantile midpoint integration over monotonic quantiles."""
    levels = np.asarray(q_levels, dtype=float)
    q = fix_quantile_crossing(q_vals, median_idx=len(levels) // 2)
    if len(levels) == 1:
        return q[..., 0]
    # Use probability mass intervals with tail weights equal to symmetric boundary increments
    if np.allclose(np.diff(levels), levels[1] - levels[0]):
        return np.mean(q, axis=-1)
    weights = np.empty_like(levels)
    weights[0] = 0.5 * (levels[1] - levels[0]) + levels[0]
    weights[-1] = 0.5 * (levels[-1] - levels[-2]) + (1.0 - levels[-1])
    weights[1:-1] = 0.5 * (levels[2:] - levels[:-2])
    weights = weights / np.sum(weights)
    return q @ weights


def _clean_matrix(df: pd.DataFrame, cols: Sequence[str]) -> np.ndarray:
    sub = df[list(cols)].copy()
    for c in cols:
        sub[c] = pd.to_numeric(sub[c], errors="coerce").fillna(0.0)
    return sub.to_numpy(dtype=float)


@dataclass
class PooledXRegQuantileForecaster:
    """Pure NumPy/sklearn/LightGBM TimesFM XReg + 9-Quantile Forecaster.

    Combines:
      1. Pooled XReg Ridge head predicting centered deviation `y - ema_anchor` from strictly
         ASOF covariates (`xreg_cols`), yielding `mu_xreg = ema_anchor + xreg_delta` and
         empirical residual quantiles `emp_q_res_`.
      2. 9-quantile LightGBM head (`DEFAULT_QUANTILES = 0.1..0.9`) predicting conditional
         quantiles of `y` (or residual `y - mu_xreg` when `residual_mode=True`) given player +
         matchup covariates plus `xreg_delta`, enforcing non-crossing and non-negativity.
    """

    target_col: str
    ema_col: str
    xreg_cols: list[str]
    feature_cols: list[str]
    quantiles: tuple[float, ...] = DEFAULT_QUANTILES
    is_positive: bool = True
    residual_mode: bool = False
    n_estimators: int = 120
    learning_rate: float = 0.05
    num_leaves: int = 15
    max_depth: int = 4
    min_child_samples: int = 80
    emp_blend_weight: float = 0.12
    xreg_model: object = field(default_factory=lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 4, 15))))
    quantile_models: list[object] = field(default_factory=list)
    emp_q_res_: np.ndarray = field(default_factory=lambda: np.zeros(len(DEFAULT_QUANTILES)))

    def fit(self, df: pd.DataFrame) -> "PooledXRegQuantileForecaster":
        sub = df.dropna(subset=[self.target_col, self.ema_col]).copy()
        y = sub[self.target_col].to_numpy(dtype=float)
        ema = sub[self.ema_col].to_numpy(dtype=float)
        X_xreg = _clean_matrix(sub, self.xreg_cols)
        X_base = _clean_matrix(sub, self.feature_cols)

        # Stage 1: Pooled XReg Ridge predicting deviation from player's EMA anchor
        self.xreg_model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 4, 15)))
        self.xreg_model.fit(X_xreg, y - ema)
        xreg_delta = self.xreg_model.predict(X_xreg)
        mu_xreg = ema + xreg_delta
        res_xreg = y - mu_xreg
        self.emp_q_res_ = np.quantile(res_xreg, self.quantiles)

        # Stage 2: 9-Quantile LightGBM head conditioned on full covariates + xreg_delta
        X_q = np.column_stack([X_base, xreg_delta])
        q_target = res_xreg if self.residual_mode else y
        self.quantile_models = []
        for qi, tau in enumerate(self.quantiles):
            qm = lgb.LGBMRegressor(
                objective="quantile",
                alpha=float(tau),
                n_estimators=self.n_estimators,
                learning_rate=self.learning_rate,
                num_leaves=self.num_leaves,
                max_depth=self.max_depth,
                min_child_samples=self.min_child_samples,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=1.0,
                reg_lambda=5.0,
                random_state=42 + qi,
                verbose=-1,
                n_jobs=4,
            )
            qm.fit(X_q, q_target)
            self.quantile_models.append(qm)
        return self

    def predict_quantiles(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return `(q_lgb, q_xreg_emp)` monotonic non-negative quantile matrices `(N, len(quantiles))`."""
        ema = pd.to_numeric(df[self.ema_col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        X_xreg = _clean_matrix(df, self.xreg_cols)
        X_base = _clean_matrix(df, self.feature_cols)
        xreg_delta = self.xreg_model.predict(X_xreg)
        mu_xreg = ema + xreg_delta

        q_emp = mu_xreg[:, None] + self.emp_q_res_[None, :]
        X_q = np.column_stack([X_base, xreg_delta])
        q_lgb_raw = np.column_stack([qm.predict(X_q) for qm in self.quantile_models])
        q_lgb = (mu_xreg[:, None] + q_lgb_raw) if self.residual_mode else q_lgb_raw

        mid = len(self.quantiles) // 2
        q_lgb = infer_nonnegative_quantiles(fix_quantile_crossing(q_lgb, median_idx=mid), is_positive=self.is_positive)
        q_emp = infer_nonnegative_quantiles(fix_quantile_crossing(q_emp, median_idx=mid), is_positive=self.is_positive)
        return q_lgb, q_emp

    def predict_prob_over(self, df: pd.DataFrame, lines: np.ndarray | float, clip_eps: float = 0.01) -> np.ndarray:
        """Predict P(Y > line) blending XReg+Q9 LightGBM CDF with XReg+Empirical-Q CDF."""
        q_lgb, q_emp = self.predict_quantiles(df)
        p_lgb = quantiles_to_prob_over(q_lgb, lines, self.quantiles, is_positive=self.is_positive, clip_eps=clip_eps)
        if self.emp_blend_weight <= 0.0:
            return p_lgb
        p_emp = quantiles_to_prob_over(q_emp, lines, self.quantiles, is_positive=self.is_positive, clip_eps=clip_eps)
        w = float(np.clip(self.emp_blend_weight, 0.0, 1.0))
        return np.clip((1.0 - w) * p_lgb + w * p_emp, clip_eps, 1.0 - clip_eps)

    def predict_summary(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predict quantile summary (mean, q10, q50, q90) on df."""
        q_lgb, _ = self.predict_quantiles(df)
        mid = len(self.quantiles) // 2
        return pd.DataFrame(
            {
                "mean": quantiles_to_mean(q_lgb, self.quantiles),
                "q10": q_lgb[:, 0],
                "q50": q_lgb[:, mid],
                "q90": q_lgb[:, -1],
            },
            index=df.index,
        )
