"""Market-Anchored Residual Meta-Learner, PMF Mixture Pool, and Purged Walk-Forward CV."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from nba_pred.market import clip_prob, inv_logit, logit


def purged_walk_forward_splits(
    df: pd.DataFrame,
    *,
    min_train_seasons: int = 2,
    embargo_days: int = 2,
) -> Iterator[tuple[int, np.ndarray, np.ndarray]]:
    """Expanding season-boundary walk-forward CV with embargo around the season/fold boundary."""
    seasons = sorted(df["season"].dropna().unique().astype(int))
    dates = pd.to_datetime(df["game_date"])
    for idx in range(min_train_seasons, len(seasons)):
        eval_season = seasons[idx]
        eval_mask = (df["season"] == eval_season).to_numpy()
        eval_start = dates[eval_mask].min()
        cutoff = eval_start - pd.Timedelta(days=embargo_days)
        train_mask = ((df["season"] < eval_season) & (dates <= cutoff)).to_numpy()
        if train_mask.sum() >= 200 and eval_mask.sum() >= 50:
            yield eval_season, np.where(train_mask)[0], np.where(eval_mask)[0]


def linear_opinion_pool_pmf(pmfs: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    """Linear opinion pool over discrete PMFs (preserves OT bimodality; never averages quantiles)."""
    w = np.asarray(weights, dtype=float)
    w = w / np.sum(w)
    stacked = np.vstack([np.asarray(p, dtype=float) for p in pmfs])
    mixed = w @ stacked
    return mixed / np.sum(mixed)


def should_abstain_sides_vs_close(
    y: np.ndarray,
    p_meta: np.ndarray,
    p_close: np.ndarray,
) -> bool:
    """Return True if market-anchored meta predictions fail to beat close in log-loss."""
    y_arr = np.asarray(y, dtype=float)
    pm = clip_prob(p_meta)
    pc = clip_prob(p_close)
    ll_meta = float(-np.mean(y_arr * np.log(pm) + (1.0 - y_arr) * np.log(1.0 - pm)))
    ll_close = float(-np.mean(y_arr * np.log(pc) + (1.0 - y_arr) * np.log(1.0 - pc)))
    return bool(ll_meta >= ll_close)


@dataclass
class ResidualMetaLearner:
    """Market-anchored logistic residual stacker (M4 symmetric logit-diff only):
    logit(p_fair) = logit(p_market) + f(base_logits - market_logit)
    Zero unpenalized home-win intercept (b = 0.0) and zero unsigned magnitude features.
    Heavily L2-regularized so default behavior trusts market unless base signals consistently disagree.
    """

    l2_c: float = 0.08
    disagreement_cap: float = 0.65
    sides_abstain_if_worse_than_close: bool = False
    coef_: np.ndarray = field(default_factory=lambda: np.zeros(0))
    intercept_: float = 0.0
    sides_zero_weight_: bool = False

    def _build_meta_X(
        self,
        base_probs: dict[str, np.ndarray],
        market_prob: np.ndarray,
        context_df: pd.DataFrame | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        mkt_logit = logit(clip_prob(market_prob))
        if not base_probs:
            return np.zeros((len(mkt_logit), 0), dtype=float), mkt_logit
        base_logits = np.column_stack([logit(clip_prob(p)) for p in base_probs.values()])
        diffs = base_logits - mkt_logit[:, None]
        return diffs, mkt_logit

    def fit(
        self,
        base_probs_oof: dict[str, np.ndarray],
        market_prob: np.ndarray,
        y: np.ndarray,
        context_df: pd.DataFrame | None = None,
        *,
        close_prob: np.ndarray | None = None,
    ) -> "ResidualMetaLearner":
        X, mkt_logit = self._build_meta_X(base_probs_oof, market_prob, context_df)
        self.intercept_ = 0.0
        self.sides_zero_weight_ = False

        n, d = X.shape
        if d == 0 or n == 0:
            self.coef_ = np.zeros(d, dtype=float)
            return self

        # Fit regularized residual model with intercept fixed at b = 0.0 (zero home-win bias)
        from scipy.optimize import minimize

        reg = 1.0 / max(self.l2_c, 1e-4)
        y_arr = np.asarray(y, dtype=float)

        def loss_and_grad(coef: np.ndarray) -> tuple[float, np.ndarray]:
            z = mkt_logit + X @ coef
            p = inv_logit(z)
            nll = -np.mean(y_arr * np.log(clip_prob(p)) + (1.0 - y_arr) * np.log(clip_prob(1.0 - p)))
            pen = 0.5 * reg * float(np.sum(coef ** 2)) / n
            err = (p - y_arr) / n
            grad_c = X.T @ err + (reg / n) * coef
            return float(nll + pen), grad_c

        res = minimize(loss_and_grad, np.zeros(d, dtype=float), jac=True, method="BFGS")
        self.coef_ = res.x.copy()
        self.intercept_ = 0.0

        if self.sides_abstain_if_worse_than_close and close_prob is not None:
            p_fit = inv_logit(mkt_logit + X @ self.coef_)
            self.sides_zero_weight_ = should_abstain_sides_vs_close(y_arr, p_fit, close_prob)
        return self

    def predict(
        self,
        base_probs: dict[str, np.ndarray],
        market_prob: np.ndarray,
        context_df: pd.DataFrame | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X, mkt_logit = self._build_meta_X(base_probs, market_prob, context_df)
        disagreement = np.std(X, axis=1) if X.shape[1] > 1 else np.zeros(len(mkt_logit), dtype=float)
        if self.sides_zero_weight_ or len(self.coef_) != X.shape[1] or X.shape[1] == 0:
            delta = np.zeros(len(mkt_logit), dtype=float)
        else:
            delta = X @ self.coef_
        # Damp residual aggressively when ensemble disagreement exceeds cap or sides_zero_weight_ is active
        abstain = (disagreement > self.disagreement_cap) | np.full(len(mkt_logit), bool(self.sides_zero_weight_), dtype=bool)
        p_fair = inv_logit(mkt_logit + np.where(abstain, 0.0, delta))
        return clip_prob(p_fair), disagreement, abstain
