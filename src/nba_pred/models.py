"""Base learners M1 (Hierarchical Ridge + OT Mixture), M3 (Calibrated LightGBM), M3b (Calibrated RF)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# Import sklearn/scipy/numpy BEFORE lightgbm on Windows so OpenMP runtime resolves cleanly.
import lightgbm as lgb

from nba_pred.market import clip_prob, logit
from nba_pred.overtime import (
    DiscreteContinuousMarginPMF,
    _fallback_ot_points_pmf,
    fit_empirical_ot_points_pmf_from_df,
    fit_margin_pmf_model,
)
from nba_pred.timesfm_primitives import flip_game_features

FUNDAMENTAL_FEATURES = [
    "elo_diff",
    "net_rtg_diff_10",
    "net_rtg_diff_25",
    "expected_pace",
    "expected_home_ortg",
    "expected_away_ortg",
    "pace_efficiency_total",
    "league_total_ema50",
    "rest_diff_hours",
    "home_b2b_flag",
    "away_b2b_flag",
    "b2b_diff",
    "travel_km_diff",
    "altitude_high_flag",
    "altitude_fatigue",
    "injury_rapm_diff",
    "home_missing_rapm",
    "away_missing_rapm",
    "fg3_streak_diff",
    "is_playoff",
    "season_progress",
    "late_tank_mismatch",
]


def _clean_X(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    sub = df[cols].copy()
    for c in cols:
        sub[c] = pd.to_numeric(sub[c], errors="coerce").fillna(0.0)
    return sub.to_numpy(dtype=float)


@dataclass
class M1RatingsMixtureModel:
    """Reduced-form Ridge ratings + Sharpening A/B Normal-Mixture OT model.
    Uses out-of-fold CV residuals for sigma estimation, de-biased OT mixture variance,
    and TimesFM-style symmetric flip invariance across home/away perspective.
    """

    symmetric_flip: bool = True
    margin_model: object = field(default_factory=lambda: make_pipeline(StandardScaler(with_mean=False), RidgeCV(alphas=np.logspace(0, 4, 25))))
    total_model: object = field(default_factory=lambda: make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 4, 25))))
    margin_pmf: DiscreteContinuousMarginPMF = field(default_factory=DiscreteContinuousMarginPMF)
    ot_points_pmf: dict = field(default_factory=_fallback_ot_points_pmf)
    sigma_margin_reg: float = 13.8
    sigma_total_reg: float = 17.8
    ot1_pts_mean: float = 20.4
    ot1_pts_std: float = 6.2
    ot2_share: float = 0.114
    ot2_pts_mean: float = 38.0
    ot2_pts_std: float = 9.0

    def _design_pairs(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        X_r = _clean_X(df, FUNDAMENTAL_FEATURES)
        if not self.symmetric_flip:
            return X_r, X_r
        hca = np.where(df["neutral_site"].fillna(False), 0.0, 1.0) if "neutral_site" in df.columns else np.ones(len(df))
        X_f = _clean_X(flip_game_features(df), FUNDAMENTAL_FEATURES)
        return np.column_stack([hca, X_r]), np.column_stack([-hca, X_f])

    def _predict_mu_pair(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        Xr, Xf = self._design_pairs(df)
        if not self.symmetric_flip:
            return self.margin_model.predict(Xr), self.total_model.predict(Xr)
        mu_m = 0.5 * (self.margin_model.predict(Xr) - self.margin_model.predict(Xf))
        mu_t = 0.5 * (self.total_model.predict(Xr) + self.total_model.predict(Xf))
        return mu_m, mu_t

    def fit(self, df: pd.DataFrame) -> "M1RatingsMixtureModel":
        reg = df[df["is_ot"] == 0].reset_index(drop=True)
        if len(reg) < 50:
            reg = df.reset_index(drop=True)
        y_m = reg["home_margin"].to_numpy(dtype=float)
        y_t = reg["total_pts"].to_numpy(dtype=float)
        Xr, Xf = self._design_pairs(reg)

        # Estimate regulation sigmas & OOF predictions via TimeSeriesSplit (never in-sample)
        oof_m_pred_arr = np.full(len(reg), np.nan, dtype=float)
        oof_t_pred_arr = np.full(len(reg), np.nan, dtype=float)
        if len(reg) >= 250:
            tss = TimeSeriesSplit(n_splits=5)
            oof_m_res, oof_t_res = [], []
            for tr, va in tss.split(reg):
                if self.symmetric_flip:
                    Xm_tr = np.vstack([Xr[tr], Xf[tr]])
                    ym_tr = np.concatenate([y_m[tr], -y_m[tr]])
                    yt_tr = np.concatenate([y_t[tr], y_t[tr]])
                    mm = make_pipeline(StandardScaler(with_mean=False), RidgeCV(alphas=np.logspace(0, 4, 25))).fit(Xm_tr, ym_tr)
                    tm = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 4, 25))).fit(Xm_tr, yt_tr)
                    pred_m = 0.5 * (mm.predict(Xr[va]) - mm.predict(Xf[va]))
                    pred_t = 0.5 * (tm.predict(Xr[va]) + tm.predict(Xf[va]))
                else:
                    mm = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 4, 25))).fit(Xr[tr], y_m[tr])
                    tm = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 4, 25))).fit(Xr[tr], y_t[tr])
                    pred_m = mm.predict(Xr[va])
                    pred_t = tm.predict(Xr[va])
                oof_m_pred_arr[va] = pred_m
                oof_t_pred_arr[va] = pred_t
                oof_m_res.append(y_m[va] - pred_m)
                oof_t_res.append(y_t[va] - pred_t)
            self.sigma_margin_reg = float(np.std(np.concatenate(oof_m_res), ddof=1))
            self.sigma_total_reg = float(np.std(np.concatenate(oof_t_res), ddof=1))

        if self.symmetric_flip:
            X_aug = np.vstack([Xr, Xf])
            self.margin_model = make_pipeline(StandardScaler(with_mean=False), RidgeCV(alphas=np.logspace(0, 4, 25))).fit(
                X_aug, np.concatenate([y_m, -y_m])
            )
            self.total_model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 4, 25))).fit(
                X_aug, np.concatenate([y_t, y_t])
            )
        else:
            self.margin_model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 4, 25))).fit(Xr, y_m)
            self.total_model = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(0, 4, 25))).fit(Xr, y_t)

        # Fold-local F7a: Fit DiscreteContinuousMarginPMF excess-mass {0, +/-1, +/-2, +/-3}
        # and empirical OT-points PMF strictly using OOF predictions when available.
        pred_m_fallback, pred_t_fallback = self._predict_mu_pair(df)
        reg_is_ot = (df["is_ot"] == 0).to_numpy()
        mu_m_for_pmf = pred_m_fallback.copy()
        mu_t_for_pmf = pred_t_fallback.copy()
        if np.any(np.isfinite(oof_m_pred_arr)) and int(reg_is_ot.sum()) == len(oof_m_pred_arr):
            finite_m = np.isfinite(oof_m_pred_arr)
            reg_indices = np.flatnonzero(reg_is_ot)[finite_m]
            mu_m_for_pmf[reg_indices] = oof_m_pred_arr[finite_m]
            mu_t_for_pmf[reg_indices] = oof_t_pred_arr[finite_m]

        pmf_df = pd.DataFrame(
            {
                "mu_margin": mu_m_for_pmf,
                "reg_margin": df["home_margin"].to_numpy(dtype=float) if "home_margin" in df.columns else np.zeros(len(df)),
                "is_ot": df["is_ot"].to_numpy(dtype=int) if "is_ot" in df.columns else np.zeros(len(df), dtype=int),
            }
        )
        self.margin_pmf = fit_margin_pmf_model(
            pmf_df,
            spread_col="mu_margin",
            margin_col="reg_margin",
            is_ot_col="is_ot",
            sigma_margin=self.sigma_margin_reg,
        )

        self.ot_points_pmf = fit_empirical_ot_points_pmf_from_df(
            df,
            mu_total_reg=mu_t_for_pmf,
            sigma_total_reg=self.sigma_total_reg,
            total_col="total_pts",
            is_ot_col="is_ot",
        )
        self.ot1_pts_mean = float(self.ot_points_pmf.get("ot1_added_points_mean", 20.4))
        self.ot1_pts_std = float(self.ot_points_pmf.get("ot1_std_total", 6.2))
        self.ot2_share = float(self.ot_points_pmf.get("ot2_share", 0.114))
        self.ot2_pts_mean = float(self.ot_points_pmf.get("ot2_added_points_mean", 38.0))
        self.ot2_pts_std = float(self.ot_points_pmf.get("ot2_std_total", 9.0))
        return self

    def predict_params(self, df: pd.DataFrame) -> pd.DataFrame:
        mu_margin, mu_total_reg = self._predict_mu_pair(df)
        sd = max(float(self.sigma_margin_reg), 8.0)
        p_ot = np.array(
            [self.margin_pmf.p_ot(float(m), sigma_margin=sd, spread=float(m)) for m in mu_margin],
            dtype=float,
        )
        p_ot = np.clip(p_ot, 0.002, 0.25)

        if self.symmetric_flip:
            p_home = np.array(
                [
                    0.5
                    * (
                        self.margin_pmf.p_home_win(float(m), sigma_margin=sd, spread=float(m))
                        + (1.0 - self.margin_pmf.p_home_win(float(-m), sigma_margin=sd, spread=float(-m)))
                    )
                    for m in mu_margin
                ],
                dtype=float,
            )
        else:
            p_home = np.array(
                [self.margin_pmf.p_home_win(float(m), sigma_margin=sd, spread=float(m)) for m in mu_margin],
                dtype=float,
            )
        p_home = clip_prob(p_home)

        ot_expected_add = float(self.ot_points_pmf.get("ot_added_points_mean", 22.9))
        return pd.DataFrame(
            {
                "mu_margin": mu_margin,
                "mu_total_reg": mu_total_reg,
                "p_ot": p_ot,
                "p_home": p_home,
                "mu_total_expected": mu_total_reg + p_ot * ot_expected_add,
            },
            index=df.index,
        )

    def prob_over_regulation(self, mu_total_reg: np.ndarray, line: np.ndarray) -> np.ndarray:
        """Normal regulation-only P(total > line) without the OT branch."""
        mu_arr = np.asarray(mu_total_reg, dtype=float)
        line_arr = np.asarray(line, dtype=float)
        return clip_prob(1.0 - norm.cdf((line_arr - mu_arr) / self.sigma_total_reg))

    def prob_over_mixture(self, mu_total_reg: np.ndarray, p_ot: np.ndarray, line: np.ndarray) -> np.ndarray:
        mu_arr = np.asarray(mu_total_reg, dtype=float)
        pot_arr = np.asarray(p_ot, dtype=float)
        line_arr = np.asarray(line, dtype=float)
        p_reg = 1.0 - norm.cdf((line_arr - mu_arr) / self.sigma_total_reg)

        pmf_dict = self.ot_points_pmf.get("points_pmf") or _fallback_ot_points_pmf()["points_pmf"]
        pts_grid = np.array(sorted(pmf_dict.keys()), dtype=float)
        pts_probs = np.array([pmf_dict[int(k)] for k in pts_grid], dtype=float)
        pts_probs = pts_probs / max(float(pts_probs.sum()), 1e-12)

        p_ot_over = (
            1.0 - norm.cdf((line_arr[:, None] - (mu_arr[:, None] + pts_grid[None, :])) / self.sigma_total_reg)
        ) @ pts_probs
        return clip_prob((1.0 - pot_arr) * p_reg + pot_arr * p_ot_over)

    def prob_over_gaussian(self, mu_total_expected: np.ndarray, line: np.ndarray, sigma_total: float | None = None) -> np.ndarray:
        sig = sigma_total if sigma_total is not None else self.sigma_total_reg
        return clip_prob(1.0 - norm.cdf((line - mu_total_expected) / sig))


@dataclass
class CalibratedClassifierBase:
    """Tabular binary classifier (LightGBM or RandomForest) with optional symmetric flip invariance & temporal calibration."""

    kind: str = "lgbm"
    feature_cols: list[str] = field(default_factory=lambda: list(FUNDAMENTAL_FEATURES))
    calibration: str = "platt"
    symmetric_flip: bool = True
    model: object = None
    calibrator: object = None

    def _make_estimator(self):
        if self.kind == "lgbm":
            return lgb.LGBMClassifier(
                n_estimators=220,
                learning_rate=0.03,
                num_leaves=15,
                max_depth=4,
                min_child_samples=60 if self.symmetric_flip else 40,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=2.0,
                reg_lambda=5.0,
                random_state=42,
                verbose=-1,
            )
        return RandomForestClassifier(
            n_estimators=250,
            max_depth=7,
            min_samples_leaf=25,
            max_features="sqrt",
            random_state=42,
            n_jobs=-1,
        )

    def _design_pairs(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        Xr = _clean_X(df, self.feature_cols)
        if not self.symmetric_flip:
            return Xr, Xr
        hca = np.where(df["neutral_site"].fillna(False), 0.0, 1.0) if "neutral_site" in df.columns else np.ones(len(df))
        Xf = _clean_X(flip_game_features(df), self.feature_cols)
        return np.column_stack([hca, Xr]), np.column_stack([-hca, Xf])

    def _predict_raw(self, model, Xr: np.ndarray, Xf: np.ndarray) -> np.ndarray:
        if not self.symmetric_flip:
            return clip_prob(model.predict_proba(Xr)[:, 1])
        p_real = model.predict_proba(Xr)[:, 1]
        p_flip = 1.0 - model.predict_proba(Xf)[:, 1]
        return clip_prob(0.5 * (p_real + p_flip))

    def fit(self, df: pd.DataFrame, target_col: str) -> "CalibratedClassifierBase":
        sub = df.dropna(subset=[target_col]).copy()
        Xr, Xf = self._design_pairs(sub)
        y = sub[target_col].to_numpy(dtype=int)

        if self.calibration != "none" and len(sub) >= 300:
            tss = TimeSeriesSplit(n_splits=4)
            oof_p, oof_y = [], []
            for tr, va in tss.split(Xr):
                m = self._make_estimator()
                if self.symmetric_flip:
                    m.fit(np.vstack([Xr[tr], Xf[tr]]), np.concatenate([y[tr], 1 - y[tr]]))
                else:
                    m.fit(Xr[tr], y[tr])
                oof_p.append(self._predict_raw(m, Xr[va], Xf[va]))
                oof_y.append(y[va])
            raw_cal = np.concatenate(oof_p)
            y_cal = np.concatenate(oof_y)
            if self.calibration == "isotonic":
                iso = IsotonicRegression(out_of_bounds="clip")
                iso.fit(raw_cal, y_cal)
                self.calibrator = iso
            else:
                lr = LogisticRegression(C=1.0)
                lr.fit(logit(raw_cal).reshape(-1, 1), y_cal)
                self.calibrator = lr
        else:
            self.calibrator = None

        self.model = self._make_estimator()
        if self.symmetric_flip:
            self.model.fit(np.vstack([Xr, Xf]), np.concatenate([y, 1 - y]))
        else:
            self.model.fit(Xr, y)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        Xr, Xf = self._design_pairs(df)
        raw = self._predict_raw(self.model, Xr, Xf)
        if self.calibrator is None:
            return raw
        if isinstance(self.calibrator, IsotonicRegression):
            return clip_prob(self.calibrator.predict(raw))
        return clip_prob(self.calibrator.predict_proba(logit(raw).reshape(-1, 1))[:, 1])
