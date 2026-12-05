"""Artifact Boost v3: Residual boosting + unsupervised train+test frequency + joint original-data model.

Key additions over v2 (artifact_boost_v2.py):
1. Unsupervised exact-value frequency across unlabeled train+test (~1M rows) +
   synthetic oversampling shift ratio vs original_data/credit_card_fraud_2026.csv.
2. Joint source-generator probability feature (`orig_model_logit`): a lightweight
   regularized LightGBM trained strictly on the 20,000 original_data rows (zero
   competition labels) + 2-way pairwise source logits on 12 interaction pairs.
3. Dual-scale 5-fold Cross-fit Target Encoding (m_low=25 for sharp high-count
   signals + m_high=200 for smooth rare-value shrinkage).
4. Residual XGBoost (`ResidualXGBClassifierV3`) using out-of-fold prior logits
   directly as `base_margin`, dedicating 100% of tree capacity to residual errors.
5. Standalone XGBoost d2/d3, LightGBM d2, and CatBoost CTR=2 on v3 features.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.validation import check_is_fitted

from artifact_boost_v2 import (
    BOOL_COLUMNS,
    FLOAT_COLUMNS,
    GROUP_AGGS,
    INT_COLUMNS,
    PAIR_COLUMNS,
    _quantize_numeric,
    _str_keys,
    _te_mapping,
)

MODEL_VERSION = "artifact_boost_v3_residual_multifamily"


def to_logit(p: np.ndarray) -> np.ndarray:
    return logit(np.clip(np.asarray(p, dtype=np.float64), 1e-7, 1.0 - 1e-7))


def build_unsupervised_freq_maps(frames: list[pd.DataFrame]) -> dict[str, dict]:
    """Compute purely unlabeled exact-value counts across train + test (zero labels)."""
    combined = pd.concat(frames, ignore_index=True)
    freq_maps = {}
    for col in FLOAT_COLUMNS + INT_COLUMNS:
        if col in combined.columns:
            q = _quantize_numeric(combined[col], col)
            freq_maps[col] = q.value_counts(sort=False).to_dict()
    return freq_maps


def dual_crossfit_te(
    keys: pd.Series,
    labels: np.ndarray,
    fold_id: np.ndarray,
    m_low: float = 25.0,
    m_high: float = 200.0,
):
    """5-fold cross-fitted dual-smoothing log-odds Target Encoding + log frequency."""
    labels = np.asarray(labels, dtype=float)
    keys = pd.Series(keys).reset_index(drop=True)
    enc_low = np.empty(len(labels), dtype=np.float32)
    enc_high = np.empty(len(labels), dtype=np.float32)
    freq = np.empty(len(labels), dtype=np.float32)

    for f in np.unique(fold_id):
        tr, va = fold_id != f, fold_id == f
        est_l, cnt, prior = _te_mapping(keys[tr], labels[tr], m_low)
        est_h, _, _ = _te_mapping(keys[tr], labels[tr], m_high)
        prior_logit = logit(np.clip(prior, 1e-6, 1.0 - 1e-6))

        pl = keys[va].map(est_l).fillna(prior).to_numpy(dtype=float)
        ph = keys[va].map(est_h).fillna(prior).to_numpy(dtype=float)
        enc_low[va] = logit(np.clip(pl, 1e-6, 1.0 - 1e-6)) - prior_logit
        enc_high[va] = logit(np.clip(ph, 1e-6, 1.0 - 1e-6)) - prior_logit
        freq[va] = np.log1p(keys[va].map(cnt).fillna(0.0).to_numpy(dtype=float))

    est_l_full, cnt_full, prior_full = _te_mapping(keys, labels, m_low)
    est_h_full, _, _ = _te_mapping(keys, labels, m_high)
    return enc_low, enc_high, freq, (est_l_full, est_h_full, cnt_full, prior_full)


class ArtifactFeatureBuilderV3:
    """Leak-free v3 feature engineering pipeline."""

    def __init__(
        self,
        source_path: str | None = None,
        unsupervised_freq_maps: dict[str, dict] | None = None,
        te_low: float = 25.0,
        te_high: float = 200.0,
        te_folds: int = 5,
        source_smoothing: float = 25.0,
        seed: int = 20261205,
        n_jobs: int = 4,
    ):
        self.source_path = source_path
        self.unsupervised_freq_maps = unsupervised_freq_maps or {}
        self.te_low = te_low
        self.te_high = te_high
        self.te_folds = te_folds
        self.source_smoothing = source_smoothing
        self.seed = seed
        self.n_jobs = n_jobs

    def _fit_source_artifacts(self, feature_cols: list[str]):
        self.source_maps_ = {}
        self.source_pair_maps_ = {}
        self.source_prior_logit_ = 0.0
        self.orig_booster_ = None
        self.orig_cat_cols_ = []
        self.orig_categories_ = {}
        self.source_rows_ = 0

        if self.source_path is None:
            return
        path = Path(self.source_path)
        if not path.exists():
            return

        self.source_sha256_ = hashlib.sha256(path.read_bytes()).hexdigest()
        src = pd.read_csv(path)
        self.source_rows_ = len(src)
        y_src = pd.to_numeric(src["is_fraud"], errors="coerce").to_numpy(dtype=np.int8)
        prior = float(np.mean(y_src))
        self.source_prior_logit_ = float(logit(np.clip(prior, 1e-6, 1.0 - 1e-6)))

        # 1. Marginal 24-column source evidence
        for col in feature_cols:
            if col not in src.columns:
                continue
            if col in FLOAT_COLUMNS or col in INT_COLUMNS:
                keys = _quantize_numeric(src[col], col)
            else:
                keys = _str_keys(src[col])
            stats = pd.DataFrame({"k": keys, "y": y_src}).groupby("k", sort=False)["y"].agg(["size", "sum"])
            rate = (stats["sum"] + self.source_smoothing * prior) / (stats["size"] + self.source_smoothing)
            self.source_maps_[col] = {
                "count": stats["size"].to_dict(),
                "logit": (logit(np.clip(rate, 1e-6, 1.0 - 1e-6)) - self.source_prior_logit_).to_dict(),
            }

        # 2. Pairwise 2-way source logits on PAIR_COLUMNS
        for a, b in PAIR_COLUMNS:
            if a in src.columns and b in src.columns:
                aa = _str_keys(src[a]).reset_index(drop=True)
                bb = _str_keys(src[b]).reset_index(drop=True)
                pk = aa.str.len().astype(str) + ":" + aa + bb
                stats = pd.DataFrame({"k": pk, "y": y_src}).groupby("k", sort=False)["y"].agg(["size", "sum"])
                rate = (stats["sum"] + self.source_smoothing * prior) / (stats["size"] + self.source_smoothing)
                self.source_pair_maps_[f"{a}__{b}"] = (
                    logit(np.clip(rate, 1e-6, 1.0 - 1e-6)) - self.source_prior_logit_
                ).to_dict()

        # 3. Joint probability model trained strictly on original_data (20k rows)
        usable = [c for c in feature_cols if c in src.columns]
        src_X = {}
        for col in usable:
            s = src[col]
            if not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
                cats = pd.Categorical(s).categories.tolist()
                self.orig_categories_[col] = cats
                self.orig_cat_cols_.append(col)
                src_X[col] = pd.Categorical(s, categories=cats)
            else:
                src_X[col] = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float32)
        src_df = pd.DataFrame(src_X)
        self.orig_feature_cols_ = usable
        ds = lgb.Dataset(src_df, label=y_src, categorical_feature=self.orig_cat_cols_, free_raw_data=True)
        self.orig_booster_ = lgb.train(
            {
                "objective": "binary",
                "verbosity": -1,
                "learning_rate": 0.03,
                "max_depth": 3,
                "num_leaves": 7,
                "min_data_in_leaf": 60,
                "lambda_l2": 15.0,
                "feature_fraction": 0.75,
                "bagging_fraction": 0.85,
                "bagging_freq": 1,
                "num_threads": self.n_jobs,
                "deterministic": True,
                "seed": self.seed,
            },
            ds,
            num_boost_round=350,
        )

    def _predict_orig_logit(self, raw: pd.DataFrame) -> np.ndarray:
        if self.orig_booster_ is None:
            return np.zeros(len(raw), dtype=np.float32)
        cols = {}
        for col in self.orig_feature_cols_:
            s = raw[col]
            if col in self.orig_categories_:
                known = s.where(s.isin(self.orig_categories_[col]))
                cols[col] = pd.Categorical(known, categories=self.orig_categories_[col])
            else:
                cols[col] = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float32)
        p = self.orig_booster_.predict(pd.DataFrame(cols), num_threads=self.n_jobs)
        return to_logit(p).astype(np.float32)

    def _extract_base(self, X: pd.DataFrame):
        raw = X.loc[:, self.feature_names_in_]
        feats = {}
        key_cols = {}

        for col in self.feature_names_in_:
            s = raw[col]
            if col in self.categories_:
                known = s.where(s.isin(self.categories_[col]))
                feats[col] = pd.Categorical(known, categories=self.categories_[col])
                key_cols[col] = _str_keys(s).reset_index(drop=True)
            else:
                feats[col] = (
                    pd.to_numeric(s, errors="coerce")
                    .replace([np.inf, -np.inf], np.nan)
                    .to_numpy(dtype=np.float32)
                )

        # Joint original-data model prediction
        feats["orig_model_logit"] = self._predict_orig_logit(raw)

        # Float digits + exact/rounded keys
        for col in FLOAT_COLUMNS:
            if col not in raw.columns:
                continue
            vals = pd.to_numeric(raw[col], errors="coerce").to_numpy(dtype=float)
            finite = np.isfinite(vals)
            v = np.where(finite, np.clip(np.abs(vals), 0.0, 1e12), 0.0)
            cents = np.rint(v * 100.0).astype(np.int64)
            integer = np.floor(v).astype(np.int64)
            order = np.floor(np.log10(np.maximum(v, 1e-12)))
            lead1 = np.floor(v / np.power(10.0, order)).astype(np.int64)
            lead2 = np.floor(v / np.power(10.0, order - 1.0)).astype(np.int64)

            for suffix, arr in (
                ("cent", cents % 100),
                ("tenth", (cents // 10) % 10),
                ("ones", integer % 10),
                ("leading1", lead1),
                ("leading2", lead2),
                ("order", order),
            ):
                cname = f"dig_{col}_{suffix}"
                feats[cname] = np.where(finite, arr, np.nan).astype(np.float32)
                if suffix == "cent":
                    key_cols[cname] = pd.Series(np.where(finite, arr, -999), dtype=np.int64)

            key_cols[f"exact_{col}"] = _quantize_numeric(raw[col], col)
            key_cols[f"round1_{col}"] = pd.Series(
                np.where(finite, np.rint(v * 10.0).astype(np.int64), -999), dtype=np.int64
            )

        # Integer exact keys
        for col in INT_COLUMNS:
            if col in raw.columns:
                key_cols[f"exact_{col}"] = _quantize_numeric(raw[col], col)

        # Unsupervised train+test frequency & synthetic oversampling shift ratio
        scale_ratio = 50.0  # ~1,000,000 synthetic rows / 20,000 original rows
        for col, umap in self.unsupervised_freq_maps.items():
            if col not in raw.columns:
                continue
            q = _quantize_numeric(raw[col], col)
            cnt_all = q.map(umap).fillna(0.0).to_numpy(dtype=np.float32)
            feats[f"all_logfreq_{col}"] = np.log1p(cnt_all).astype(np.float32)
            if col in self.source_maps_:
                cnt_orig = q.map(self.source_maps_[col]["count"]).fillna(0.0).to_numpy(dtype=np.float32)
                feats[f"synth_shift_{col}"] = (
                    np.log1p(cnt_all) - np.log1p(cnt_orig * scale_ratio)
                ).astype(np.float32)

        # Domain ratios & risk flags
        if "amount_usd" in raw.columns and "account_balance_usd" in raw.columns:
            amt, bal = feats["amount_usd"], feats["account_balance_usd"]
            feats["ratio_amt_bal"] = (amt / (np.maximum(bal, 0.0) + 1.0)).astype(np.float32)
            feats["log_amt_usd"] = np.log1p(np.maximum(amt, 0.0)).astype(np.float32)
            feats["log_bal_usd"] = np.log1p(np.maximum(bal, 0.0)).astype(np.float32)
        if "txn_count_last_24h" in raw.columns and "hours_since_last_txn" in raw.columns:
            feats["ratio_txn_hrs"] = (
                feats["txn_count_last_24h"] / (np.maximum(feats["hours_since_last_txn"], 0.0) + 0.1)
            ).astype(np.float32)
        if "velocity_score" in raw.columns and "merchant_risk_score" in raw.columns:
            feats["prod_vel_risk"] = (feats["velocity_score"] * feats["merchant_risk_score"]).astype(np.float32)
            feats["sum_vel_risk"] = (feats["velocity_score"] + feats["merchant_risk_score"]).astype(np.float32)

        present_bools = [c for c in BOOL_COLUMNS if c in raw.columns]
        if present_bools:
            feats["risk_flag_sum"] = np.sum([feats[c] for c in present_bools], axis=0).astype(np.float32)

        if all(c in raw.columns for c in ("used_vpn", "ip_country_mismatch", "is_foreign_transaction")):
            key_cols["tri_geo_vpn"] = (
                raw["used_vpn"].astype(int).astype(str)
                + "_"
                + raw["ip_country_mismatch"].astype(int).astype(str)
                + "_"
                + raw["is_foreign_transaction"].astype(int).astype(str)
            ).reset_index(drop=True)

        # Pairwise keys + pairwise source logits
        for a, b in PAIR_COLUMNS:
            if a in raw.columns and b in raw.columns:
                aa = _str_keys(raw[a]).reset_index(drop=True)
                bb = _str_keys(raw[b]).reset_index(drop=True)
                pk = aa.str.len().astype(str) + ":" + aa + bb
                key_cols[f"pair_{a}_{b}"] = pk
                pmap = self.source_pair_maps_.get(f"{a}__{b}")
                if pmap is not None:
                    feats[f"src_pair_logit_{a}_{b}"] = pk.map(pmap).fillna(0.0).to_numpy(dtype=np.float32)

        # 24-column marginal source evidence
        for col, mp in self.source_maps_.items():
            k = _quantize_numeric(raw[col], col) if (col in FLOAT_COLUMNS or col in INT_COLUMNS) else _str_keys(raw[col])
            cnt = k.map(mp["count"]).fillna(0.0).to_numpy(dtype=np.float32)
            lg = k.map(mp["logit"]).fillna(0.0).to_numpy(dtype=np.float32)
            feats[f"src_logcnt_{col}"] = np.log1p(cnt).astype(np.float32)
            feats[f"src_logit_{col}"] = lg

        # Group aggregations
        for gcol, vcols in GROUP_AGGS:
            if gcol not in raw.columns or gcol not in self.group_stats_:
                continue
            gk = _str_keys(raw[gcol]).reset_index(drop=True)
            for vcol in vcols:
                if vcol not in self.group_stats_[gcol]:
                    continue
                mean_map, std_map, g_mean, g_std = self.group_stats_[gcol][vcol]
                mu = gk.map(mean_map).fillna(g_mean).to_numpy(dtype=np.float32)
                sd = gk.map(std_map).fillna(g_std).to_numpy(dtype=np.float32)
                v = feats[vcol]
                feats[f"grp_{gcol}_{vcol}_diff"] = (v - mu).astype(np.float32)
                feats[f"grp_{gcol}_{vcol}_z"] = ((v - mu) / np.maximum(sd, 1e-4)).astype(np.float32)

        df = pd.DataFrame(
            {k: (v if isinstance(v, pd.Categorical) else np.asarray(v)) for k, v in feats.items()}
        )
        return df, key_cols

    def fit_transform(self, X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        self.feature_names_in_ = list(X.columns)
        self.categories_ = {
            c: pd.Categorical(X[c]).categories.tolist()
            for c in X.columns
            if not pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])
        }
        self._fit_source_artifacts(self.feature_names_in_)

        self.group_stats_ = {}
        for gcol, vcols in GROUP_AGGS:
            if gcol not in X.columns:
                continue
            self.group_stats_[gcol] = {}
            gk = _str_keys(X[gcol]).reset_index(drop=True)
            for vcol in vcols:
                if vcol not in X.columns:
                    continue
                vals = pd.to_numeric(X[vcol], errors="coerce").reset_index(drop=True)
                grp = pd.DataFrame({"g": gk, "v": vals}).groupby("g", sort=False)["v"].agg(["mean", "std"])
                g_mean = float(vals.mean())
                g_std = float(vals.std()) if np.isfinite(vals.std()) and vals.std() > 0 else 1.0
                self.group_stats_[gcol][vcol] = (
                    grp["mean"].to_dict(),
                    grp["std"].fillna(g_std).to_dict(),
                    g_mean,
                    g_std,
                )

        frame, key_cols = self._extract_base(X)

        folds = np.empty(len(y), dtype=np.int8)
        cv = StratifiedKFold(n_splits=self.te_folds, shuffle=True, random_state=self.seed)
        for f, (_, va) in enumerate(cv.split(np.zeros(len(y)), y)):
            folds[va] = f

        self.te_maps_ = {}
        encoded = {}
        for name, keys in key_cols.items():
            te_l, te_h, freq, self.te_maps_[name] = dual_crossfit_te(keys, y, folds, self.te_low, self.te_high)
            encoded[f"te25_{name}"] = te_l
            encoded[f"te200_{name}"] = te_h
            encoded[f"freq_{name}"] = freq

        frame = pd.concat([frame, pd.DataFrame(encoded)], axis=1)
        self.model_feature_names_ = frame.columns.tolist()
        return frame

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        frame, key_cols = self._extract_base(X)
        encoded = {}
        for name, (est_l, est_h, cnt, prior) in self.te_maps_.items():
            vals = pd.Series(key_cols[name]).reset_index(drop=True)
            prior_logit = logit(np.clip(prior, 1e-6, 1.0 - 1e-6))
            pl = vals.map(est_l).fillna(prior).to_numpy(dtype=float)
            ph = vals.map(est_h).fillna(prior).to_numpy(dtype=float)
            encoded[f"te25_{name}"] = (logit(np.clip(pl, 1e-6, 1.0 - 1e-6)) - prior_logit).astype(np.float32)
            encoded[f"te200_{name}"] = (logit(np.clip(ph, 1e-6, 1.0 - 1e-6)) - prior_logit).astype(np.float32)
            encoded[f"freq_{name}"] = np.log1p(vals.map(cnt).fillna(0.0).to_numpy(dtype=float)).astype(np.float32)
        frame = pd.concat([frame, pd.DataFrame(encoded)], axis=1)
        return frame.loc[:, self.model_feature_names_]


class ResidualXGBClassifierV3(ClassifierMixin, BaseEstimator):
    """XGBoost hist trained directly on residual log-odds over prior_highres base_margin."""

    def __init__(
        self,
        rounds=1200,
        max_depth=3,
        min_child_weight=10.0,
        reg_lambda=35.0,
        reg_alpha=2.0,
        max_bin=1024,
        learning_rate=0.02,
        colsample_bytree=0.50,
        subsample=0.85,
        source_path=None,
        unsupervised_freq_maps=None,
        n_jobs=4,
        seed=20261205,
    ):
        self.rounds = rounds
        self.max_depth = max_depth
        self.min_child_weight = min_child_weight
        self.reg_lambda = reg_lambda
        self.reg_alpha = reg_alpha
        self.max_bin = max_bin
        self.learning_rate = learning_rate
        self.colsample_bytree = colsample_bytree
        self.subsample = subsample
        self.source_path = source_path
        self.unsupervised_freq_maps = unsupervised_freq_maps
        self.n_jobs = n_jobs
        self.seed = seed

    def fit(self, X, y, base_margin=None):
        y = np.asarray(y, dtype=np.int8)
        self.classes_ = np.array([0, 1])
        self.builder_ = ArtifactFeatureBuilderV3(
            source_path=self.source_path,
            unsupervised_freq_maps=self.unsupervised_freq_maps,
            seed=self.seed,
            n_jobs=self.n_jobs,
        )
        frame = self.builder_.fit_transform(X, y)
        dtrain = xgb.DMatrix(frame, label=y, enable_categorical=True)
        if base_margin is not None:
            dtrain.set_base_margin(np.asarray(base_margin, dtype=np.float32))
        params = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "tree_method": "hist",
            "max_depth": self.max_depth,
            "min_child_weight": self.min_child_weight,
            "reg_lambda": self.reg_lambda,
            "reg_alpha": self.reg_alpha,
            "max_bin": self.max_bin,
            "learning_rate": self.learning_rate,
            "colsample_bytree": self.colsample_bytree,
            "subsample": self.subsample,
            "nthread": self.n_jobs,
            "seed": self.seed,
            "verbosity": 0,
        }
        self.booster_ = xgb.train(params, dtrain, num_boost_round=self.rounds, verbose_eval=False)
        print(f"  ResXGBv3_d{self.max_depth}: {self.rounds}/{self.rounds} trees", flush=True)
        return self

    def predict_proba(self, X, base_margin=None):
        check_is_fitted(self, "booster_")
        frame = self.builder_.transform(X)
        dtest = xgb.DMatrix(frame, enable_categorical=True)
        if base_margin is not None:
            dtest.set_base_margin(np.asarray(base_margin, dtype=np.float32))
        p = np.asarray(self.booster_.predict(dtest), dtype=float)
        p = np.clip(p, 0.0, 1.0)
        return np.column_stack([1.0 - p, p])


class ArtifactXGBClassifierV3(ResidualXGBClassifierV3):
    """Standalone XGBoost hist on v3 features (no base_margin)."""

    def fit(self, X, y, base_margin=None):
        return super().fit(X, y, base_margin=None)

    def predict_proba(self, X, base_margin=None):
        return super().predict_proba(X, base_margin=None)


class ArtifactLGBMClassifierV3(ClassifierMixin, BaseEstimator):
    """LightGBM on v3 features (supports optional init_score residual mode)."""

    def __init__(
        self,
        rounds=2400,
        max_depth=2,
        num_leaves=4,
        min_data_in_leaf=320,
        lambda_l2=35.0,
        lambda_l1=1.5,
        max_bin=1023,
        learning_rate=0.025,
        feature_fraction=0.50,
        bagging_fraction=0.85,
        source_path=None,
        unsupervised_freq_maps=None,
        n_jobs=4,
        seed=20261205,
    ):
        self.rounds = rounds
        self.max_depth = max_depth
        self.num_leaves = num_leaves
        self.min_data_in_leaf = min_data_in_leaf
        self.lambda_l2 = lambda_l2
        self.lambda_l1 = lambda_l1
        self.max_bin = max_bin
        self.learning_rate = learning_rate
        self.feature_fraction = feature_fraction
        self.bagging_fraction = bagging_fraction
        self.source_path = source_path
        self.unsupervised_freq_maps = unsupervised_freq_maps
        self.n_jobs = n_jobs
        self.seed = seed

    def fit(self, X, y, base_margin=None):
        y = np.asarray(y, dtype=np.int8)
        self.classes_ = np.array([0, 1])
        self.builder_ = ArtifactFeatureBuilderV3(
            source_path=self.source_path,
            unsupervised_freq_maps=self.unsupervised_freq_maps,
            seed=self.seed,
            n_jobs=self.n_jobs,
        )
        frame = self.builder_.fit_transform(X, y)
        cat_cols = list(self.builder_.categories_.keys())
        ds = lgb.Dataset(
            frame,
            label=y,
            init_score=np.asarray(base_margin, dtype=np.float64) if base_margin is not None else None,
            categorical_feature=cat_cols,
            free_raw_data=True,
        )
        params = {
            "objective": "binary",
            "metric": "auc",
            "verbosity": -1,
            "learning_rate": self.learning_rate,
            "max_depth": self.max_depth,
            "num_leaves": self.num_leaves,
            "min_data_in_leaf": self.min_data_in_leaf,
            "lambda_l2": self.lambda_l2,
            "lambda_l1": self.lambda_l1,
            "max_bin": self.max_bin,
            "feature_fraction": self.feature_fraction,
            "bagging_fraction": self.bagging_fraction,
            "bagging_freq": 1,
            "num_threads": self.n_jobs,
            "force_col_wise": True,
            "deterministic": True,
            "seed": self.seed,
            "bagging_seed": self.seed,
            "feature_fraction_seed": self.seed,
            "data_random_seed": self.seed,
        }
        self.booster_ = lgb.train(params, ds, num_boost_round=self.rounds)
        print(f"  LGBv3_d{self.max_depth}: {self.rounds}/{self.rounds} trees", flush=True)
        return self

    def predict_proba(self, X, base_margin=None):
        check_is_fitted(self, "booster_")
        frame = self.builder_.transform(X)
        raw_margin = np.asarray(
            self.booster_.predict(frame, raw_score=True, num_threads=self.n_jobs, validate_features=True),
            dtype=np.float64,
        )
        if base_margin is not None:
            raw_margin = raw_margin + np.asarray(base_margin, dtype=np.float64)
        p = np.clip(expit(raw_margin), 0.0, 1.0)
        return np.column_stack([1.0 - p, p])
