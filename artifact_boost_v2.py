"""Upgraded synthetic-artifact feature engineering and multi-family GBDT suite (v2).

Key upgrades over v1 (artifact_boost.py / ordered_value_boost.py):
1. Exact-value cross-fitted Target Encoding + frequency encoding on ALL 13 numeric
   columns (6 float + 7 integer columns that were previously excluded).
2. Full 24-column marginal evidence from original_data/credit_card_fraud_2026.csv
   (all 13 numeric, 5 categorical, 6 boolean columns).
3. Train-only group aggregations (mean/std/z-score of key risk & amount variables
   grouped by merchant_category, auth_method, channel, card_type) + domain ratios
   + expanded interaction pairs & 3-way risk flag tuple.
4. Stronger regularization & column subsampling (colsample_bytree=0.55, te_folds=5,
   te_smoothing=150) to prevent standalone TE overfitting.
5. Multi-family diversity: LightGBM (depth 2 & 3), XGBoost hist (depth 3), and
   CatBoost with max_ctr_complexity=2 unlocked on exact float+int categories.

Zero outer-validation label leakage: every statistic, group aggregation, and
cross-fitted target encoding is learned strictly inside fit(X, y).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import logit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.validation import check_is_fitted

MODEL_VERSION = "artifact_boost_v2_multifamily"

FLOAT_COLUMNS = (
    "amount_usd",
    "hours_since_last_txn",
    "distance_from_home_km",
    "account_balance_usd",
    "velocity_score",
    "merchant_risk_score",
)

INT_COLUMNS = (
    "card_age_months",
    "customer_age",
    "time_of_day_hour",
    "day_of_week",
    "txn_count_last_24h",
    "cvv_retry_count",
    "prior_disputes",
)

BOOL_COLUMNS = (
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
)

CATEGORICAL_COLUMNS = (
    "merchant_category",
    "card_type",
    "auth_method",
    "channel",
    "device_type",
)

PAIR_COLUMNS = (
    ("auth_method", "channel"),
    ("channel", "device_type"),
    ("merchant_category", "auth_method"),
    ("merchant_category", "channel"),
    ("card_type", "auth_method"),
    ("cvv_retry_count", "auth_method"),
    ("is_foreign_transaction", "ip_country_mismatch"),
    ("used_vpn", "ip_country_mismatch"),
    ("is_ai_generated_scam_attempt", "channel"),
    ("is_ai_generated_scam_attempt", "auth_method"),
    ("time_of_day_hour", "day_of_week"),
    ("txn_count_last_24h", "cvv_retry_count"),
)

GROUP_AGGS = (
    ("merchant_category", ("amount_usd", "velocity_score", "merchant_risk_score")),
    ("auth_method", ("amount_usd", "velocity_score")),
    ("channel", ("amount_usd", "hours_since_last_txn")),
    ("card_type", ("amount_usd", "account_balance_usd")),
)


def _str_keys(series: pd.Series) -> pd.Series:
    return ("v:" + series.astype("string")).fillna("missing:")


def _quantize_numeric(series: pd.Series, col: str) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(vals)
    if col in ("velocity_score", "merchant_risk_score"):
        scale = 10.0
    elif col in FLOAT_COLUMNS:
        scale = 100.0
    else:
        scale = 1.0
    q = np.rint(np.clip(np.where(finite, vals, 0.0), -1e12, 1e12) * scale).astype(np.int64)
    return pd.Series(np.where(finite, q, -999999999), dtype=np.int64)


def _te_mapping(keys: pd.Series, labels: np.ndarray, smoothing: float):
    prior = float(np.mean(labels))
    stats = (
        pd.DataFrame({"key": np.asarray(keys), "y": labels})
        .groupby("key", sort=False)
        .y.agg(["sum", "count"])
    )
    est = (stats["sum"] + smoothing * prior) / (stats["count"] + smoothing)
    return est, stats["count"], prior


def crossfit_te(keys: pd.Series, labels: np.ndarray, fold_id: np.ndarray, smoothing: float):
    labels = np.asarray(labels, dtype=float)
    keys = pd.Series(keys).reset_index(drop=True)
    enc = np.empty(len(labels), dtype=np.float32)
    freq = np.empty(len(labels), dtype=np.float32)
    for f in np.unique(fold_id):
        tr, va = fold_id != f, fold_id == f
        est, cnt, prior = _te_mapping(keys[tr], labels[tr], smoothing)
        p = keys[va].map(est).fillna(prior).to_numpy(dtype=float)
        enc[va] = logit(np.clip(p, 1e-6, 1.0 - 1e-6)) - logit(np.clip(prior, 1e-6, 1.0 - 1e-6))
        freq[va] = np.log1p(keys[va].map(cnt).fillna(0.0).to_numpy(dtype=float))
    est_full, cnt_full, prior_full = _te_mapping(keys, labels, smoothing)
    return enc, freq, (est_full, cnt_full, prior_full)


class ArtifactFeatureBuilderV2:
    """Leak-free feature engineering transformer for synthetic fraud detection."""

    def __init__(
        self,
        source_path: str | None = None,
        te_smoothing: float = 150.0,
        te_folds: int = 5,
        source_smoothing: float = 25.0,
        seed: int = 20261205,
    ):
        self.source_path = source_path
        self.te_smoothing = te_smoothing
        self.te_folds = te_folds
        self.source_smoothing = source_smoothing
        self.seed = seed

    def _fit_source_maps(self, feature_cols: list[str]):
        self.source_maps_ = {}
        self.source_prior_logit_ = 0.0
        if self.source_path is None:
            return
        path = Path(self.source_path)
        if not path.exists():
            return
        self.source_sha256_ = hashlib.sha256(path.read_bytes()).hexdigest()
        src = pd.read_csv(path)
        y_src = pd.to_numeric(src["is_fraud"], errors="coerce").to_numpy(dtype=float)
        prior = float(np.mean(y_src))
        self.source_prior_logit_ = float(logit(np.clip(prior, 1e-6, 1.0 - 1e-6)))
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

        # Digit & exact/rounded keys for float columns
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

        # Exact keys for all 7 integer columns (previously missing!)
        for col in INT_COLUMNS:
            if col in raw.columns:
                key_cols[f"exact_{col}"] = _quantize_numeric(raw[col], col)

        # Domain ratios & risk flag sums
        if "amount_usd" in raw.columns and "account_balance_usd" in raw.columns:
            amt = feats["amount_usd"]
            bal = feats["account_balance_usd"]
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

        # 3-way composite risk flag key
        if all(c in raw.columns for c in ("used_vpn", "ip_country_mismatch", "is_foreign_transaction")):
            key_cols["tri_geo_vpn"] = (
                raw["used_vpn"].astype(int).astype(str)
                + "_"
                + raw["ip_country_mismatch"].astype(int).astype(str)
                + "_"
                + raw["is_foreign_transaction"].astype(int).astype(str)
            ).reset_index(drop=True)

        # Pairwise interaction keys
        for a, b in PAIR_COLUMNS:
            if a in raw.columns and b in raw.columns:
                aa = _str_keys(raw[a]).reset_index(drop=True)
                bb = _str_keys(raw[b]).reset_index(drop=True)
                key_cols[f"pair_{a}_{b}"] = aa.str.len().astype(str) + ":" + aa + bb

        # Full 24-column source marginal evidence
        for col, mp in self.source_maps_.items():
            if col in FLOAT_COLUMNS or col in INT_COLUMNS:
                k = _quantize_numeric(raw[col], col)
            else:
                k = _str_keys(raw[col])
            cnt = k.map(mp["count"]).fillna(0.0).to_numpy(dtype=np.float32)
            lg = k.map(mp["logit"]).fillna(0.0).to_numpy(dtype=np.float32)
            feats[f"src_logcnt_{col}"] = np.log1p(cnt).astype(np.float32)
            feats[f"src_logit_{col}"] = lg

        # Group aggregations (applied from train-only fitted stats)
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
        self._fit_source_maps(self.feature_names_in_)

        # Fit train-only group aggregations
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

        # Cross-fitted Target Encoding (5 folds, zero leakage)
        folds = np.empty(len(y), dtype=np.int8)
        cv = StratifiedKFold(n_splits=self.te_folds, shuffle=True, random_state=self.seed)
        for f, (_, va) in enumerate(cv.split(np.zeros(len(y)), y)):
            folds[va] = f

        self.te_maps_ = {}
        encoded = {}
        for name, keys in key_cols.items():
            te, freq, self.te_maps_[name] = crossfit_te(keys, y, folds, self.te_smoothing)
            encoded[f"te_{name}"] = te
            encoded[f"freq_{name}"] = freq

        frame = pd.concat([frame, pd.DataFrame(encoded)], axis=1)
        self.model_feature_names_ = frame.columns.tolist()
        return frame

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        frame, key_cols = self._extract_base(X)
        encoded = {}
        for name, (est, cnt, prior) in self.te_maps_.items():
            vals = pd.Series(key_cols[name]).reset_index(drop=True)
            p = vals.map(est).fillna(prior).to_numpy(dtype=float)
            encoded[f"te_{name}"] = (
                logit(np.clip(p, 1e-6, 1.0 - 1e-6)) - logit(np.clip(prior, 1e-6, 1.0 - 1e-6))
            ).astype(np.float32)
            encoded[f"freq_{name}"] = np.log1p(vals.map(cnt).fillna(0.0).to_numpy(dtype=float)).astype(np.float32)
        frame = pd.concat([frame, pd.DataFrame(encoded)], axis=1)
        return frame.loc[:, self.model_feature_names_]


class _LGBProgress:
    order = 50
    before_iteration = False

    def __init__(self, tag="LGBv2"):
        self.tag = tag

    def __call__(self, env):
        c = env.iteration - env.begin_iteration + 1
        t = env.end_iteration - env.begin_iteration
        if c % 500 == 0 or c == t:
            print(f"  {self.tag}: {c}/{t} trees", flush=True)


class ArtifactLGBMClassifierV2(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        rounds=2400,
        max_depth=3,
        num_leaves=7,
        min_data_in_leaf=350,
        lambda_l2=40.0,
        lambda_l1=2.0,
        max_bin=1023,
        learning_rate=0.025,
        feature_fraction=0.55,
        bagging_fraction=0.85,
        te_smoothing=150.0,
        te_folds=5,
        source_path=None,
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
        self.te_smoothing = te_smoothing
        self.te_folds = te_folds
        self.source_path = source_path
        self.n_jobs = n_jobs
        self.seed = seed

    def fit(self, X, y):
        y = np.asarray(y, dtype=np.int8)
        self.classes_ = np.array([0, 1])
        self.builder_ = ArtifactFeatureBuilderV2(
            source_path=self.source_path,
            te_smoothing=self.te_smoothing,
            te_folds=self.te_folds,
            seed=self.seed,
        )
        frame = self.builder_.fit_transform(X, y)
        cat_cols = list(self.builder_.categories_.keys())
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
        ds = lgb.Dataset(frame, label=y, categorical_feature=cat_cols, free_raw_data=True)
        self.booster_ = lgb.train(
            params, ds, num_boost_round=self.rounds, callbacks=[_LGBProgress(f"LGBv2_d{self.max_depth}")]
        )
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "booster_")
        frame = self.builder_.transform(X)
        p = np.asarray(self.booster_.predict(frame, num_threads=self.n_jobs, validate_features=True), dtype=float)
        p = np.clip(p, 0.0, 1.0)
        return np.column_stack([1.0 - p, p])


class ArtifactXGBClassifierV2(ClassifierMixin, BaseEstimator):
    def __init__(
        self,
        rounds=2000,
        max_depth=3,
        min_child_weight=8.0,
        reg_lambda=25.0,
        reg_alpha=1.0,
        max_bin=1024,
        learning_rate=0.025,
        colsample_bytree=0.55,
        subsample=0.85,
        te_smoothing=150.0,
        te_folds=5,
        source_path=None,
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
        self.te_smoothing = te_smoothing
        self.te_folds = te_folds
        self.source_path = source_path
        self.n_jobs = n_jobs
        self.seed = seed

    def fit(self, X, y):
        y = np.asarray(y, dtype=np.int8)
        self.classes_ = np.array([0, 1])
        self.builder_ = ArtifactFeatureBuilderV2(
            source_path=self.source_path,
            te_smoothing=self.te_smoothing,
            te_folds=self.te_folds,
            seed=self.seed,
        )
        frame = self.builder_.fit_transform(X, y)
        dtrain = xgb.DMatrix(frame, label=y, enable_categorical=True)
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
        print(f"  XGBv2_d{self.max_depth}: {self.rounds}/{self.rounds} trees", flush=True)
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "booster_")
        frame = self.builder_.transform(X)
        dtest = xgb.DMatrix(frame, enable_categorical=True)
        p = np.asarray(self.booster_.predict(dtest), dtype=float)
        p = np.clip(p, 0.0, 1.0)
        return np.column_stack([1.0 - p, p])


class ArtifactCatBoostClassifierV2(ClassifierMixin, BaseEstimator):
    """CatBoost with max_ctr_complexity=2 unlocked on ALL float+int exact categories."""

    def __init__(
        self,
        rounds=1800,
        depth=5,
        learning_rate=0.04,
        l2_leaf_reg=20.0,
        border_count=254,
        max_ctr_complexity=2,
        subsample=0.85,
        n_jobs=4,
        seed=20261205,
    ):
        self.rounds = rounds
        self.depth = depth
        self.learning_rate = learning_rate
        self.l2_leaf_reg = l2_leaf_reg
        self.border_count = border_count
        self.max_ctr_complexity = max_ctr_complexity
        self.subsample = subsample
        self.n_jobs = n_jobs
        self.seed = seed

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        cols = {}
        for col in self.feature_names_in_:
            s = X[col]
            if col in self.orig_cat_cols_:
                cols[col] = _str_keys(s).to_numpy(dtype=str)
            else:
                cols[col] = (
                    pd.to_numeric(s, errors="coerce")
                    .replace([np.inf, -np.inf], np.nan)
                    .to_numpy(dtype=np.float32)
                )
        for col in self.exact_cols_:
            q = _quantize_numeric(X[col], col)
            cols[f"exact_cat__{col}"] = ("e:" + q.astype("string")).to_numpy(dtype=str)
        # Domain ratio & risk flag sum
        if "amount_usd" in cols and "account_balance_usd" in cols:
            cols["ratio_amt_bal"] = (cols["amount_usd"] / (np.maximum(cols["account_balance_usd"], 0.0) + 1.0)).astype(
                np.float32
            )
        present_bools = [c for c in BOOL_COLUMNS if c in cols]
        if present_bools:
            cols["risk_flag_sum"] = np.sum([cols[c] for c in present_bools], axis=0).astype(np.float32)
        return pd.DataFrame(cols)

    def fit(self, X, y):
        from catboost import CatBoostClassifier

        y = np.asarray(y, dtype=np.int8)
        self.classes_ = np.array([0, 1])
        self.feature_names_in_ = list(X.columns)
        self.orig_cat_cols_ = [
            c
            for c in X.columns
            if not pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])
        ]
        self.exact_cols_ = [c for c in (FLOAT_COLUMNS + INT_COLUMNS) if c in X.columns]
        self.cat_features_ = self.orig_cat_cols_ + [f"exact_cat__{c}" for c in self.exact_cols_]

        frame = self._prepare(X)
        self.model_ = CatBoostClassifier(
            iterations=self.rounds,
            depth=self.depth,
            learning_rate=self.learning_rate,
            l2_leaf_reg=self.l2_leaf_reg,
            loss_function="Logloss",
            eval_metric="AUC",
            border_count=self.border_count,
            max_ctr_complexity=self.max_ctr_complexity,
            one_hot_max_size=4,
            bootstrap_type="Bernoulli",
            subsample=self.subsample,
            thread_count=self.n_jobs,
            random_seed=self.seed,
            boosting_type="Plain",
            allow_writing_files=False,
            verbose=450,
            task_type="CPU",
            use_best_model=False,
        )
        self.model_.fit(frame, y, cat_features=self.cat_features_)
        return self

    def predict_proba(self, X):
        check_is_fitted(self, "model_")
        frame = self._prepare(X)
        p = np.asarray(self.model_.predict_proba(frame, thread_count=self.n_jobs), dtype=float)
        return np.clip(p, 0.0, 1.0)
