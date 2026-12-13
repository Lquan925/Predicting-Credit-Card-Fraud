"""Logistic prior and shallow residual trees for synthetic fraud rankings."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, SplineTransformer, StandardScaler

from artifact_boost_v2 import FLOAT_COLUMNS, _quantize_numeric
from artifact_boost_v4_tuning import TuningFeatures, source_evidence

SOURCE_PAIRS = (
    ("velocity_score", "merchant_risk_score"),
    ("velocity_score", "hours_since_last_txn"),
    ("velocity_score", "txn_count_last_24h"),
    ("merchant_risk_score", "amount_usd"),
    ("merchant_category", "merchant_risk_score"),
    ("merchant_category", "amount_usd"),
    ("distance_from_home_km", "hours_since_last_txn"),
    ("amount_usd", "account_balance_usd"),
)


class ResidualFeatures(TuningFeatures):
    """Add digits and label-free evidence of repeated keys and source pairs."""

    def __init__(self, frame, source=None, threads=4):
        super().__init__(frame)
        for col in FLOAT_COLUMNS:
            exact = np.abs(_quantize_numeric(frame[col], col).to_numpy())
            scale = 10 if col in ("velocity_score", "merchant_risk_score") else 100
            length = np.floor(np.log10(np.maximum(exact, 1))).astype(np.int8)
            self._add_key(f"integer_{col}", exact // scale)
            self._add_key(f"leading_{col}", exact // (10 ** np.maximum(length.astype(np.int64) - 1, 0)))
            self._add_key(f"length_{col}", length)

        counts = {}
        for key, codes in self.keys.items():
            count = np.bincount(codes, minlength=self.widths[key])
            counts[f"count_{key}"] = np.log1p(count[codes]).astype(np.float32)
        self.base = pd.concat([self.base, pd.DataFrame(counts)], axis=1)
        self.smoothing_by_key = {
            name: (5, 30, 150) if name.startswith("exact_") else (15, 100)
            for name in self.keys
        }
        if source is None:
            self.source = None
        else:
            original = source_evidence(frame, source, threads)
            pair_counts = self._source_pair_counts(frame, source)
            self.source = pd.concat([original, pair_counts], axis=1)

    @staticmethod
    def _source_pair_counts(frame, source):
        columns = sorted({column for pair in SOURCE_PAIRS for column in pair})
        original = pd.read_csv(source, usecols=columns).astype(frame[columns].dtypes.to_dict())
        n = len(frame)
        codes = {}
        for col in columns:
            combined = pd.concat([frame[col], original[col]], ignore_index=True)
            if col in FLOAT_COLUMNS:
                combined = _quantize_numeric(combined, col)
            codes[col] = pd.factorize(combined, use_na_sentinel=False)[0]
        counts = {}
        for left, right in SOURCE_PAIRS:
            pair = codes[left] * (codes[right].max() + 1) + codes[right]
            original_counts = pd.Series(pair[n:]).value_counts(sort=False)
            count = pd.Series(pair[:n]).map(original_counts).fillna(0).to_numpy(np.float32)
            counts[f"source_pair_{left}_{right}"] = np.log1p(count)
        return pd.DataFrame(counts)

    def for_split(self, fit, score, labels, seed):
        return self.transform_fold(
            fit, score, labels, seed=seed, extra=self.source, smoothing_by_key=self.smoothing_by_key,
        )


def fit_prior(train, labels, evaluation, *, regularization=0.015):
    """Estimate additive effects from smoothed encodings and smooth numeric terms."""
    categoricals = list(train.select_dtypes(include="category").columns)
    categorical = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32)
    categorical.fit(train[categoricals])
    numerics = [c for c in train if c not in categoricals and not c.startswith("count_pair_")]
    smooth_cols = [*FLOAT_COLUMNS, "customer_age", "velocity_residual"]

    # Fit all feature transforms only on the training side of this split.
    batch_size = 50_000
    scaler = StandardScaler()
    for start in range(0, len(train), batch_size):
        scaler.partial_fit(train.iloc[start:start + batch_size][numerics])
    quantile = QuantileTransformer(n_quantiles=256, random_state=42)
    quantile.fit(train[smooth_cols])
    spline = SplineTransformer(n_knots=9, degree=3, include_bias=False)
    spline.fit(quantile.transform(train[smooth_cols]))

    def design(frame):
        values = scaler.transform(frame[numerics]).astype(np.float32, copy=False)
        np.clip(values, -10, 10, out=values)
        categories = categorical.transform(frame[categoricals])
        smooth = spline.transform(quantile.transform(frame[smooth_cols])).astype(np.float32, copy=False)
        return np.ascontiguousarray(np.concatenate([values, categories, smooth], axis=1))

    width = len(numerics) + sum(len(c) for c in categorical.categories_) + spline.n_features_out_
    fit_matrix = np.empty((len(train), width), dtype=np.float32)
    for start in range(0, len(train), batch_size):
        end = min(start + batch_size, len(train))
        fit_matrix[start:end] = design(train.iloc[start:end])
    model = LogisticRegression(C=regularization, max_iter=200, tol=1e-4)
    model.fit(fit_matrix, labels)
    train_margin = model.decision_function(fit_matrix)
    del fit_matrix
    score_margin = np.empty(len(evaluation), dtype=np.float64)
    for start in range(0, len(evaluation), batch_size):
        end = min(start + batch_size, len(evaluation))
        score_margin[start:end] = model.decision_function(design(evaluation.iloc[start:end]))
    return train_margin, score_margin


def fit_residual(train, labels, evaluation, margins, *, family, rounds, threads, device, seed):
    """Fit corrections to the prior and return complete margins at each checkpoint."""
    train_margin, evaluation_margin = margins
    if family == "lgb":
        dataset = lgb.Dataset(train, label=labels, init_score=train_margin)
        model = lgb.train(
            {
                "objective": "binary", "learning_rate": 0.025, "num_leaves": 4, "max_depth": 2,
                "min_data_in_leaf": 350, "max_bin": 511, "lambda_l2": 20.0, "lambda_l1": 0.6,
                "feature_fraction": 0.5, "bagging_fraction": 0.9, "bagging_freq": 1,
                "num_threads": threads, "seed": seed, "deterministic": True,
                "force_col_wise": True, "verbosity": -1,
            },
            dataset, num_boost_round=max(rounds),
        )
        return {
            n: evaluation_margin + model.predict(evaluation, raw_score=True, num_iteration=n, num_threads=threads)
            for n in rounds
        }

    bins = 511
    fit = xgb.QuantileDMatrix(
        train, label=labels, base_margin=train_margin, max_bin=bins, enable_categorical=True, nthread=threads,
    )
    score = xgb.QuantileDMatrix(
        evaluation, ref=fit, base_margin=evaluation_margin, max_bin=bins, enable_categorical=True, nthread=threads,
    )
    model = xgb.train(
        {
            "objective": "binary:logistic", "tree_method": "hist", "device": device,
            "max_depth": 2, "max_bin": bins, "eta": 0.025, "reg_lambda": 20, "reg_alpha": 0.6,
            "min_child_weight": 6, "colsample_bytree": 0.55, "subsample": 0.9,
            "seed": seed, "nthread": threads,
        },
        fit, num_boost_round=max(rounds),
    )
    return {n: model.predict(score, output_margin=True, iteration_range=(0, n)) for n in rounds}
