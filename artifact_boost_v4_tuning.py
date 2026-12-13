"""Fast cross-fitted features and shallow boosting candidates for Artifact Boost v4."""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import logit
from sklearn.model_selection import StratifiedKFold

from artifact_boost_v2 import BOOL_COLUMNS, FLOAT_COLUMNS, PAIR_COLUMNS, _quantize_numeric
from artifact_boost_v4 import _velocity_basis


def _safe_logit(p):
    return logit(np.clip(p, 1e-7, 1 - 1e-7))


def _key_codes(values):
    return pd.factorize(values, sort=False, use_na_sentinel=False)[0].astype(np.int32)


class TuningFeatures:
    """Precompute label-free keys. Generate every supervised statistic inside fit rows."""

    def __init__(self, frame):
        raw = {col: _key_codes(frame[col]) for col in frame}
        self.keys = {f"exact_{col}": codes for col, codes in raw.items()}
        self.widths = {name: int(codes.max()) + 1 for name, codes in self.keys.items()}
        features = {
            col: frame[col].to_numpy(dtype=np.float32) if pd.api.types.is_numeric_dtype(frame[col])
            else pd.Categorical(raw[col])
            for col in frame
        }
        coarse = {}
        for col in FLOAT_COLUMNS:
            quantized = _quantize_numeric(frame[col], col).to_numpy()
            scale = 10 if col in ("velocity_score", "merchant_risk_score") else 100
            for suffix, digits in (
                ("fraction", quantized % scale),
                ("last", quantized % 10),
                ("unit", quantized // scale % 10),
                ("unit_fraction", quantized % (10 * scale)),
            ):
                self._add_key(f"{suffix}_{col}", digits)
            self._add_key(f"coarse_{col}", quantized // (2 * scale))
            coarse[col] = self.keys[f"coarse_{col}"]
            values, inverse, counts = np.unique(quantized, return_inverse=True, return_counts=True)
            cumulative = np.r_[0, counts.cumsum()]
            radius = scale // 4 or 1
            lo = np.searchsorted(values, values - radius)
            hi = np.searchsorted(values, values + radius, side="right")
            density = (cumulative[hi] - cumulative[lo] - counts) / (2 * radius)
            features[f"density_{col}"] = np.log1p(density[inverse]).astype(np.float32)
            features[f"spike_{col}"] = np.log1p(counts[inverse]).astype(np.float32) - features[f"density_{col}"]

        bits = sum((1 << i) * frame[col].to_numpy(dtype=np.int32) for i, col in enumerate(BOOL_COLUMNS))
        self._add_key("risk_flags", bits)
        for a, b in PAIR_COLUMNS:
            self._add_pair(f"pair_{a}_{b}", raw[a], raw[b])
        for a, b in (
            ("merchant_category", "merchant_risk_score"),
            ("txn_count_last_24h", "velocity_score"),
            ("auth_method", "merchant_risk_score"),
        ):
            self._add_pair(f"context_{a}_{b}", raw[a], coarse[b])
        self._add_pair("risk_flags_auth", self.keys["risk_flags"], raw["auth_method"])
        self._add_pair("risk_flags_cvv", self.keys["risk_flags"], raw["cvv_retry_count"])
        self.base = pd.DataFrame(features)
        self.velocity_basis = _velocity_basis(frame).astype(np.float32)

    def _add_key(self, name, values):
        codes = _key_codes(values)
        self.keys[name] = codes
        self.widths[name] = int(codes.max()) + 1

    def _add_pair(self, name, left, right):
        self._add_key(name, left.astype(np.int64) * (int(right.max()) + 1) + right)

    def transform_fold(self, fit, score, y, seed=42, extra=None, smoothing_by_key=None):
        y_fit = y[fit]
        y_sum = y_fit.sum()
        prior = y_fit.mean()
        inner = [fold for _, fold in StratifiedKFold(5, shuffle=True, random_state=seed).split(fit, y_fit)]
        fit_features = {}
        score_features = {}
        velocity = self.base["velocity_score"].to_numpy()
        valid = velocity[fit] > 0
        coef = np.linalg.lstsq(self.velocity_basis[fit[valid]], velocity[fit[valid]], rcond=None)[0]
        fit_features["velocity_residual"] = velocity[fit] - self.velocity_basis[fit] @ coef
        score_features["velocity_residual"] = velocity[score] - self.velocity_basis[score] @ coef

        for name, codes in self.keys.items():
            width = self.widths[name]
            key_fit, key_score = codes[fit], codes[score]
            counts = np.bincount(key_fit, minlength=width)
            positives = np.bincount(key_fit, weights=y_fit, minlength=width)
            if smoothing_by_key is None:
                smoothings = (30, 150) if name.startswith("exact_") else (80,)
            else:
                smoothings = smoothing_by_key[name]
            encoded = np.empty((len(fit), len(smoothings)), dtype=np.float32)
            for fold in inner:
                held_key, held_y = key_fit[fold], y_fit[fold]
                n = (counts - np.bincount(held_key, minlength=width))[held_key]
                p = (positives - np.bincount(held_key, weights=held_y, minlength=width))[held_key]
                inner_prior = (y_sum - held_y.sum()) / (len(fit) - len(fold))
                for j, smoothing in enumerate(smoothings):
                    encoded[fold, j] = _safe_logit((p + smoothing * inner_prior) / (n + smoothing)) - _safe_logit(inner_prior)
            for j, smoothing in enumerate(smoothings):
                col = f"te{smoothing}_{name}"
                fit_features[col] = encoded[:, j]
                p = (positives[key_score] + smoothing * prior) / (counts[key_score] + smoothing)
                score_features[col] = (_safe_logit(p) - _safe_logit(prior)).astype(np.float32)

        fit_parts = [self.base.iloc[fit].reset_index(drop=True), pd.DataFrame(fit_features)]
        score_parts = [self.base.iloc[score].reset_index(drop=True), pd.DataFrame(score_features)]
        if extra is not None:
            fit_parts.append(extra.iloc[fit].reset_index(drop=True))
            score_parts.append(extra.iloc[score].reset_index(drop=True))
        return pd.concat(fit_parts, axis=1), pd.concat(score_parts, axis=1)


def train_shallow(train, labels, score, *, depth, rounds, threads, seed=42, weight=1.0):
    """Train once and return the requested boosting checkpoints as raw margins."""
    setup = {
        "objective": "binary",
        "learning_rate": 0.035,
        "num_leaves": 2**depth,
        "max_depth": depth,
        "min_data_in_leaf": 260,
        "lambda_l2": 25.0,
        "lambda_l1": 1.0,
        "max_bin": 767,
        "feature_fraction": 0.65,
        "bagging_fraction": 0.9,
        "bagging_freq": 1,
        "scale_pos_weight": weight,
        "force_col_wise": True,
        "deterministic": True,
        "num_threads": threads,
        "verbosity": -1,
        "seed": seed,
    }
    dataset = lgb.Dataset(train, label=labels)
    model = lgb.train(setup, dataset, num_boost_round=max(rounds))
    return {
        n: model.predict(score, num_iteration=n, raw_score=True, num_threads=threads)
        for n in rounds
    }


def train_xgb(train, labels, score, *, depth, rounds, threads, device, seed=42, weight=1.0):
    bins = 512
    data = xgb.QuantileDMatrix(train, label=labels, enable_categorical=True, max_bin=bins, nthread=threads)
    evaluation = xgb.QuantileDMatrix(score, ref=data, enable_categorical=True, max_bin=bins, nthread=threads)
    booster = xgb.train(
        {
            "objective": "binary:logistic", "tree_method": "hist", "device": device,
            "max_bin": bins, "max_depth": depth, "min_child_weight": 8,
            "eta": 0.04, "reg_lambda": 25, "reg_alpha": 1,
            "subsample": 0.9, "colsample_bytree": 0.65, "scale_pos_weight": weight,
            "seed": seed, "nthread": threads,
        }, data, num_boost_round=max(rounds),
    )
    return {n: booster.predict(evaluation, output_margin=True, iteration_range=(0, n)) for n in rounds}


def source_evidence(frame, path, threads):
    """Build independent evidence from the public source dataset used by v2/v3."""
    source = pd.read_csv(path, usecols=[*frame.columns, "is_fraud"])
    label = source.pop("is_fraud")
    source = source.loc[:, frame.columns].astype(frame.dtypes.to_dict())
    # A full-row match must never import a competition label into an evaluation fold.
    hashes = pd.util.hash_pandas_object(frame, index=False)
    keep = ~pd.util.hash_pandas_object(source, index=False).isin(hashes)
    source = source.loc[keep].reset_index(drop=True)
    y = label.loc[keep].to_numpy(dtype=np.int8)
    if len(np.unique(y)) != 2:
        raise ValueError("The external source needs both classes after overlap removal")
    print(f"Original source: {len(y):,} independent rows; removed {(~keep).sum():,} full-row matches", flush=True)
    prior = y.mean()
    columns = {}
    for col in source:
        if col in FLOAT_COLUMNS:
            source_key = _quantize_numeric(source[col], col)
            frame_key = _quantize_numeric(frame[col], col)
        else:
            source_key, frame_key = source[col], frame[col]
        grouped = pd.Series(y).groupby(source_key).agg(["sum", "size"])
        count = frame_key.map(grouped["size"]).fillna(0).to_numpy(dtype=np.float32)
        positives = frame_key.map(grouped["sum"]).fillna(0).to_numpy(dtype=np.float32)
        columns[f"source_freq_{col}"] = np.log1p(count)
        columns[f"source_evidence_{col}"] = (_safe_logit((positives + 20 * prior) / (count + 20)) - _safe_logit(prior)).astype(np.float32)

    categoricals = frame.select_dtypes(exclude="number").columns.tolist()
    source_input = source.copy()
    score_input = frame.copy()
    for col in categoricals:
        source_input[col] = source_input[col].astype("category")
        score_input[col] = pd.Categorical(score_input[col], categories=source_input[col].cat.categories)
    scores = train_shallow(source_input, y, score_input, depth=2, rounds=[450], threads=threads)
    columns["source_joint_margin"] = scores[450].astype(np.float32)
    return pd.DataFrame(columns)
