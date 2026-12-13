"""Artifact Boost v4 feature builder for the Kaggle fraud data."""
from __future__ import annotations

import numpy as np
import pandas as pd

from artifact_boost_v2 import BOOL_COLUMNS, FLOAT_COLUMNS, _quantize_numeric, _str_keys
from artifact_boost_v3 import ArtifactFeatureBuilderV3


def _velocity_basis(raw: pd.DataFrame) -> np.ndarray:
    count = raw["txn_count_last_24h"].to_numpy(dtype=float)
    hours = raw["hours_since_last_txn"].to_numpy(dtype=float)
    recency = 1.0 / (1.0 + np.maximum(hours, 0.0))
    return np.column_stack((np.ones(len(raw)), count, recency, recency**2))


class ArtifactFeatureBuilderV4(ArtifactFeatureBuilderV3):
    """Add local density, conditional risk, and cross-fitted interaction evidence."""

    def fit_transform(self, X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        self.density_counts_ = {}
        for col in FLOAT_COLUMNS:
            counts = _quantize_numeric(X[col], col).value_counts(sort=False).sort_index()
            self.density_counts_[col] = (
                counts.index.to_numpy(), np.r_[0, counts.to_numpy().cumsum()]
            )

        velocity = X["velocity_score"].to_numpy(dtype=float)
        basis = _velocity_basis(X)
        usable = np.isfinite(basis).all(axis=1) & np.isfinite(velocity) & (velocity > 0)
        self.velocity_coefficients_ = np.linalg.lstsq(basis[usable], velocity[usable], rcond=None)[0]

        self.typical_log_amount_ = (
            np.log1p(X["amount_usd"].clip(lower=0))
            .groupby(_str_keys(X["merchant_category"]), observed=True)
            .median()
        )
        return super().fit_transform(X, y)

    def _extract_base(self, X: pd.DataFrame):
        frame, keys = super()._extract_base(X)
        extra = {}
        for col, (values, cumulative) in self.density_counts_.items():
            q = _quantize_numeric(X[col], col).to_numpy()
            # Compare the exact count with nearby bins at the original recording precision.
            at = np.searchsorted(values, q)
            exact = cumulative[np.searchsorted(values, q, side="right")] - cumulative[at]
            radius = 5 if col in ("velocity_score", "merchant_risk_score") else 10
            lo = np.searchsorted(values, q - radius)
            hi = np.searchsorted(values, q + radius, side="right")
            neighbours = cumulative[hi] - cumulative[lo] - exact
            extra[f"v4_density_{col}"] = np.log1p(neighbours / (2 * radius))
            extra[f"v4_excess_{col}"] = np.log1p(exact) - extra[f"v4_density_{col}"]

        expected_velocity = _velocity_basis(X) @ self.velocity_coefficients_
        extra["v4_velocity_residual"] = frame["velocity_score"].to_numpy() - expected_velocity
        # Give category-adjusted merchant risk more exposure during column subsampling.
        extra["v4_risk_residual"] = frame["grp_merchant_category_merchant_risk_score_diff"]
        usual_amount = _str_keys(X["merchant_category"]).map(self.typical_log_amount_)
        extra["v4_relative_amount"] = frame["log_amt_usd"].to_numpy() - usual_amount.to_numpy()
        extra["v4_amount_per_txn"] = frame["amount_usd"] / (1.0 + frame["txn_count_last_24h"])
        extra["v4_age_at_card_open"] = frame["customer_age"] - frame["card_age_months"] / 12.0

        bitmask = sum((1 << i) * frame[col] for i, col in enumerate(BOOL_COLUMNS))
        keys["v4_risk_flags"] = bitmask.fillna(-1).astype(np.int16)
        keys["v4_auth_cvv_flags"] = (
            _str_keys(X["auth_method"]).reset_index(drop=True)
            + "|" + frame["cvv_retry_count"].astype(str)
            + "|" + keys["v4_risk_flags"].astype(str)
        )
        return pd.concat([frame, pd.DataFrame(extra, dtype=np.float32)], axis=1), keys
