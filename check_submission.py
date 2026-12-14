"""Validate submission_logistic.csv against Kaggle S6E11 sample_submission.csv."""

import numpy as np
import pandas as pd


def validate_submission(
    submission_path: str = "submission_logistic.csv",
    sample_path: str = "sample_submission.csv",
) -> None:
    """Verify formatting, schema, ID alignment, and probability bounds."""
    sample = pd.read_csv(sample_path)
    sub = pd.read_csv(submission_path)

    with open(submission_path, "rb") as f:
        raw_bytes = f.read(3)
    assert raw_bytes != b"\xef\xbb\xbf", "UTF-8 BOM detected; expected plain UTF-8."

    with open(submission_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    assert len(lines) == 299985, f"Expected 299985 lines (incl. header), got {len(lines)}"
    assert all(line.strip() != "" for line in lines), "Blank line detected!"
    assert lines[0].rstrip("\r\n") == "id,is_fraud", f"Invalid header: {lines[0]!r}"
    assert all("," in line for line in lines), "Comma delimiter missing!"

    assert list(sub.columns) == list(sample.columns) == ["id", "is_fraud"], (
        f"Column mismatch: {list(sub.columns)} vs {list(sample.columns)}"
    )
    assert len(sub) == len(sample) == 299984, f"Row count mismatch: {len(sub)}"
    assert (sub["id"].values == sample["id"].values).all(), "ID order/values mismatch!"

    assert pd.api.types.is_integer_dtype(sub["id"]), f"id dtype is {sub['id'].dtype}"
    assert pd.api.types.is_float_dtype(sub["is_fraud"]), (
        f"is_fraud must be float, got {sub['is_fraud'].dtype}"
    )
    assert not sub.isna().any().any(), "NaN/null values detected!"
    assert np.isfinite(sub["is_fraud"].values).all(), "Inf values detected!"
    assert ((sub["is_fraud"] >= 0.0) & (sub["is_fraud"] <= 1.0)).all(), (
        "Probabilities outside [0, 1]!"
    )
    assert sub["is_fraud"].nunique() > 2, "Only binary 0/1 labels detected!"

    print("ALL ASSERTIONS PASSED!")
    print(f"Total lines (with header): {len(lines)}")
    print(f"Data shape: {sub.shape}")
    print(f"Columns: {list(sub.columns)}")
    print("\nFirst 5 rows:")
    print(sub.head().to_string(index=False))
    print(
        f"\nis_fraud stats -> min: {sub['is_fraud'].min():.6f} | "
        f"max: {sub['is_fraud'].max():.6f} | mean: {sub['is_fraud'].mean():.6f}"
    )


if __name__ == "__main__":
    validate_submission()
