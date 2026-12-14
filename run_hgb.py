"""Train 5-fold Stratified HistGradientBoostingClassifier and generate Kaggle submission."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def load_train_data(train_path: str) -> tuple[pd.DataFrame, pd.Series]:
    """Load preprocessed training data without feature scaling."""
    df = pd.read_csv(train_path)
    X = df.drop(columns=["is_fraud"])
    y = df["is_fraud"].astype(int)
    return X, y


def load_and_prepare_test(
    test_path: str,
    feature_columns: pd.Index,
) -> tuple[pd.Series, pd.DataFrame]:
    """Preprocess test.csv to match training feature columns."""
    test_df = pd.read_csv(test_path)
    test_ids = test_df["id"].copy()
    X_test = test_df.drop(columns=["id"])

    num_cols = X_test.select_dtypes(include="number").columns
    X_test[num_cols] = X_test[num_cols].fillna(X_test[num_cols].median())

    bool_cols = X_test.select_dtypes(include="bool").columns
    X_test[bool_cols] = X_test[bool_cols].fillna(False).astype(int)

    cat_cols = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
    X_test[cat_cols] = X_test[cat_cols].fillna("Unknown")
    X_test = pd.get_dummies(X_test, columns=cat_cols, dtype=int)

    X_test = X_test.reindex(columns=feature_columns, fill_value=0)
    return test_ids, X_test


def validate_submission(
    submission: pd.DataFrame,
    submission_path: str,
    sample_path: str,
) -> None:
    """Validate exported submission file against sample_submission.csv."""
    sample = pd.read_csv(sample_path)
    saved = pd.read_csv(submission_path)

    assert len(saved) == len(sample) == 299984, f"Unexpected row count: {len(saved)}"
    assert list(saved.columns) == list(sample.columns) == ["id", "is_fraud"], (
        f"Invalid columns: {list(saved.columns)}"
    )
    assert (saved["id"].values == sample["id"].values).all(), "ID mismatch with sample_submission.csv!"
    assert not saved.isna().any().any(), "NaN/null values detected!"
    assert np.isfinite(saved["is_fraud"].values).all(), "Inf values detected!"
    assert ((saved["is_fraud"] >= 0.0) & (saved["is_fraud"] <= 1.0)).all(), (
        "Predicted probabilities outside [0, 1]!"
    )
    assert saved["is_fraud"].nunique() > 2, "Expected continuous probabilities, not hard labels!"


def main() -> None:
    X, y = load_train_data("data_after_solve.csv")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(X))
    fold_aucs = []
    models = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]

        model = HistGradientBoostingClassifier(
            max_iter=500,
            learning_rate=0.05,
            max_leaf_nodes=63,
            min_samples_leaf=50,
            l2_regularization=1.0,
            class_weight="balanced",
            early_stopping=True,
            random_state=42,
        )
        model.fit(X_tr, y_tr)

        val_proba = model.predict_proba(X_va)[:, 1]
        oof_preds[val_idx] = val_proba

        fold_auc = roc_auc_score(y_va, val_proba)
        fold_aucs.append(fold_auc)
        models.append(model)
        print(f"Fold {fold} ROC AUC: {fold_auc:.5f} (n_iter_={model.n_iter_})")

    oof_auc = roc_auc_score(y, oof_preds)
    print(f"Mean Fold ROC AUC : {np.mean(fold_aucs):.5f}")
    print(f"OOF ROC AUC (5F)  : {oof_auc:.5f}")

    test_ids, X_test = load_and_prepare_test("test.csv", X.columns)
    test_preds = np.mean([m.predict_proba(X_test)[:, 1] for m in models], axis=0)

    submission_path = "submission_hgb.csv"
    submission = pd.DataFrame({"id": test_ids, "is_fraud": test_preds})
    submission.to_csv(submission_path, index=False, encoding="utf-8")

    validate_submission(submission, submission_path, "sample_submission.csv")

    print(f"Saved {submission_path} ({len(submission)} rows)")
    print(
        f"Predicted probabilities -> Min: {test_preds.min():.6f} | "
        f"Max: {test_preds.max():.6f} | Mean: {test_preds.mean():.6f}"
    )


if __name__ == "__main__":
    main()
