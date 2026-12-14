"""Train 5-fold Stratified Logistic Regression and generate Kaggle submission."""

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


def load_and_prepare_train(
    train_path: str, scaler_path: str
) -> tuple[pd.DataFrame, pd.Series, object, list[str]]:
    """Load preprocessed training data and ensure numeric columns are scaled."""
    df = pd.read_csv(train_path)
    X = df.drop(columns=["is_fraud"])
    y = df["is_fraud"].astype(int)

    scaler = joblib.load(scaler_path)
    scale_cols = list(scaler.feature_names_in_)

    if (X[scale_cols].median().abs() > 0.1).any():
        X[scale_cols] = scaler.transform(X[scale_cols])

    return X, y, scaler, scale_cols


def load_and_prepare_test(
    test_path: str,
    feature_columns: pd.Index,
    scaler: object,
    scale_cols: list[str],
) -> tuple[pd.Series, pd.DataFrame]:
    """Preprocess test.csv to match training feature columns and scaling."""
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
    X_test[scale_cols] = scaler.transform(X_test[scale_cols])

    return test_ids, X_test


def main() -> None:
    X, y, scaler, scale_cols = load_and_prepare_train(
        "data_after_solve.csv", "robust_scaler.pkl"
    )

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(X))
    fold_aucs = []
    models = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y), 1):
        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]

        model = LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42
        )
        model.fit(X_tr, y_tr)

        val_proba = model.predict_proba(X_va)[:, 1]
        oof_preds[val_idx] = val_proba

        fold_auc = roc_auc_score(y_va, val_proba)
        fold_aucs.append(fold_auc)
        models.append(model)
        print(f"Fold {fold} ROC AUC: {fold_auc:.5f}")

    oof_auc = roc_auc_score(y, oof_preds)
    print(f"Mean Fold ROC AUC : {np.mean(fold_aucs):.5f}")
    print(f"OOF ROC AUC (5F)  : {oof_auc:.5f}")

    test_ids, X_test = load_and_prepare_test(
        "test.csv", X.columns, scaler, scale_cols
    )
    test_preds = np.mean([m.predict_proba(X_test)[:, 1] for m in models], axis=0)

    submission = pd.DataFrame({"id": test_ids, "is_fraud": test_preds})
    submission.to_csv("submission_logistic.csv", index=False)

    assert len(submission) == 299984, f"Unexpected row count: {len(submission)}"
    assert list(submission.columns) == ["id", "is_fraud"], "Invalid columns!"
    assert submission.isna().sum().sum() == 0, "NaN/null values detected!"

    print(f"Saved submission_logistic.csv ({len(submission)} rows)")
    print(
        f"Predicted probabilities -> Min: {test_preds.min():.6f} | "
        f"Max: {test_preds.max():.6f} | Mean: {test_preds.mean():.6f}"
    )


if __name__ == "__main__":
    main()
