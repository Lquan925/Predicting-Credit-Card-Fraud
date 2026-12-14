"""Train 5-fold Stratified Ensemble (LightGBM + XGBoost + CatBoost) for Kaggle S6E11."""

import time
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=UserWarning)

CAT_COLS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BOOL_COLS = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]


def prepare_datasets() -> (
    tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, pd.DataFrame]
):
    """Load train/test in both native-categorical and one-hot representations."""
    tr = pd.read_csv("train.csv")
    te = pd.read_csv("test.csv")

    y = tr["is_fraud"].astype(int)
    test_ids = te["id"].copy()

    # 1. Native categorical dataframes (for LightGBM)
    X_nat = tr.drop(columns=["id", "is_fraud"]).copy()
    X_test_nat = te.drop(columns=["id"]).copy()

    for c in BOOL_COLS:
        X_nat[c] = X_nat[c].astype(int)
        X_test_nat[c] = X_test_nat[c].astype(int)

    for c in CAT_COLS:
        cats = pd.Categorical(X_nat[c].astype(str)).categories
        X_nat[c] = pd.Categorical(X_nat[c].astype(str), categories=cats)
        X_test_nat[c] = pd.Categorical(X_test_nat[c].astype(str), categories=cats)

    # 2. One-Hot dataframes (for XGBoost and CatBoost)
    df_oh = pd.read_csv("data_after_solve.csv")
    X_oh = df_oh.drop(columns=["is_fraud"])

    X_test_oh = te.drop(columns=["id"]).copy()
    num_cols = X_test_oh.select_dtypes(include="number").columns
    X_test_oh[num_cols] = X_test_oh[num_cols].fillna(X_test_oh[num_cols].median())
    for c in BOOL_COLS:
        X_test_oh[c] = X_test_oh[c].fillna(False).astype(int)
    X_test_oh[CAT_COLS] = X_test_oh[CAT_COLS].fillna("Unknown")
    X_test_oh = pd.get_dummies(X_test_oh, columns=CAT_COLS, dtype=int)
    X_test_oh = X_test_oh.reindex(columns=X_oh.columns, fill_value=0)

    return X_nat, X_oh, y, test_ids, X_test_nat, X_test_oh


def optimize_logit_weights(
    y: pd.Series, oofs: list[np.ndarray]
) -> tuple[tuple[float, float, float], float]:
    """Grid-search optimal convex weights in logit space for OOF ROC AUC."""
    logits = [logit(np.clip(p, 1e-6, 1.0 - 1e-6)) for p in oofs]
    best_auc = -1.0
    best_w = (1.0, 0.0, 0.0)

    steps = np.linspace(0.0, 1.0, 51)  # 0.02 increments
    for w1 in steps:
        for w2 in steps:
            if w1 + w2 > 1.0 + 1e-9:
                continue
            w3 = max(0.0, 1.0 - w1 - w2)
            blend = w1 * logits[0] + w2 * logits[1] + w3 * logits[2]
            auc = roc_auc_score(y, blend)
            if auc > best_auc:
                best_auc = auc
                best_w = (round(float(w1), 4), round(float(w2), 4), round(float(w3), 4))

    return best_w, best_auc


def validate_submission(submission_path: str, sample_path: str) -> None:
    """Verify submission file complies strictly with Kaggle S6E11 format."""
    sample = pd.read_csv(sample_path)
    saved = pd.read_csv(submission_path)

    with open(submission_path, "rb") as f:
        assert f.read(3) != b"\xef\xbb\xbf", "UTF-8 BOM detected!"

    assert len(saved) == len(sample) == 299984, f"Row count mismatch: {len(saved)}"
    assert list(saved.columns) == list(sample.columns) == ["id", "is_fraud"]
    assert (saved["id"].values == sample["id"].values).all(), "ID order mismatch!"
    assert not saved.isna().any().any(), "NaN/null detected!"
    assert np.isfinite(saved["is_fraud"].values).all(), "Inf detected!"
    assert ((saved["is_fraud"] >= 0.0) & (saved["is_fraud"] <= 1.0)).all()
    assert saved["is_fraud"].nunique() > 2


def main() -> None:
    t_start = time.time()
    print("Loading and preparing datasets...", flush=True)
    X_nat, X_oh, y, test_ids, X_test_nat, X_test_oh = prepare_datasets()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    n_train, n_test = len(y), len(test_ids)

    oof_lgb = np.zeros(n_train)
    oof_xgb = np.zeros(n_train)
    oof_cat = np.zeros(n_train)

    test_lgb = np.zeros(n_test)
    test_xgb = np.zeros(n_test)
    test_cat = np.zeros(n_test)

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X_nat, y), 1):
        t_fold = time.time()
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]
        print(f"\n========== FOLD {fold}/5 ==========", flush=True)

        # 1. LightGBM (Native categoricals, shallow depth=2)
        m_lgb = lgb.LGBMClassifier(
            n_estimators=7000,
            learning_rate=0.03,
            num_leaves=4,
            max_depth=2,
            min_child_samples=200,
            colsample_bytree=0.4,
            subsample=0.8,
            subsample_freq=1,
            reg_alpha=2.0,
            reg_lambda=10.0,
            cat_smooth=50.0,
            cat_l2=10.0,
            random_state=42 + fold,
            n_jobs=-1,
            verbose=-1,
        )
        m_lgb.fit(
            X_nat.iloc[tr_idx],
            y_tr,
            eval_set=[(X_nat.iloc[va_idx], y_va)],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(250, verbose=False)],
        )
        oof_lgb[va_idx] = m_lgb.predict_proba(X_nat.iloc[va_idx])[:, 1]
        test_lgb += m_lgb.predict_proba(X_test_nat)[:, 1] / 5.0
        auc_lgb = roc_auc_score(y_va, oof_lgb[va_idx])
        print(f"[Fold {fold}] LightGBM AUC: {auc_lgb:.6f} (iter={m_lgb.best_iteration_})", flush=True)

        # 2. XGBoost (Hist, depth=4, regularized)
        m_xgb = xgb.XGBClassifier(
            n_estimators=4000,
            learning_rate=0.04,
            max_depth=4,
            colsample_bytree=0.7,
            subsample=0.8,
            min_child_weight=50,
            reg_alpha=2.0,
            reg_lambda=10.0,
            eval_metric="auc",
            early_stopping_rounds=150,
            tree_method="hist",
            random_state=42 + fold,
            n_jobs=-1,
        )
        m_xgb.fit(
            X_oh.iloc[tr_idx],
            y_tr,
            eval_set=[(X_oh.iloc[va_idx], y_va)],
            verbose=False,
        )
        oof_xgb[va_idx] = m_xgb.predict_proba(X_oh.iloc[va_idx])[:, 1]
        test_xgb += m_xgb.predict_proba(X_test_oh)[:, 1] / 5.0
        auc_xgb = roc_auc_score(y_va, oof_xgb[va_idx])
        print(f"[Fold {fold}] XGBoost  AUC: {auc_xgb:.6f} (iter={m_xgb.best_iteration})", flush=True)

        # 3. CatBoost (Symmetric trees, depth=3)
        m_cat = CatBoostClassifier(
            iterations=3000,
            learning_rate=0.075,
            depth=3,
            l2_leaf_reg=10.0,
            eval_metric="AUC",
            early_stopping_rounds=150,
            random_seed=42 + fold,
            thread_count=-1,
            verbose=0,
        )
        m_cat.fit(
            X_oh.iloc[tr_idx],
            y_tr,
            eval_set=(X_oh.iloc[va_idx], y_va),
            use_best_model=True,
        )
        oof_cat[va_idx] = m_cat.predict_proba(X_oh.iloc[va_idx])[:, 1]
        test_cat += m_cat.predict_proba(X_test_oh)[:, 1] / 5.0
        auc_cat = roc_auc_score(y_va, oof_cat[va_idx])
        print(
            f"[Fold {fold}] CatBoost AUC: {auc_cat:.6f} (iter={m_cat.get_best_iteration()}) "
            f"| fold time={time.time() - t_fold:.1f}s",
            flush=True,
        )

    print("\n========== OVERALL 5-FOLD OOF RESULTS ==========", flush=True)
    oof_auc_lgb = roc_auc_score(y, oof_lgb)
    oof_auc_xgb = roc_auc_score(y, oof_xgb)
    oof_auc_cat = roc_auc_score(y, oof_cat)
    print(f"OOF ROC AUC - LightGBM : {oof_auc_lgb:.6f}", flush=True)
    print(f"OOF ROC AUC - XGBoost  : {oof_auc_xgb:.6f}", flush=True)
    print(f"OOF ROC AUC - CatBoost : {oof_auc_cat:.6f}", flush=True)

    best_w, oof_auc_blend = optimize_logit_weights(y, [oof_lgb, oof_xgb, oof_cat])
    print(f"Optimal Logit Weights (LGBM, XGB, CatB): {best_w}", flush=True)
    print(f"OOF ROC AUC - 3-Model Logit Ensemble   : {oof_auc_blend:.6f}", flush=True)

    # Compute final blended test probabilities
    test_logits = [logit(np.clip(p, 1e-6, 1.0 - 1e-6)) for p in (test_lgb, test_xgb, test_cat)]
    final_logit = best_w[0] * test_logits[0] + best_w[1] * test_logits[1] + best_w[2] * test_logits[2]
    final_preds = expit(final_logit)

    out_path = "submission_best.csv"
    submission = pd.DataFrame({"id": test_ids, "is_fraud": final_preds})
    submission.to_csv(out_path, index=False, encoding="utf-8")
    validate_submission(out_path, "sample_submission.csv")

    print(f"\nSaved & verified {out_path} ({len(submission)} rows) in {time.time() - t_start:.1f}s")
    print(
        f"Predicted probabilities -> Min: {final_preds.min():.6f} | "
        f"Max: {final_preds.max():.6f} | Mean: {final_preds.mean():.6f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
