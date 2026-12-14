"""Train 5-fold diverse GBDT ensemble (LightGBM + CatBoost) for Kaggle S6E11."""

import time
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore", category=UserWarning)

BOOL_COLS = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]
CAT_COLS = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]


def prepare_native_data(
    train_path: str, test_path: str
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """Load train.csv and test.csv with native categorical dtype for LightGBM."""
    tr = pd.read_csv(train_path)
    te = pd.read_csv(test_path)

    y = tr["is_fraud"].astype(int)
    X_nat = tr.drop(columns=["id", "is_fraud"]).copy()
    test_ids = te["id"].copy()
    X_test_nat = te.drop(columns=["id"]).copy()

    for c in BOOL_COLS:
        X_nat[c] = X_nat[c].astype(int)
        X_test_nat[c] = X_test_nat[c].fillna(False).astype(int)

    for c in CAT_COLS:
        cats = pd.CategoricalDtype(categories=sorted(X_nat[c].astype(str).unique()))
        X_nat[c] = X_nat[c].astype(str).astype(cats)
        X_test_nat[c] = X_test_nat[c].astype(str).astype(cats)

    return X_nat, y, test_ids, X_test_nat


def prepare_onehot_data(
    train_solved_path: str, test_path: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load data_after_solve.csv and align test.csv to its exact 54 one-hot columns."""
    df_oh = pd.read_csv(train_solved_path)
    X_oh = df_oh.drop(columns=["is_fraud"])

    te = pd.read_csv(test_path)
    X_test_oh = te.drop(columns=["id"]).copy()

    num_cols = X_test_oh.select_dtypes(include="number").columns
    X_test_oh[num_cols] = X_test_oh[num_cols].fillna(X_test_oh[num_cols].median())

    bool_cols = X_test_oh.select_dtypes(include="bool").columns
    X_test_oh[bool_cols] = X_test_oh[bool_cols].fillna(False).astype(int)

    X_test_oh[CAT_COLS] = X_test_oh[CAT_COLS].fillna("Unknown")
    X_test_oh = pd.get_dummies(X_test_oh, columns=CAT_COLS, dtype=int)
    X_test_oh = X_test_oh.reindex(columns=X_oh.columns, fill_value=0)

    return X_oh, X_test_oh


def optimize_logit_weights(oof_list: list[np.ndarray], y: pd.Series) -> tuple[np.ndarray, float]:
    """Find optimal non-negative weights summing to 1 in logit space."""
    logits = [logit(np.clip(p, 1e-6, 1.0 - 1e-6)) for p in oof_list]
    n_models = len(logits)

    # Coarse grid search for a strong starting point
    best_w = np.ones(n_models) / n_models
    best_auc = roc_auc_score(y, sum(w * l for w, l in zip(best_w, logits)))

    grid = np.linspace(0.0, 1.0, 21)
    for w0 in grid:
        for w1 in grid:
            if w0 + w1 > 1.0 + 1e-9:
                continue
            w2 = max(0.0, 1.0 - w0 - w1)
            w = np.array([w0, w1, w2])
            auc = roc_auc_score(y, w[0] * logits[0] + w[1] * logits[1] + w[2] * logits[2])
            if auc > best_auc:
                best_auc = auc
                best_w = w

    # Local refinement via Powell
    def loss_fn(raw_w: np.ndarray) -> float:
        w = np.maximum(raw_w, 0.0)
        if w.sum() == 0:
            return 0.0
        w = w / w.sum()
        blend = sum(wi * li for wi, li in zip(w, logits))
        return -roc_auc_score(y, blend)

    res = minimize(loss_fn, best_w, method="Powell")
    opt_w = np.maximum(res.x, 0.0)
    opt_w = opt_w / opt_w.sum()
    opt_auc = -res.fun
    if opt_auc >= best_auc:
        return opt_w, opt_auc
    return best_w, best_auc


def validate_submission(submission_path: str, sample_path: str) -> None:
    """Validate submission CSV against sample_submission.csv."""
    sample = pd.read_csv(sample_path)
    saved = pd.read_csv(submission_path)

    with open(submission_path, "rb") as f:
        assert f.read(3) != b"\xef\xbb\xbf", "UTF-8 BOM detected!"

    assert len(saved) == len(sample) == 299984, f"Unexpected row count: {len(saved)}"
    assert list(saved.columns) == list(sample.columns) == ["id", "is_fraud"]
    assert (saved["id"].values == sample["id"].values).all(), "ID order mismatch!"
    assert not saved.isna().any().any(), "NaN/null values detected!"
    assert np.isfinite(saved["is_fraud"].values).all(), "Inf values detected!"
    assert ((saved["is_fraud"] >= 0.0) & (saved["is_fraud"] <= 1.0)).all()
    assert saved["is_fraud"].nunique() > 2


def main() -> None:
    t_start = time.time()
    print("Loading datasets...", flush=True)
    X_nat, y, test_ids, X_test_nat = prepare_native_data("train.csv", "test.csv")
    X_oh, X_test_oh = prepare_onehot_data("data_after_solve.csv", "test.csv")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(skf.split(X_nat, y))

    # 1. LightGBM native max_depth=2 (strongest additive/2-way interactions)
    oof_lgb2 = np.zeros(len(y))
    test_lgb2 = np.zeros(len(test_ids))
    print("\n=== [Model 1/3] LightGBM Native (max_depth=2, num_leaves=4) ===", flush=True)
    for fold, (tr_idx, va_idx) in enumerate(splits, 1):
        t0 = time.time()
        m = lgb.LGBMClassifier(
            n_estimators=8000,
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
        m.fit(
            X_nat.iloc[tr_idx],
            y.iloc[tr_idx],
            eval_set=[(X_nat.iloc[va_idx], y.iloc[va_idx])],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(250, verbose=False)],
        )
        oof_lgb2[va_idx] = m.predict_proba(X_nat.iloc[va_idx])[:, 1]
        test_lgb2 += m.predict_proba(X_test_nat)[:, 1] / 5.0
        auc = roc_auc_score(y.iloc[va_idx], oof_lgb2[va_idx])
        print(f"  Fold {fold} AUC: {auc:.5f} (iter={m.best_iteration_}, {time.time()-t0:.1f}s)", flush=True)
    print(f"-> LGBM_md2 OOF ROC AUC: {roc_auc_score(y, oof_lgb2):.5f}", flush=True)

    # 2. LightGBM native max_depth=3 (higher-order interaction diversity)
    oof_lgb3 = np.zeros(len(y))
    test_lgb3 = np.zeros(len(test_ids))
    print("\n=== [Model 2/3] LightGBM Native (max_depth=3, num_leaves=7) ===", flush=True)
    for fold, (tr_idx, va_idx) in enumerate(splits, 1):
        t0 = time.time()
        m = lgb.LGBMClassifier(
            n_estimators=6000,
            learning_rate=0.035,
            num_leaves=7,
            max_depth=3,
            min_child_samples=200,
            colsample_bytree=0.4,
            subsample=0.8,
            subsample_freq=1,
            reg_alpha=3.0,
            reg_lambda=15.0,
            cat_smooth=50.0,
            cat_l2=10.0,
            random_state=777 + fold,
            n_jobs=-1,
            verbose=-1,
        )
        m.fit(
            X_nat.iloc[tr_idx],
            y.iloc[tr_idx],
            eval_set=[(X_nat.iloc[va_idx], y.iloc[va_idx])],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(250, verbose=False)],
        )
        oof_lgb3[va_idx] = m.predict_proba(X_nat.iloc[va_idx])[:, 1]
        test_lgb3 += m.predict_proba(X_test_nat)[:, 1] / 5.0
        auc = roc_auc_score(y.iloc[va_idx], oof_lgb3[va_idx])
        print(f"  Fold {fold} AUC: {auc:.5f} (iter={m.best_iteration_}, {time.time()-t0:.1f}s)", flush=True)
    print(f"-> LGBM_md3 OOF ROC AUC: {roc_auc_score(y, oof_lgb3):.5f}", flush=True)

    # 3. CatBoost depth=3 (symmetric oblivious trees, cross-library diversity)
    oof_cat = np.zeros(len(y))
    test_cat = np.zeros(len(test_ids))
    print("\n=== [Model 3/3] CatBoost Oblivious Trees (depth=3) ===", flush=True)
    for fold, (tr_idx, va_idx) in enumerate(splits, 1):
        t0 = time.time()
        mc = CatBoostClassifier(
            iterations=2800,
            learning_rate=0.075,
            depth=3,
            l2_leaf_reg=10.0,
            eval_metric="AUC",
            early_stopping_rounds=150,
            random_seed=42 + fold,
            thread_count=-1,
            verbose=0,
        )
        mc.fit(
            X_oh.iloc[tr_idx],
            y.iloc[tr_idx],
            eval_set=(X_oh.iloc[va_idx], y.iloc[va_idx]),
            use_best_model=True,
        )
        oof_cat[va_idx] = mc.predict_proba(X_oh.iloc[va_idx])[:, 1]
        test_cat += mc.predict_proba(X_test_oh)[:, 1] / 5.0
        auc = roc_auc_score(y.iloc[va_idx], oof_cat[va_idx])
        print(f"  Fold {fold} AUC: {auc:.5f} (iter={mc.get_best_iteration()}, {time.time()-t0:.1f}s)", flush=True)
    print(f"-> CatBoost_d3 OOF ROC AUC: {roc_auc_score(y, oof_cat):.5f}", flush=True)

    # Ensemble optimization in logit space
    oof_list = [oof_lgb2, oof_lgb3, oof_cat]
    test_list = [test_lgb2, test_lgb3, test_cat]
    opt_w, opt_auc = optimize_logit_weights(oof_list, y)

    test_logits = [logit(np.clip(p, 1e-6, 1.0 - 1e-6)) for p in test_list]
    final_test_preds = expit(sum(w * tl for w, tl in zip(opt_w, test_logits)))

    print("\n=== ENSEMBLE SUMMARY ===", flush=True)
    print(
        f"Optimal Logit Weights (LGBM_md2, LGBM_md3, CatBoost_d3): "
        f"({opt_w[0]:.4f}, {opt_w[1]:.4f}, {opt_w[2]:.4f})",
        flush=True,
    )
    print(f"Final Ensemble OOF ROC AUC: {opt_auc:.5f}", flush=True)

    submission_path = "submission_best.csv"
    submission = pd.DataFrame({"id": test_ids, "is_fraud": final_test_preds})
    submission.to_csv(submission_path, index=False, encoding="utf-8")

    validate_submission(submission_path, "sample_submission.csv")
    print(f"Saved & validated {submission_path} ({len(submission)} rows)", flush=True)
    print(
        f"Predicted probabilities -> Min: {final_test_preds.min():.6f} | "
        f"Max: {final_test_preds.max():.6f} | Mean: {final_test_preds.mean():.6f}",
        flush=True,
    )
    print(f"Total elapsed time: {(time.time() - t_start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
