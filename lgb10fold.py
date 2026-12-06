import warnings
warnings.filterwarnings('ignore')

import numpy as np
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from features_clean import build_clean_features, add_nested_te

if __name__ == '__main__':
    print("1. Đang tạo bộ đặc trưng sạch cho LightGBM 10-Fold (CPU)...", flush=True)
    X, y, X_test, test_ids = build_clean_features()
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    oof_lgb = np.zeros(len(X))
    test_lgb = np.zeros(len(X_test))

    lgb_params = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'learning_rate': 0.015,
        'num_leaves': 45,
        'min_child_samples': 80,
        'subsample': 0.85,
        'subsample_freq': 1,
        'colsample_bytree': 0.60,
        'reg_alpha': 1.5,
        'reg_lambda': 8.0,
        'random_state': 42,
        'n_jobs': -1,
        'verbose': -1
    }

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr, y_tr = X.iloc[train_idx].copy(), y[train_idx]
        X_va, y_va = X.iloc[val_idx].copy(), y[val_idx]
        X_te = X_test.copy()

        X_tr, X_va, X_te = add_nested_te(X_tr, y_tr, X_va, X_te)

        model = lgb.LGBMClassifier(**lgb_params, n_estimators=5000)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(stopping_rounds=120, verbose=False)]
        )

        val_pred = model.predict_proba(X_va)[:, 1]
        oof_lgb[val_idx] = val_pred
        test_lgb += model.predict_proba(X_te)[:, 1] / skf.n_splits
        print(f"[LGB 10-Fold] Fold {fold + 1:2d}/10 ROC-AUC: {roc_auc_score(y_va, val_pred):.6f} (Best iter: {model.best_iteration_})", flush=True)

    cv_auc = roc_auc_score(y, oof_lgb)
    print(f"\\n>>> OVERALL 10-FOLD OOF ROC-AUC (LIGHTGBM): {cv_auc:.6f} <<<", flush=True)

    np.save('oof_lgb_10fold.npy', oof_lgb)
    np.save('test_lgb_10fold.npy', test_lgb)
    print("Đã lưu oof_lgb_10fold.npy và test_lgb_10fold.npy!", flush=True)