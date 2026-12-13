import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

BASE_CAT_COLS = ['merchant_category', 'card_type', 'auth_method', 'channel', 'device_type']
BOOL_COLS = [
    'is_foreign_transaction', 'is_new_merchant', 'used_vpn',
    'ip_country_mismatch', 'billing_shipping_mismatch', 'is_ai_generated_scam_attempt'
]
TE_COLS = ['cat_x_auth', 'auth_x_cvv', 'cat_x_foreign', 'cat_x_new', 'channel_x_device', 'risk_bitmask']


def build_clean_features():
    train = pd.read_csv('train.csv')
    test = pd.read_csv('test.csv')

    for col in BOOL_COLS:
        train[col] = train[col].astype('int8')
        test[col] = test[col].astype('int8')

    df = pd.concat([train.drop(columns=['is_fraud']), test], axis=0, ignore_index=True)

    # 1. Chỉ số rủi ro tổng hợp & Bitmask
    df['composite_risk_linear'] = (
        df['merchant_risk_score'] + df['velocity_score'] + df['cvv_retry_count'] * 25.0
    ).astype('float32')
    df['risk_product'] = (df['merchant_risk_score'] * df['velocity_score']).astype('float32')
    df['risk_sum_norm'] = ((df['merchant_risk_score'] / 100.0) + (df['velocity_score'] / 100.0)).astype('float32')
    df['risk_flags_sum'] = df[BOOL_COLS].sum(axis=1).astype('int8')

    bitmask = np.zeros(len(df), dtype='int16')
    for i, col in enumerate(BOOL_COLS):
        bitmask += df[col].values * (1 << i)
    df['risk_bitmask'] = bitmask.astype(str)

    df['cvv_x_velocity'] = ((df['cvv_retry_count'] + 1) * df['velocity_score']).astype('float32')
    df['cvv_x_merchant_risk'] = ((df['cvv_retry_count'] + 1) * df['merchant_risk_score']).astype('float32')
    df['new_merch_x_risk'] = (df['is_new_merchant'] * df['merchant_risk_score']).astype('float32')
    df['new_merch_x_velocity'] = (df['is_new_merchant'] * df['velocity_score']).astype('float32')
    df['risk_weighted_score'] = (
        df['ip_country_mismatch'] * 3.0
        + df['is_ai_generated_scam_attempt'] * 3.0
        + df['billing_shipping_mismatch'] * 2.5
        + df['is_foreign_transaction'] * 2.5
        + df['used_vpn'] * 1.5
        + df['is_new_merchant'] * 1.5
    ).astype('float32')

    # 2. Cặp tương tác phân loại gọn nhẹ
    df['cat_x_auth'] = df['merchant_category'].astype(str) + '_' + df['auth_method'].astype(str)
    df['auth_x_cvv'] = df['auth_method'].astype(str) + '_' + df['cvv_retry_count'].astype(str)
    df['cat_x_foreign'] = df['merchant_category'].astype(str) + '_' + df['is_foreign_transaction'].astype(str)
    df['cat_x_new'] = df['merchant_category'].astype(str) + '_' + df['is_new_merchant'].astype(str)
    df['channel_x_device'] = df['channel'].astype(str) + '_' + df['device_type'].astype(str)

    # 3. Tỷ lệ hành vi & vòng đời
    df['amount_to_balance'] = (df['amount_usd'] / (df['account_balance_usd'] + 1e-5)).astype('float32')
    df['amount_per_txn_24h'] = (df['amount_usd'] / (df['txn_count_last_24h'] + 1.0)).astype('float32')
    df['txn_burst_rate'] = (df['txn_count_last_24h'] / (df['hours_since_last_txn'] + 0.1)).astype('float32')
    df['implied_speed_kmh'] = (df['distance_from_home_km'] / (df['hours_since_last_txn'] + 0.05)).astype('float32')
    df['age_at_card_open'] = (df['customer_age'] - (df['card_age_months'] / 12.0)).astype('float32')
    df['card_to_customer_age_ratio'] = ((df['card_age_months'] / 12.0) / (df['customer_age'] + 1e-5)).astype('float32')

    # 4. Frequency Encoding (cả phân loại lẫn 4 cột số rời rạc quan trọng)
    freq_cols = [
        'merchant_category', 'auth_method', 'customer_age', 'risk_bitmask',
        'merchant_risk_score', 'velocity_score', 'amount_usd', 'hours_since_last_txn'
    ]
    for col in freq_cols:
        df[f'{col}_freq'] = df[col].map(df[col].value_counts()).astype('int32')

    # 5. Groupby Z-score & Tỷ lệ bất thường theo cụm cat_x_auth
    for grp_col in ['merchant_category', 'auth_method', 'cvv_retry_count']:
        for num_col in ['amount_usd', 'velocity_score', 'merchant_risk_score']:
            grp_mean = df.groupby(grp_col, observed=False)[num_col].transform('mean')
            grp_std = df.groupby(grp_col, observed=False)[num_col].transform('std')
            df[f'{num_col}_zscore_{grp_col}'] = ((df[num_col] - grp_mean) / (grp_std + 1e-5)).astype('float32')

    for num_col in ['amount_usd', 'hours_since_last_txn']:
        grp_mean = df.groupby('cat_x_auth', observed=False)[num_col].transform('mean')
        df[f'{num_col}_ratio_cat_auth'] = (df[num_col] / (grp_mean + 1e-5)).astype('float32')

    all_cat_cols = BASE_CAT_COLS + TE_COLS
    for col in all_cat_cols:
        df[col] = df[col].astype('category')

    drop_cols = ['id', 'time_of_day_hour']
    features = [c for c in df.columns if c not in drop_cols]
    X = df.iloc[:len(train)][features].copy()
    y = train['is_fraud'].astype('int8').values
    X_test = df.iloc[len(train):][features].copy()
    test_ids = test['id'].values

    return X, y, X_test, test_ids


def add_nested_te(X_tr, y_tr, X_va, X_te, smooth=20.0):
    prior = float(y_tr.mean())
    inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    inner_splits = list(inner_skf.split(np.zeros(len(y_tr)), y_tr))

    for col in TE_COLS:
        combined = pd.concat([X_tr[col].astype(str), X_va[col].astype(str), X_te[col].astype(str)], ignore_index=True)
        codes, uniques = pd.factorize(combined, sort=False)
        n_cats = len(uniques)
        n_tr = len(X_tr)
        n_va = len(X_va)

        tr_c = codes[:n_tr]
        va_c = codes[n_tr:n_tr + n_va]
        te_c = codes[n_tr + n_va:]

        oof_te = np.full(n_tr, prior, dtype=np.float32)
        for in_tr_idx, in_va_idx in inner_splits:
            c_in = tr_c[in_tr_idx]
            y_in = y_tr[in_tr_idx]
            counts = np.bincount(c_in, minlength=n_cats)
            sums = np.bincount(c_in, weights=y_in, minlength=n_cats)
            te_vals = (sums + smooth * prior) / (counts + smooth)
            oof_te[in_va_idx] = te_vals[tr_c[in_va_idx]]

        counts_full = np.bincount(tr_c, minlength=n_cats)
        sums_full = np.bincount(tr_c, weights=y_tr, minlength=n_cats)
        te_full = (sums_full + smooth * prior) / (counts_full + smooth)

        X_tr[f'{col}_te'] = oof_te
        X_va[f'{col}_te'] = te_full[va_c].astype(np.float32)
        X_te[f'{col}_te'] = te_full[te_c].astype(np.float32)

    return X_tr, X_va, X_te


if __name__ == '__main__':
    X, y, X_test, test_ids = build_clean_features()
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

    oof_xgb = np.zeros(len(X))
    test_xgb = np.zeros(len(X_test))

    xgb_params = {
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'tree_method': 'hist',
        'device': 'cuda',
        'enable_categorical': True,
        'max_cat_to_onehot': 4,
        'learning_rate': 0.015,
        'max_depth': 6,
        'min_child_weight': 60,
        'subsample': 0.85,
        'colsample_bytree': 0.65,
        'reg_alpha': 1.5,
        'reg_lambda': 8.0,
        'random_state': 42,
        'n_jobs': -1
    }

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr, y_tr = X.iloc[train_idx].copy(), y[train_idx]
        X_va, y_va = X.iloc[val_idx].copy(), y[val_idx]
        X_te = X_test.copy()

        X_tr, X_va, X_te = add_nested_te(X_tr, y_tr, X_va, X_te)

        model = xgb.XGBClassifier(**xgb_params, n_estimators=5000, early_stopping_rounds=120)
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

        val_pred = model.predict_proba(X_va)[:, 1]
        oof_xgb[val_idx] = val_pred
        test_xgb += model.predict_proba(X_te)[:, 1] / skf.n_splits
        print(f"[XGB 10-Fold] Fold {fold + 1:2d}/10 ROC-AUC: {roc_auc_score(y_va, val_pred):.6f} (Best iter: {model.best_iteration})")

    cv_auc = roc_auc_score(y, oof_xgb)
    print(f"\n>>> OVERALL 10-FOLD OOF ROC-AUC (XGBOOST): {cv_auc:.6f} <<<")

    np.save('oof_xgb_10fold.npy', oof_xgb)
    np.save('test_xgb_10fold.npy', test_xgb)
    pd.DataFrame({'id': test_ids, 'is_fraud': test_xgb}).to_csv('submission_xgb_10fold.csv', index=False)
    print("Đã lưu oof_xgb_10fold.npy, test_xgb_10fold.npy và submission_xgb_10fold.csv!")