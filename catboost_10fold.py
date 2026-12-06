import os
import glob
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

BASE_CAT_COLS = ['merchant_category', 'card_type', 'auth_method', 'channel', 'device_type']
BOOL_COLS = [
    'is_foreign_transaction', 'is_new_merchant', 'used_vpn',
    'ip_country_mismatch', 'billing_shipping_mismatch', 'is_ai_generated_scam_attempt'
]
TE_COLS = ['cat_x_auth', 'auth_x_cvv', 'cat_x_foreign', 'cat_x_new', 'channel_x_device', 'risk_bitmask']
ALL_CAT_COLS = BASE_CAT_COLS + TE_COLS


def find_data_paths():
    train_files = glob.glob('/kaggle/input/**/train.csv', recursive=True)
    test_files = glob.glob('/kaggle/input/**/test.csv', recursive=True)
    if train_files and test_files:
        return train_files[0], test_files[0]
    return 'train.csv', 'test.csv'


def build_clean_features(train_path, test_path):
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    for col in BOOL_COLS:
        train[col] = train[col].astype('int8')
        test[col] = test[col].astype('int8')

    df = pd.concat([train.drop(columns=['is_fraud']), test], axis=0, ignore_index=True)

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

    df['cat_x_auth'] = df['merchant_category'].astype(str) + '_' + df['auth_method'].astype(str)
    df['auth_x_cvv'] = df['auth_method'].astype(str) + '_' + df['cvv_retry_count'].astype(str)
    df['cat_x_foreign'] = df['merchant_category'].astype(str) + '_' + df['is_foreign_transaction'].astype(str)
    df['cat_x_new'] = df['merchant_category'].astype(str) + '_' + df['is_new_merchant'].astype(str)
    df['channel_x_device'] = df['channel'].astype(str) + '_' + df['device_type'].astype(str)

    df['amount_to_balance'] = (df['amount_usd'] / (df['account_balance_usd'] + 1e-5)).astype('float32')
    df['amount_per_txn_24h'] = (df['amount_usd'] / (df['txn_count_last_24h'] + 1.0)).astype('float32')
    df['txn_burst_rate'] = (df['txn_count_last_24h'] / (df['hours_since_last_txn'] + 0.1)).astype('float32')
    df['implied_speed_kmh'] = (df['distance_from_home_km'] / (df['hours_since_last_txn'] + 0.05)).astype('float32')
    df['age_at_card_open'] = (df['customer_age'] - (df['card_age_months'] / 12.0)).astype('float32')
    df['card_to_customer_age_ratio'] = ((df['card_age_months'] / 12.0) / (df['customer_age'] + 1e-5)).astype('float32')

    freq_cols = [
        'merchant_category', 'auth_method', 'customer_age', 'risk_bitmask',
        'merchant_risk_score', 'velocity_score', 'amount_usd', 'hours_since_last_txn'
    ]
    for col in freq_cols:
        df[f'{col}_freq'] = df[col].map(df[col].value_counts()).astype('int32')

    for grp_col in ['merchant_category', 'auth_method', 'cvv_retry_count']:
        for num_col in ['amount_usd', 'velocity_score', 'merchant_risk_score']:
            grp_mean = df.groupby(grp_col, observed=False)[num_col].transform('mean')
            grp_std = df.groupby(grp_col, observed=False)[num_col].transform('std')
            df[f'{num_col}_zscore_{grp_col}'] = ((df[num_col] - grp_mean) / (grp_std + 1e-5)).astype('float32')

    for num_col in ['amount_usd', 'hours_since_last_txn']:
        grp_mean = df.groupby('cat_x_auth', observed=False)[num_col].transform('mean')
        df[f'{num_col}_ratio_cat_auth'] = (df[num_col] / (grp_mean + 1e-5)).astype('float32')

    for col in ALL_CAT_COLS:
        df[col] = df[col].astype(str)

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
        combined = pd.concat([X_tr[col], X_va[col], X_te[col]], ignore_index=True)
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
    train_path, test_path = find_data_paths()
    print(f"Đang đọc dữ liệu từ: {train_path} & {test_path}", flush=True)
    X, y, X_test, test_ids = build_clean_features(train_path, test_path)

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    oof_cat = np.zeros(len(X))
    test_cat = np.zeros(len(X_test))

    cat_params = {
    'loss_function': 'Logloss',
    'eval_metric': 'AUC',
    'iterations': 2500,
    'learning_rate': 0.05,
    'depth': 6,
    'l2_leaf_reg': 6.0,
    'max_ctr_complexity': 1,
    'random_seed': 42,
    'task_type': 'CPU',
    'thread_count': -1,
    'verbose': 0
}

    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr, y_tr = X.iloc[train_idx].copy(), y[train_idx]
        X_va, y_va = X.iloc[val_idx].copy(), y[val_idx]
        X_te = X_test.copy()

        X_tr, X_va, X_te = add_nested_te(X_tr, y_tr, X_va, X_te)

        train_pool = Pool(X_tr, y_tr, cat_features=ALL_CAT_COLS)
        val_pool = Pool(X_va, y_va, cat_features=ALL_CAT_COLS)
        test_pool = Pool(X_te, cat_features=ALL_CAT_COLS)

        model = CatBoostClassifier(**cat_params)
        model.fit(train_pool, eval_set=val_pool, early_stopping_rounds=200, verbose=False)

        val_pred = model.predict_proba(val_pool)[:, 1]
        oof_cat[val_idx] = val_pred
        test_cat += model.predict_proba(test_pool)[:, 1] / skf.n_splits
        print(f"[CAT 10-Fold] Fold {fold + 1:2d}/10 ROC-AUC: {roc_auc_score(y_va, val_pred):.6f} (Best iter: {model.get_best_iteration()})", flush=True)

    cv_auc = roc_auc_score(y, oof_cat)
    print(f"\n>>> OVERALL 10-FOLD OOF ROC-AUC (CATBOOST): {cv_auc:.6f} <<<", flush=True)

    np.save('oof_cat_10fold.npy', oof_cat)
    np.save('test_cat_10fold.npy', test_cat)
    pd.DataFrame({'id': test_ids, 'is_fraud': test_cat}).to_csv('submission_cat_10fold.csv', index=False)
    print("Đã lưu xong oof_cat_10fold.npy, test_cat_10fold.npy và submission_cat_10fold.csv!", flush=True)