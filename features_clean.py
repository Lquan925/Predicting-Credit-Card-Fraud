import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import QuantileTransformer, StandardScaler

BASE_CAT_COLS = ['merchant_category', 'card_type', 'auth_method', 'channel', 'device_type']
BOOL_COLS = [
    'is_foreign_transaction', 'is_new_merchant', 'used_vpn',
    'ip_country_mismatch', 'billing_shipping_mismatch', 'is_ai_generated_scam_attempt'
]
TE_COLS = ['cat_x_auth', 'auth_x_cvv', 'cat_x_foreign', 'cat_x_new', 'channel_x_device', 'risk_bitmask']
ALL_CAT_COLS = BASE_CAT_COLS + TE_COLS


def build_clean_features(train_path='train.csv', test_path='test.csv'):
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    for col in BOOL_COLS:
        train[col] = train[col].astype('int8')
        test[col] = test[col].astype('int8')

    df = pd.concat([train.drop(columns=['is_fraud']), test], axis=0, ignore_index=True)

    # 1. Chỉ số rủi ro tổng hợp & Bitmask chính xác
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

    for col in ALL_CAT_COLS:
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


def prepare_nn_data(X_tr, X_va, X_te, seed=42):
    """Chuẩn hóa dữ liệu riêng cho Neural Network (fit hoàn toàn trong X_tr, chống rò rỉ)."""
    cat_cols = [c for c in ALL_CAT_COLS if c in X_tr.columns]
    num_cols = [c for c in X_tr.columns if c not in cat_cols]

    # Mã hóa categorical thành index 1..K (index 0 dành cho giá trị lạ/unknown)
    cat_dims = []
    tr_cats, va_cats, te_cats = [], [], []
    for col in cat_cols:
        tr_s = X_tr[col].astype(str)
        uniq = tr_s.unique()
        mapping = {val: idx + 1 for idx, val in enumerate(uniq)}
        tr_cats.append(tr_s.map(mapping).fillna(0).astype(np.int64).values)
        va_cats.append(X_va[col].astype(str).map(mapping).fillna(0).astype(np.int64).values)
        te_cats.append(X_te[col].astype(str).map(mapping).fillna(0).astype(np.int64).values)
        cat_dims.append(len(uniq) + 1)

    X_tr_cat = np.column_stack(tr_cats)
    X_va_cat = np.column_stack(va_cats)
    X_te_cat = np.column_stack(te_cats)

    # Biến số: QuantileTransformer (Gaussian) + StandardScaler
    tr_num = np.nan_to_num(X_tr[num_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    va_num = np.nan_to_num(X_va[num_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    te_num = np.nan_to_num(X_te[num_cols].values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    qt = QuantileTransformer(n_quantiles=1000, output_distribution='normal', subsample=100000, random_state=seed)
    scaler = StandardScaler()

    X_tr_num = scaler.fit_transform(qt.fit_transform(tr_num)).astype(np.float32)
    X_va_num = scaler.transform(qt.transform(va_num)).astype(np.float32)
    X_te_num = scaler.transform(qt.transform(te_num)).astype(np.float32)

    return X_tr_num, X_tr_cat, X_va_num, X_va_cat, X_te_num, X_te_cat, cat_dims