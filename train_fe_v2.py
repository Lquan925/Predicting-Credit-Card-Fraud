import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

# 1. Đọc dữ liệu
train = pd.read_csv('train.csv')
test = pd.read_csv('test.csv')

target_col = 'is_fraud'
id_col = 'id'

base_cat_cols = ['merchant_category', 'card_type', 'auth_method', 'channel', 'device_type']
bool_cols = [
    'is_foreign_transaction', 'is_new_merchant', 'used_vpn',
    'ip_country_mismatch', 'billing_shipping_mismatch', 'is_ai_generated_scam_attempt'
]

for col in bool_cols:
    train[col] = train[col].astype('int8')
    test[col] = test[col].astype('int8')

# 2. Hàm tạo Feature Engineering Vòng 2
def create_features_v2(train_df, test_df):
    df = pd.concat([train_df.drop(columns=[target_col]), test_df], axis=0, ignore_index=True)
    
    # --- Nhóm 1: Tương tác rủi ro & Bitmask chính xác ---
    df['risk_product'] = df['merchant_risk_score'] * df['velocity_score']
    df['risk_sum_norm'] = (df['merchant_risk_score'] / 100.0) + (df['velocity_score'] / 100.0)
    df['risk_flags_sum'] = df[bool_cols].sum(axis=1).astype('int8')
    
    # Bitmask 64 tổ hợp chính xác của 6 cờ boolean
    bitmask = np.zeros(len(df), dtype='int16')
    for i, col in enumerate(bool_cols):
        bitmask += df[col].values * (1 << i)
    df['risk_bitmask'] = bitmask.astype(str)
    
    df['cvv_x_velocity'] = (df['cvv_retry_count'] + 1) * df['velocity_score']
    df['cvv_x_merchant_risk'] = (df['cvv_retry_count'] + 1) * df['merchant_risk_score']
    df['risk_weighted_score'] = (
        df['ip_country_mismatch'] * 3.0
        + df['is_ai_generated_scam_attempt'] * 3.0
        + df['billing_shipping_mismatch'] * 2.5
        + df['is_foreign_transaction'] * 2.5
        + df['used_vpn'] * 1.5
        + df['is_new_merchant'] * 1.0
    ).astype('float32')
    
    # --- Nhóm 2: Cặp tương tác phân loại mạnh ---
    df['cat_x_auth'] = df['merchant_category'].astype(str) + '_' + df['auth_method'].astype(str)
    df['auth_x_cvv'] = df['auth_method'].astype(str) + '_' + df['cvv_retry_count'].astype(str)
    df['cat_x_foreign'] = df['merchant_category'].astype(str) + '_' + df['is_foreign_transaction'].astype(str)
    df['channel_x_device'] = df['channel'].astype(str) + '_' + df['device_type'].astype(str)
    
    # --- Nhóm 3: Hành vi tài chính & Không gian - Thời gian ---
    df['amount_to_balance'] = df['amount_usd'] / (df['account_balance_usd'] + 1e-5)
    df['balance_diff'] = df['account_balance_usd'] - df['amount_usd']
    df['amount_per_txn_24h'] = df['amount_usd'] / (df['txn_count_last_24h'] + 1.0)
    df['log_amount'] = np.log1p(df['amount_usd'])
    df['implied_speed_kmh'] = df['distance_from_home_km'] / (df['hours_since_last_txn'] + 0.05)
    df['is_night_txn'] = df['time_of_day_hour'].isin([0, 1, 2, 3, 4, 5]).astype('int8')
    df['hour_sin'] = np.sin(2 * np.pi * df['time_of_day_hour'] / 24.0).astype('float32')
    df['hour_cos'] = np.cos(2 * np.pi * df['time_of_day_hour'] / 24.0).astype('float32')
    
    # --- Nhóm 4: Vòng đời khách hàng & thẻ ---
    df['age_at_card_open'] = df['customer_age'] - (df['card_age_months'] / 12.0)
    df['card_to_customer_age_ratio'] = (df['card_age_months'] / 12.0) / (df['customer_age'] + 1e-5)
    
    # --- Nhóm 5: Frequency Encoding ---
    freq_cols = ['merchant_category', 'auth_method', 'device_type', 'customer_age', 'card_age_months', 'risk_bitmask']
    for col in freq_cols:
        df[f'{col}_freq'] = df[col].map(df[col].value_counts()).astype('int32')
        
    # --- Nhóm 6: Groupby Aggregations ---
    for grp_col in ['merchant_category', 'auth_method', 'cvv_retry_count']:
        for num_col in ['amount_usd', 'velocity_score', 'merchant_risk_score']:
            grp_mean = df.groupby(grp_col, observed=False)[num_col].transform('mean')
            grp_std = df.groupby(grp_col, observed=False)[num_col].transform('std')
            df[f'{num_col}_diff_{grp_col}'] = (df[num_col] - grp_mean).astype('float32')
            df[f'{num_col}_zscore_{grp_col}'] = ((df[num_col] - grp_mean) / (grp_std + 1e-5)).astype('float32')

    all_cat_cols = base_cat_cols + ['risk_bitmask', 'cat_x_auth', 'auth_x_cvv', 'cat_x_foreign', 'channel_x_device']
    for col in all_cat_cols:
        df[col] = df[col].astype('category')
        
    return df.iloc[:len(train_df)].copy(), df.iloc[len(train_df):].copy(), all_cat_cols

print("Đang tạo đặc trưng FE V2...")
X_train_full, X_test_full, all_cat_cols = create_features_v2(train, test)

features = [c for c in X_train_full.columns if c != id_col]
X = X_train_full[features].copy()
y = train[target_col].astype('int8')
X_test = X_test_full[features].copy()
print(f"Tổng số features sau FE V2: {len(features)} (FE V1: 42)")

# 3. Huấn luyện 5-Fold với Out-of-Fold Target Encoding & LightGBM học sâu hơn
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(train))
test_preds = np.zeros(len(test))
feature_importances = None

te_cols = ['cat_x_auth', 'auth_x_cvv', 'cat_x_foreign', 'channel_x_device', 'risk_bitmask']

params = {
    'objective': 'binary',
    'metric': 'auc',
    'boosting_type': 'gbdt',
    'learning_rate': 0.02,
    'num_leaves': 45,
    'min_child_samples': 80,
    'subsample': 0.8,
    'subsample_freq': 1,
    'colsample_bytree': 0.65,
    'reg_alpha': 1.0,
    'reg_lambda': 5.0,
    'random_state': 42,
    'n_jobs': -1,
    'verbose': -1
}

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    X_tr = X.iloc[train_idx].copy()
    y_tr = y.iloc[train_idx]
    X_va = X.iloc[val_idx].copy()
    y_va = y.iloc[val_idx]
    X_te = X_test.copy()
    
    # Out-of-Fold Smoothed Target Encoding (tính hoàn toàn trong X_tr để chống rò rỉ dữ liệu)
    prior = y_tr.mean()
    smooth = 20.0
    for col in te_cols:
        stats = y_tr.groupby(X_tr[col], observed=False).agg(['count', 'mean'])
        te_map = (stats['count'] * stats['mean'] + smooth * prior) / (stats['count'] + smooth)
        X_tr[f'{col}_te'] = X_tr[col].astype(str).map(te_map.to_dict()).fillna(prior).astype('float32')
        X_va[f'{col}_te'] = X_va[col].astype(str).map(te_map.to_dict()).fillna(prior).astype('float32')
        X_te[f'{col}_te'] = X_te[col].astype(str).map(te_map.to_dict()).fillna(prior).astype('float32')
        
    if feature_importances is None:
        feature_importances = np.zeros(X_tr.shape[1])
        final_feature_names = list(X_tr.columns)
    
    model = lgb.LGBMClassifier(**params, n_estimators=4000)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(stopping_rounds=100, verbose=False)]
    )
    
    val_pred = model.predict_proba(X_va)[:, 1]
    oof_preds[val_idx] = val_pred
    test_preds += model.predict_proba(X_te)[:, 1] / skf.n_splits
    feature_importances += model.feature_importances_ / skf.n_splits
    
    print(f"Fold {fold + 1} ROC-AUC: {roc_auc_score(y_va, val_pred):.6f} (Best iter: {model.best_iteration_})")

cv_auc = roc_auc_score(y, oof_preds)
diff_v1 = cv_auc - 0.945224
diff_base = cv_auc - 0.945120
print(f"\n>>> OVERALL OOF ROC-AUC (FE V2): {cv_auc:.6f} (So với V1: {diff_v1:+.6f} | So với Baseline: {diff_base:+.6f}) <<<")

imp_df = pd.DataFrame({'feature': final_feature_names, 'importance': feature_importances}).sort_values('importance', ascending=False)
print("\nTop 15 Features:")
print(imp_df.head(15))

if cv_auc > 0.945224:
    sub = pd.DataFrame({'id': test[id_col], 'is_fraud': test_preds})
    sub.to_csv('submission_fe_v2.csv', index=False)
    np.save('oof_lgb_fe_v2.npy', oof_preds)
    np.save('test_lgb_fe_v2.npy', test_preds)
    print("\nĐiểm CV tăng! Đã lưu submission_fe_v2.csv, oof_lgb_fe_v2.npy và test_lgb_fe_v2.npy!")
else:
    print("\nĐiểm CV không vượt V1, giữ lại mốc V1 (0.945224) và kiểm tra lại feature importance.")
