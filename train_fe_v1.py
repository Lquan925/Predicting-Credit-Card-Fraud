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

cat_cols = ['merchant_category', 'card_type', 'auth_method', 'channel', 'device_type']
bool_cols = [
    'is_foreign_transaction', 'is_new_merchant', 'used_vpn',
    'ip_country_mismatch', 'billing_shipping_mismatch', 'is_ai_generated_scam_attempt'
]

for col in bool_cols:
    train[col] = train[col].astype('int8')
    test[col] = test[col].astype('int8')

# 2. Hàm tạo Feature Engineering Vòng 1
def create_features(train_df, test_df):
    df = pd.concat([train_df.drop(columns=[target_col]), test_df], axis=0, ignore_index=True)
    
    # Nhóm 1: Tương tác rủi ro
    df['risk_product'] = df['merchant_risk_score'] * df['velocity_score']
    df['risk_sum_norm'] = (df['merchant_risk_score'] / 100.0) + (df['velocity_score'] / 100.0)
    df['risk_flags_sum'] = df[bool_cols].sum(axis=1).astype('int8')
    df['cvv_x_velocity'] = (df['cvv_retry_count'] + 1) * df['velocity_score']
    
    # Nhóm 2: Hành vi tài chính
    df['amount_to_balance'] = df['amount_usd'] / (df['account_balance_usd'] + 1e-5)
    df['balance_diff'] = df['account_balance_usd'] - df['amount_usd']
    df['amount_per_txn_24h'] = df['amount_usd'] / (df['txn_count_last_24h'] + 1.0)
    
    # Nhóm 3: Không gian - Thời gian
    df['implied_speed_kmh'] = df['distance_from_home_km'] / (df['hours_since_last_txn'] + 0.05)
    df['is_night_txn'] = df['time_of_day_hour'].isin([0, 1, 2, 3, 4, 5]).astype('int8')
    
    # Nhóm 4: Vòng đời khách hàng & thẻ
    df['age_at_card_open'] = df['customer_age'] - (df['card_age_months'] / 12.0)
    df['card_to_customer_age_ratio'] = (df['card_age_months'] / 12.0) / (df['customer_age'] + 1e-5)
    
    # Nhóm 5: Thống kê theo merchant_category và auth_method
    for grp_col in ['merchant_category', 'auth_method']:
        for num_col in ['amount_usd', 'velocity_score']:
            grp_mean = df.groupby(grp_col)[num_col].transform('mean')
            grp_std = df.groupby(grp_col)[num_col].transform('std')
            df[f'{num_col}_diff_{grp_col}'] = df[num_col] - grp_mean
            df[f'{num_col}_zscore_{grp_col}'] = (df[num_col] - grp_mean) / (grp_std + 1e-5)

    # Ép kiểu category sau khi đã groupby xong
    for col in cat_cols:
        df[col] = df[col].astype('category')
        
    train_feat = df.iloc[:len(train_df)].copy()
    test_feat = df.iloc[len(train_df):].copy()
    return train_feat, test_feat

print("Đang tạo đặc trưng mới...")
X_train_full, X_test_full = create_features(train, test)

features = [c for c in X_train_full.columns if c != id_col]
X = X_train_full[features]
y = train[target_col].astype('int8')
X_test = X_test_full[features]
print(f"Tổng số features sau FE V1: {len(features)} (Baseline: 24)")

# 3. Huấn luyện trên đúng 5-Fold như Baseline để so sánh công bằng
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(train))
test_preds = np.zeros(len(test))
feature_importances = np.zeros(len(features))

params = {
    'objective': 'binary',
    'metric': 'auc',
    'boosting_type': 'gbdt',
    'learning_rate': 0.05,
    'num_leaves': 31,
    'random_state': 42,
    'n_jobs': -1,
    'verbose': -1
}

for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
    X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
    X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]
    
    model = lgb.LGBMClassifier(**params, n_estimators=2000)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_va, y_va)],
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)]
    )
    
    val_pred = model.predict_proba(X_va)[:, 1]
    oof_preds[val_idx] = val_pred
    test_preds += model.predict_proba(X_test)[:, 1] / skf.n_splits
    feature_importances += model.feature_importances_ / skf.n_splits
    
    print(f"Fold {fold + 1} ROC-AUC: {roc_auc_score(y_va, val_pred):.6f} (Best iter: {model.best_iteration_})")

cv_auc = roc_auc_score(y, oof_preds)
diff = cv_auc - 0.945120
print(f"\n>>> OVERALL OOF ROC-AUC (FE V1): {cv_auc:.6f} (Thay đổi so với Baseline: {diff:+.6f}) <<<")

imp_df = pd.DataFrame({'feature': features, 'importance': feature_importances}).sort_values('importance', ascending=False)
print("\nTop 15 Features:")
print(imp_df.head(15))

# Lưu file submission nếu điểm CV cải thiện
if cv_auc > 0.945120:
    sub = pd.DataFrame({'id': test[id_col], 'is_fraud': test_preds})
    sub.to_csv('submission_fe_v1.csv', index=False)
    # Lưu luôn mảng oof và test để dùng cho Ensemble sau này
    np.save('oof_lgb_fe_v1.npy', oof_preds)
    np.save('test_lgb_fe_v1.npy', test_preds)
    print("\nĐiểm CV tăng! Đã lưu submission_fe_v1.csv và các file .npy cho Ensemble.")