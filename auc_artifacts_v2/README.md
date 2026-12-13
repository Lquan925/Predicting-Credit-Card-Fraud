# Artifact Boost v2

V2 khai thác chữ số, giá trị lặp và tần suất trong dữ liệu tổng hợp của cuộc thi Predicting Credit Card Fraud. Phiên bản này mở rộng target encoding theo giá trị chính xác sang cả 13 cột số, rồi phối hợp các mô hình cây theo ROC AUC. [README tổng](../README.md)

## Phương pháp

- Tách các chữ số của sáu cột số thực, mã hóa giá trị chính xác của sáu cột này và bảy cột số nguyên. Target encoding cho các dòng huấn luyện dùng 5 fold con với hệ số làm mượt `150`.
- Bổ sung thống kê trên 24 cột của bộ dữ liệu nguồn, độ lệch so với trung bình theo nhóm, tỷ lệ nghiệp vụ và các cặp đặc trưng rủi ro.
- Tổ hợp `bag_v2_prior_w50` lấy 50% logit từ `prior_highres`, mô hình nền phối hợp LightGBM độ phân giải cao và Explainable Boosting Machine. 50% còn lại là trung bình logit của LightGBM độ sâu 2, LightGBM độ sâu 3 và XGBoost độ sâu 3.

## Kết quả lịch sử

Lượt chạy `6dcf561c452a` dùng ba fold development trên 559.968 giao dịch và chấm holdout 139.992 giao dịch sau khi chốt công thức.

| Tổ hợp | OOF ROC AUC | Holdout ROC AUC |
| --- | ---: | ---: |
| V1 `bag_w35` | 0.947927 | 0.949568 |
| V2 `bag_v2_prior_w50` | **0.948490** | **0.950380** |

V2 thắng cả 3 fold so với v1, tăng `0.000563` OOF và `0.000812` holdout. [Bảng chọn mô hình](6dcf561c452a/selection.csv) · [Kết quả và công thức](6dcf561c452a/metrics.json) · [Báo cáo v2](../reports/Bao_cao_Artifact_Boost_v2.md)

## Tái lập pipeline

[artifact_boost_v2.py](../artifact_boost_v2.py) định nghĩa đặc trưng và mô hình. [auc_artifacts_v2.py](../auc_artifacts_v2.py) đọc fold và các dự đoán đã lưu để so sánh trên split lịch sử. Repo có bảng điểm v2. Tái lập ensemble cần khôi phục các đầu vào sau theo đường dẫn tương đối từ gốc repo.

| Bước | Tệp đầu vào |
| --- | --- |
| Development và chọn công thức | `train.csv`, `auc_structured/f43d71936320/oof_predictions.csv`, `auc_artifacts/090419c68af9/oof_predictions.npz` |
| Đặc trưng dữ liệu nguồn | `original_data/credit_card_fraud_2026.csv` |
| Chấm holdout | `auc_maximize/cb09d91d9aab/holdout_predictions.npz` và các checkpoint v1 `*_development.joblib` của `digits_d3`, `encoded_d2`, `encoded_d3`, `source_encoded_d3` trong `auc_artifacts/090419c68af9/` |
| Xuất tệp nộp bài | `test.csv`, `sample_submission.csv` và `submission_best_oof.csv` trong cả `auc_maximize/cb09d91d9aab/` và `auc_artifacts/090419c68af9/` |

Sau khi cài thư viện theo README tổng và đặt đủ tệp, chọn lệnh chạy từ gốc repo.

```powershell
python auc_artifacts_v2.py --threads 4 --cv-only
python auc_artifacts_v2.py --threads 4 --full-seeds 2
```

`--cv-only` dừng sau bước chọn công thức. Lượt chạy đầy đủ chấm holdout, huấn luyện với hai seed và ghi kết quả vào `auc_artifacts_v2/<run_id>/`. Script sao chép `submission_best_oof.csv` của lượt chạy thành `submission_artifacts_v2.csv` ở gốc repo. Tùy chọn `--include-cat` thêm nhánh CatBoost và cần thư viện `catboost`.
