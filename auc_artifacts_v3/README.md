# Artifact Boost v3

V3 mở rộng Artifact Boost bằng tần suất không nhãn từ train và test, thêm tín hiệu từ dữ liệu nguồn, rồi huấn luyện residual XGBoost trên logit của mô hình nền. [README tổng](../README.md) · [README v2](../auc_artifacts_v2/README.md)

## Phương pháp

- Tính tần suất giá trị chính xác từ các cột đầu vào của `train.csv` và `test.csv`. Với dữ liệu nguồn, v3 thêm độ chênh tần suất, logit theo cặp và dự đoán từ LightGBM huấn luyện riêng trên nguồn.
- Tính target encoding trên 5 fold con ở hai mức làm mượt `25` và `200`.
- Residual XGBoost nhận logit `prior_highres` qua `base_margin`. Ba mô hình độc lập gồm XGBoost độ sâu 2, XGBoost độ sâu 3 và LightGBM độ sâu 2.
- Công thức `v3_plus_v2champ_w35` phối 65% logit từ ensemble v2, 17,5% từ residual XGBoost và 17,5% từ trung bình các mô hình độc lập.

## Kết quả lịch sử

Lượt chạy `51c9add59025` dùng cùng ba fold development và cùng holdout lịch sử với v2. Công thức được chốt theo OOF trước bước chấm holdout.

| Tổ hợp | OOF ROC AUC | Holdout ROC AUC |
| --- | ---: | ---: |
| V2 `bag_v2_prior_w50` | 0.948490 | 0.950380 |
| V3 `v3_plus_v2champ_w35` | **0.948616** | **0.950809** |

V3 thắng cả 3 fold so với v2, tăng `0.000126` OOF và `0.000429` holdout. [Bảng chọn mô hình](51c9add59025/selection.csv) · [Kết quả và công thức](51c9add59025/metrics.json) · [Báo cáo v3](../reports/Bao_cao_Artifact_Boost_v3.docx)

## Tái lập pipeline

[artifact_boost_v3.py](../artifact_boost_v3.py) định nghĩa đặc trưng và mô hình. Pipeline có trong [auc_artifacts_v3.py](../auc_artifacts_v3.py) và [notebook v3](../auc_artifacts_v3.ipynb). Repo có bảng điểm v3. Tái lập ensemble cần khôi phục các đầu vào sau theo đường dẫn tương đối từ gốc repo.

| Bước | Tệp đầu vào |
| --- | --- |
| Development và chọn công thức | `train.csv`, `test.csv`, `sample_submission.csv`, `auc_structured/f43d71936320/oof_predictions.csv`, `auc_maximize/cb09d91d9aab/holdout_predictions.npz`, `auc_artifacts_v2/6dcf561c452a/oof_predictions.npz` |
| Đặc trưng dữ liệu nguồn | `original_data/credit_card_fraud_2026.csv` |
| Chấm holdout | `lgb_v2_d2_holdout.npz`, `lgb_v2_d3_holdout.npz` và `xgb_v2_d3_holdout.npz` trong `auc_artifacts_v2/6dcf561c452a/` |
| Xuất tệp nộp bài | `submission_best_oof.csv` trong cả `auc_maximize/cb09d91d9aab/` và `auc_artifacts_v2/6dcf561c452a/` |

Pipeline chuẩn bị `base_margin` từ dự đoán của mô hình nền ngay cả với `--cv-only`. Nếu lượt chạy v2 sinh mã khác, `PRIOR_V2` trong script v3 cần trỏ tới thư mục dự đoán v2 trên cùng split lịch sử.

Sau khi cài thư viện theo README tổng và đặt đủ tệp, chọn lệnh chạy từ gốc repo.

```powershell
python auc_artifacts_v3.py --threads 4 --cv-only
python auc_artifacts_v3.py --threads 4 --full-seeds 2
```

`--cv-only` dừng sau bước chọn công thức. Lượt chạy đầy đủ chấm holdout, huấn luyện với hai seed và ghi kết quả vào `auc_artifacts_v3/<run_id>/`. Script sao chép `submission_best_oof.csv` của lượt chạy thành `submission_artifacts_v3.csv` ở gốc repo. Tùy chọn `--include-cat` thêm nhánh CatBoost và cần thư viện `catboost`.
