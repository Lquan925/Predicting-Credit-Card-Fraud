# Artifact Boost v5

## Điểm Kaggle đã quan sát

Điểm v3 được đọc từ ảnh nộp bài trong báo cáo PDF. Điểm v4 và v5 lấy từ ảnh các lượt nộp sau hạn trên Kaggle.

| Tệp nộp | Private ROC AUC | Public ROC AUC |
| --- | ---: | ---: |
| V3 | 0.94722 | 0.95052 |
| V4 | 0.94657 | 0.94966 |
| V4 tinh chỉnh | 0.94659 | 0.95066 |
| V5 | **0.94776** | **0.95092** |

V5 tăng `0.00054` Private và `0.00040` Public so với v3. So với v4 tinh chỉnh, mức tăng lần lượt là `0.00117` và `0.00026`.

## Thiết kế và kiểm định

- Huấn luyện mới mô hình nền logistic có regularization trên target encoding làm mượt, spline của các cột số, đặc trưng chữ số và tần suất. Các thống kê có nhãn được tính trong phần fit của mỗi fold. Mỗi dòng huấn luyện nhận target encoding từ các fold con còn lại.
- Bổ sung tần suất xuất hiện cùng nhau của các cặp đặc trưng trong bộ dữ liệu nguồn, chẳng hạn `velocity_score` và `merchant_risk_score`. Lượt chạy kiểm tra trùng toàn bộ đặc trưng với dữ liệu cuộc thi và giữ lại đủ 20.000 dòng nguồn. [Bộ dữ liệu nguồn](https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026)
- LightGBM và XGBoost độ sâu 2 học phần hiệu chỉnh trên logit của mô hình nền. Các công thức được chấm trên ba fold development của split seed `42`. Công thức đã chọn được lưu trước bước chấm holdout 139.992 dòng. Điểm xuất là sigmoid của logit cuối cho từng dòng. [Thử nghiệm độc lập về GLM và residual boosting trên S6E11](https://www.organokov.com/blog/credit-card-fraud-honest-cv)

Tổ hợp được chốt lấy 20% logit từ logistic, 40% từ residual LightGBM và 40% từ residual XGBoost. Hai mô hình residual đều dùng 650 cây. V5 tăng OOF ROC AUC so với v4 tinh chỉnh lần lượt `0.000969`, `0.000241` và `0.001393` trên ba fold. [Công thức và bảng điểm development](../auc_artifacts_v5/selection_before_holdout.json)

## Kết quả nội bộ trên cùng split seed 42

| Mô hình | OOF ROC AUC | Holdout ROC AUC |
| --- | ---: | ---: |
| V4 | 0.948644 | 0.948211 |
| V4 tinh chỉnh | 0.949592 | 0.948082 |
| V5, công thức đã chốt | **0.950478** | **0.949173** |

V5 tăng `0.000886` OOF và `0.001090` holdout so với v4 tinh chỉnh. Riêng logistic của v5 đạt `0.949260` trên holdout. Tệp nộp bài dùng công thức đã chốt trên development. [Bảng điểm đầy đủ](../auc_artifacts_v5/metrics.json)

## Tái lập

```powershell
python auc_artifacts_v5.py --device cuda --threads 5 --source ../auc_experiments/original_fraud_2026.zip --full-seeds 2
```

`--source` nhận CSV hoặc ZIP của bộ dữ liệu gốc. `--device cpu` chạy XGBoost trên CPU. Thư mục `auc_artifacts_v5/` chứa công thức được chọn trước holdout, bảng điểm và dự đoán validation có `id` để ghép đúng dòng khi đối chiếu về sau.

Tệp nộp bài lấy trung bình logit từ hai lượt huấn luyện trên toàn bộ 699.960 dòng có nhãn. Đã kiểm tra đủ 299.984 `id` theo đúng thứ tự `test.csv`, với các điểm hữu hạn trong khoảng `[0, 1]`. [CSV v5](../auc_artifacts_v5/submission_artifacts_v5.csv)
