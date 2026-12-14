# Đánh giá Artifact Boost v4 sau tinh chỉnh

## Thiết kế đánh giá

Lượt chạy dùng cùng cách chia dữ liệu với v4 trước. Từ 699.960 dòng có nhãn, 559.968 dòng thuộc tập development và 139.992 dòng thuộc holdout. Dữ liệu được chia phân tầng với seed `42`. Ba fold development được dùng để chọn số vòng boosting và tổ hợp theo ROC AUC. Công thức được lưu trước khi chấm holdout.

Kaggle chấm `test.csv` theo ROC AUC từ nhãn được giữ trên hệ thống. Các số trong báo cáo này được đo trên `train.csv` đã chia tập. [Thể lệ chấm điểm S6E11](https://www.kaggle.com/competitions/playground-series-s6e11/overview/about-the-tabular-playground-series)

## Các lượt thử

- Trên fold đầu, mô hình logistic cộng tính đạt tối đa `0.947232` và Tabular ResNet đạt `0.948650`. V4 trước đạt `0.950095` trên fold này.
- Việc tìm kiếm trên đủ ba fold đã chấm 20 mốc số cây và 8 tổ hợp. Các ứng viên dùng LightGBM và XGBoost nông, target encoding 5 fold con cho giá trị chính xác và chữ số, cùng các bảng tần suất chỉ dùng đặc trưng đầu vào.
- Một nhóm ứng viên dùng thêm 20.000 dòng từ bộ dữ liệu gốc đã dùng trong v2/v3. Phép kiểm tra trùng toàn bộ đặc trưng với `train.csv` và `test.csv` cho kết quả 0 dòng trùng. [Bộ dữ liệu nguồn công khai](https://www.kaggle.com/datasets/uditjain13/credit-card-fraud-detection-2026)
- Tổ hợp được chọn dùng trung bình logit của 7 mô hình thành phần. Trong mỗi lần fit, các giao dịch có `merchant_risk_score` thấp hơn mức nhỏ nhất của fraud trong tập fit được xếp sau phần còn lại. [Phân tích vùng rủi ro thấp trên Kaggle](https://www.kaggle.com/competitions/playground-series-s6e11/writeups/2nd-place-solution)

| Tổ hợp | OOF ROC AUC |
| --- | ---: |
| V4 trước | 0.948644 |
| Bốn mô hình nông, có ngưỡng rủi ro thấp | 0.949436 |
| Bảy mô hình | 0.949442 |
| Bảy mô hình, có ngưỡng rủi ro thấp | **0.949592** |

Tổ hợp được chọn tăng `0.000948` OOF ROC AUC so với v4 trước và thắng cả 3/3 fold. Mức tăng theo thứ tự là `0.000751`, `0.001257` và `0.000831`.

## Kết quả trên cùng holdout

| Mô hình | ROC AUC | Chênh lệch của v4 tinh chỉnh |
| --- | ---: | ---: |
| LightGBM v2 độ sâu 2 chạy lại | 0.947399 | +0.000683 |
| LightGBM v3 độ sâu 2 chạy lại | 0.947524 | +0.000558 |
| V4 trước | 0.948211 | −0.000129 |
| V4 tinh chỉnh | **0.948082** | |

V4 tinh chỉnh vượt hai mô hình LightGBM chạy lại. Mức tăng OOF chưa lặp lại khi so với v4 trước trên holdout. Ngưỡng rủi ro học từ development là `13.1`. Có 2.535 giao dịch holdout dưới ngưỡng này và cả 2.535 đều có nhãn không gian lận.

Các ensemble v2/v3 lịch sử được báo cáo lần lượt đạt `0.948490` và `0.948616` OOF, cùng `0.950380` và `0.950809` trên holdout lịch sử. Để so sánh trực tiếp với hai ensemble đó cần khôi phục split và các tệp dự đoán trung gian của lượt chạy cũ.

Tổ hợp cuối được huấn luyện lại trên toàn bộ 699.960 dòng có nhãn. Tệp `auc_artifacts_v4_tuned/submission_artifacts_v4_tuned.csv` có 299.984 dòng, đúng thứ tự `id` của `test.csv` và mọi điểm nằm trong `[0, 1]`.

## Chạy lại

```powershell
python auc_artifacts_v4_tune.py --device cuda --source ../auc_experiments/original_fraud_2026.zip
python auc_artifacts_v4_tune.py --legacy-controls --threads 3 --source ../auc_experiments/original_fraud_2026.zip
```

`--source` nhận đường dẫn đến CSV hoặc ZIP chứa dữ liệu nguồn. Có thể dùng `--device cpu` khi chạy không có GPU. Kết quả được ghi trong thư mục `auc_artifacts_v4_tuned`.
