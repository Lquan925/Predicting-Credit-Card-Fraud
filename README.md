# Predicting Credit Card Fraud

Repo chứa các thử nghiệm phát hiện giao dịch thẻ tín dụng gian lận cho cuộc thi **Kaggle Playground Series S6E11**. Dự án đi từ LightGBM trên dữ liệu gốc đến Artifact Boost, một nhóm mô hình khai thác giá trị lặp, chữ số thập phân và tần suất trong dữ liệu tổng hợp. Kaggle dùng **ROC AUC** để đánh giá khả năng xếp giao dịch gian lận cao hơn giao dịch bình thường. [Trang cuộc thi](https://www.kaggle.com/competitions/playground-series-s6e11)

## Dữ liệu và tệp nộp bài

| Tệp | Vai trò |
| --- | --- |
| `train.csv` | 699.960 giao dịch có nhãn `is_fraud`, trong đó 11.689 giao dịch gian lận, khoảng 1,67%. |
| `test.csv` | 299.984 giao dịch cần dự đoán. |
| `submission_*.csv` | Mỗi `id` trong `test.csv` có một điểm `is_fraud` trong khoảng `[0, 1]`. |

## Cấu trúc dự án

| Thành phần | Nội dung |
| --- | --- |
| [data_report.ipynb](data_report.ipynb) | Phân tích dữ liệu ban đầu. |
| [baseline.py](baseline.py), [train_fe_v1.py](train_fe_v1.py), [train_fe_v2.py](train_fe_v2.py) | Baseline LightGBM và thử nghiệm đặc trưng nghiệp vụ. |
| [features_clean.py](features_clean.py) và các script `*10fold*.py` | Các thử nghiệm LightGBM, XGBoost, CatBoost và mạng neural trên 10 fold. |
| [Artifact Boost v2](auc_artifacts_v2/README.md) | Target encoding theo giá trị chính xác và phối hợp LightGBM, XGBoost với mô hình nền. |
| [Artifact Boost v3](auc_artifacts_v3/README.md) | Bổ sung tần suất không nhãn, tín hiệu từ dữ liệu nguồn và residual XGBoost. |
| [Artifact Boost v4](auc_artifacts_v4.py) | Bổ sung mật độ giá trị lân cận, phần dư của `velocity_score` và các tổ hợp cờ rủi ro. |
| [V4 tinh chỉnh](reports/Bao_cao_Artifact_Boost_v4_tuning.md) | Chọn số cây, trọng số lớp và tổ hợp LightGBM/XGBoost theo ROC AUC. |
| [Artifact Boost v5](reports/Bao_cao_Artifact_Boost_v5.md) | Logistic làm nền cho các cây residual và thêm đặc trưng tần suất theo cặp từ dữ liệu nguồn. |

## Kết quả ROC AUC

### Leaderboard Kaggle

| Phiên bản | Private ROC AUC | Public ROC AUC |
| --- | ---: | ---: |
| V3 | 0.94722 | 0.95052 |
| V4 | 0.94657 | 0.94966 |
| V4 tinh chỉnh | 0.94659 | 0.95066 |
| [V5](auc_artifacts_v5/submission_artifacts_v5.csv) | **0.94776** | **0.95092** |

V5 tăng Private ROC AUC `0.00054` so với v3 và `0.00117` so với v4 tinh chỉnh. Điểm được ghi từ các lượt nộp sau hạn trên Kaggle. [Báo cáo v5](reports/Bao_cao_Artifact_Boost_v5.md)

### Các ensemble lịch sử

V2 và v3 dùng chung split lịch sử gồm 559.968 dòng development chia thành 3 fold và 139.992 dòng holdout. OOF được tính từ các dự đoán ngoài fold trên development.

| Phiên bản | OOF | Holdout lịch sử |
| --- | ---: | ---: |
| [V2](auc_artifacts_v2/6dcf561c452a/metrics.json) | 0.948490 | 0.950380 |
| [V3](auc_artifacts_v3/51c9add59025/metrics.json) | **0.948616** | **0.950809** |

### Thử nghiệm với split seed 42

Các lượt v4 và v5 dùng cùng split seed `42`. Hai mốc LightGBM v2/v3 trong bảng là các mô hình độ sâu 2 được huấn luyện lại riêng trên split này.

| Mô hình | OOF, 3 fold | Holdout, 139.992 dòng |
| --- | ---: | ---: |
| [LightGBM v2 chạy lại](auc_artifacts_v4_tuned/legacy_holdout.json) | — | 0.947399 |
| LightGBM v3 chạy lại | — | 0.947524 |
| [V4](auc_artifacts_v4/metrics.json) | 0.948644 | 0.948211 |
| [V4 tinh chỉnh](auc_artifacts_v4_tuned/metrics.json) | 0.949592 | 0.948082 |
| [V5](auc_artifacts_v5/metrics.json) | **0.950478** | **0.949173** |

V4 tinh chỉnh thắng 3/3 fold và tăng `0.000948` OOF ROC AUC so với v4. Trên holdout, v4 đạt điểm cao hơn `0.000129`. Các bảng ghi điểm đánh giá nội bộ từ dữ liệu có nhãn trong `train.csv`. Kaggle chấm `test.csv` bằng nhãn giữ trên hệ thống.

V5 tăng `0.000886` OOF và `0.001090` holdout so với v4 tinh chỉnh. [Lệnh tái lập v5](reports/Bao_cao_Artifact_Boost_v5.md)

## Chạy từ gốc repo

Tải `train.csv` và `test.csv` từ trang cuộc thi, đặt ở gốc repo, rồi cài thư viện Python và chọn pipeline cần chạy. [Dữ liệu Kaggle S6E11](https://www.kaggle.com/competitions/playground-series-s6e11/data)

```powershell
python -m pip install numpy pandas scipy scikit-learn lightgbm xgboost joblib threadpoolctl
python baseline.py
python auc_artifacts_v4.py --threads 6
python auc_artifacts_v4_tune.py --threads 5
```

Hai script v4 hỗ trợ `--data-dir`, `--output-dir` và `--cv-only`. Dùng `--cv-only` khi chỉ cần kết quả development và công thức được chọn. Lượt v4 tinh chỉnh trong bảng có thử ứng viên dùng dữ liệu nguồn qua `--source`; xem lệnh tái lập đầy đủ trong báo cáo. [Báo cáo v4 tinh chỉnh](reports/Bao_cao_Artifact_Boost_v4_tuning.md)

Các pipeline ensemble v2/v3 dùng thêm checkpoint, dự đoán từ các lượt trước và `sample_submission.csv`. Danh sách tệp theo từng bước nằm trong [README v2](auc_artifacts_v2/README.md) và [README v3](auc_artifacts_v3/README.md).

## Tệp dự đoán

- [Baseline](submission_baseline.csv)
- [V4](auc_artifacts_v4/submission_artifacts_v4.csv)
- [V4 tinh chỉnh](auc_artifacts_v4_tuned/submission_artifacts_v4_tuned.csv)
- [V5](auc_artifacts_v5/submission_artifacts_v5.csv)
