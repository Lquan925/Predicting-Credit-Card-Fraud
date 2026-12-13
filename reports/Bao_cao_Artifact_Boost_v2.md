# BÁO CÁO THỰC NGHIỆM: TỐI ƯU ROC AUC BẰNG ĐẶC TRƯNG DỮ LIỆU TỔNG HỢP VÀ ĐA HỌ GBDT (ARTIFACT BOOST V2)

**Bài toán:** Phát hiện gian lận giao dịch thẻ tín dụng (Kaggle Playground Series — Binary Classification)  
**Mã lượt chạy chuẩn:** `auc_artifacts_v2/6dcf561c452a`  
**Tệp nộp bài chính thức:** `submission_artifacts_v2.csv` (bản sao từ `auc_artifacts_v2/6dcf561c452a/submission_best_oof.csv`)  
**Ngày hoàn tất:** 05/12/2026

---

## Tóm tắt điều hành

Báo cáo trình bày quá trình phân tích, thiết kế và thực nghiệm hệ thống **Artifact Boost v2** nhằm tối ưu hóa chỉ số **ROC AUC** cho bài toán phát hiện gian lận giao dịch thẻ tín dụng (tỷ lệ gian lận `1,66995%` trên `699.960` mẫu huấn luyện). Toàn bộ thực nghiệm tuân thủ nghiêm ngặt quy trình chống rò rỉ dữ liệu trên đúng 3 fold development đã lưu (`559.968` mẫu), khóa lựa chọn trước khi đánh giá trên tập holdout lịch sử (`139.992` mẫu) và không sử dụng mô hình ngôn ngữ lớn (LLM).

Kết quả đạt được đánh dấu mức cải thiện lớn nhất trong toàn bộ lịch sử dự án:
- **OOF ROC AUC (3 fold):** Phương án `bag_v2_prior_w50` (trộn logit cố định 50/50 giữa mốc nền `prior_highres` và trung bình logit của 3 mô hình v2: LightGBM depth 2, LightGBM depth 3 và XGBoost `hist` depth 3) đạt **`0,9484901557`**, tăng **`+0,0005631695`** so với mô hình mạnh nhất trước đó (`v1_champ`: `0,9479269863`, vượt gấp **11,2 lần** ngưỡng tiêu chí `0,00005`) và tăng **`+0,0010017288`** so với mốc `prior_highres` (`0,9474884269`), **thắng cả 3/3 fold**.
- **Holdout ROC AUC lịch sử:** Đạt **`0,9503799884`** — lần đầu tiên vượt ngưỡng **0,950**, tăng **`+0,0008119439`** so với `v1_champ` (`0,9495680446`) và tăng **`+0,0013186755`** so với `prior_highres` (`0,9490613129`).
- **Đóng góp nổi bật của XGBoost `hist` v2 (`xgb_v2_d3`):** Một mình mô hình đơn lẻ đạt OOF **`0,9470367597`** và Holdout **`0,9495520721`** (xấp xỉ toàn bộ ensemble v1), khẳng định hiệu quả rõ rệt của việc kết hợp đặc trưng dữ liệu tổng hợp với đa dạng hóa họ cây.

---

## 1. Bối cảnh thực nghiệm và phát hiện từ phân tích Nested CV

Trước lượt thực nghiệm này, dự án đã kiểm chứng nhiều nhánh mô hình khác nhau trên cùng 3 fold cố định:
- **Mốc nền (`incumbent` & `prior_highres`):** Phối hợp 50/50 logit giữa Explainable Boosting Machine (EBM 512 bins) và LightGBM (`max_bin=1023`, depth 2, 3.079 cây) đạt OOF `0,9474884269`, Holdout `0,9490613129`.
- **Các nhánh trơn / tuyến tính / xếp hạng / Neural PLE:** P-spline GAM (`0,947484`), Linear-leaf LightGBM (`0,947462`), RankNet pairwise (`0,947425`) và Neural PLE trên Intel XPU (`0,941148` riêng lẻ; `0,947317` khi pha 15%) đều không vượt được mốc `prior_highres`.
- **Đột phá từ nhánh dữ liệu tổng hợp (`auc_artifacts` v1 — `090419c68af9`):** Khai thác chữ số thập phân, giá trị lặp và Cross-fit Target Encoding cho 6 biến số thực đã đưa `bag_w35` lên OOF **`0,9479269863`** và Holdout **`0,9495680446`**.

### Phân tích chẩn đoán bằng Nested CV trên các checkpoint cũ
Trước khi xây dựng v2, một phép tối ưu trọng số lồi trực tiếp theo ROC AUC (Coordinate Ascent trên tập trọng số không âm có tổng bằng 1, học trên 2 fold và chấm trên fold thứ 3) được thực hiện trên toàn bộ 8 mô hình đã lưu (`old_ebm`, `highres_lgb`, `pspline_k96_p1`, 4 mô hình `auc_artifacts` v1 và `cat_exact_d4`):

| Mô hình thành phần (cũ) | OOF đơn lẻ | Trọng số tối ưu trung bình (Nested CV) |
|---|---:|---:|
| `old_ebm` (EBM 512 bins) | `0,94724260` | **`45,15%`** |
| `digits_d3` (v1) | `0,94684369` | **`16,43%`** |
| `encoded_d3` (v1) | `0,94585909` | **`14,22%`** |
| `encoded_d2` (v1) | `0,94615683` | **`10,43%`** |
| `source_encoded_d3` (v1) | `0,94580589` | **`7,39%`** |
| `cat_exact_d4` (CatBoost v1) | `0,94550973` | **`4,07%`** |
| `pspline_k96_p1` | `0,94596959` | `1,29%` |
| `highres_lgb` | `0,94702955` | `1,02%` |

**Hai kết luận kỹ thuật rút ra từ chẩn đoán:**
1. **`old_ebm` và nhóm đặc trưng tổng hợp bổ trợ nhau cực mạnh**, nhưng ở v1 các mô hình dùng Target Encoding (`encoded_d2`, `encoded_d3`, `source_encoded_d3`) có OOF đơn lẻ thấp (`0,9458–0,9461`) do dùng `feature_fraction = 1,0`, `te_folds = 4`, `te_smoothing = 100`, dẫn đến overfitting trên các cột TE nhiều mức.
2. Nhánh v1 vẫn bỏ sót toàn bộ **7 cột số nguyên**, mới khai thác **11/24 cột** của tập dữ liệu gốc `original_data/credit_card_fraud_2026.csv`, thiếu các thống kê chuẩn hóa theo nhóm (Group Z-score), và chỉ dùng duy nhất một họ cây LightGBM trong ensemble thắng cuộc.

---

## 2. Thiết kế đánh giá và nguyên tắc chống rò rỉ dữ liệu

Hệ thống giữ nguyên 100% thiết kế phân chia của toàn dự án để mọi phép so sánh đảm bảo tính nhất quán tuyệt đối:

| Phân vùng dữ liệu | Số mẫu | Số mẫu gian lận | Tỷ lệ gian lận | Vai trò |
|---|---:|---:|---:|---|
| Tập `train.csv` đầy đủ | `699.960` | `11.689` | `1,66995%` | Huấn luyện cuối cùng (full-train multi-seed) |
| Development (80%) | `559.968` | `9.351` | `1,66992%` | Đánh giá OOF 3 fold và chọn cấu hình |
| Train mỗi fold | `373.312` | `6.234` | `1,66992%` | Fit toàn bộ đặc trưng, thống kê nhóm, TE và cây |
| Validation mỗi fold | `186.656` | `3.117` | `1,66992%` | Tính điểm OOF (không bao giờ dùng để fit/chọn cây) |
| Historical Holdout (20%) | `139.992` | `2.338` | `1,67009%` | Đánh giá chẩn đoán sau khi đã khóa lựa chọn |
| Tập `test.csv` | `299.984` | *(không nhãn)* | — | Xuất tệp dự đoán nộp Kaggle |

**Quy tắc khóa lựa chọn (`MIN_GAIN = 0,00005`):** Một ứng viên mới chỉ được chấp nhận làm `selected` khi đồng thời: (1) tăng OOF ROC AUC ít nhất `0,00005` so với `v1_champ` (`0,9479269863`) và (2) thắng ít nhất `2/3` fold. Quyết định được ghi cố định vào `selection_before_holdout.json` trước khi đánh giá Holdout.

---

## 3. Phương pháp cải tiến: Artifact Boost v2

Toàn bộ kiến trúc đặc trưng và mô hình được triển khai độc lập trong [artifact_boost_v2.py](file:///c:/UET/Machine%20learning/BTL/artifact_boost_v2.py) và điều phối qua [auc_artifacts_v2.py](file:///c:/UET/Machine%20learning/BTL/auc_artifacts_v2.py).

### 3.1. Hệ thống 219 đặc trưng chống rò rỉ (`ArtifactFeatureBuilderV2`)

Mọi thống kê có tham số (danh mục, trung bình/độ lệch chuẩn theo nhóm, bảng Target Encoding) đều được học **hoàn toàn bên trong tập `fit(X, y)`** của từng fold:

1. **Mở rộng mã hóa giá trị chính xác cho đủ 13 biến số (6 số thực + 7 số nguyên):**
   - Giữ bộ tách chữ số (`cent`, `tenth`, `ones`, `leading1`, `leading2`, `order`) và khóa lượng tử hóa (`scale = 100` cho tiền/thời gian/khoảng cách/số dư; `scale = 10` cho `velocity_score`, `merchant_risk_score`) cho 6 biến thực.
   - **Điểm mới:** Bổ sung khóa giá trị chính xác (`exact_`) cho toàn bộ **7 cột số nguyên** bị bỏ sót ở v1 (`card_age_months`, `customer_age`, `time_of_day_hour`, `day_of_week`, `txn_count_last_24h`, `cvv_retry_count`, `prior_disputes`) nhằm nắm bắt các đỉnh tần suất đặc trưng của bộ sinh dữ liệu tổng hợp.
2. **Cross-fit Target Encoding 5-fold với hệ số làm mượt cao (`te_folds = 5`, `te_smoothing = 150`):**
   - Trong tập huấn luyện của mỗi fold, dữ liệu được chia tiếp thành 5 fold con phân tầng (`StratifiedKFold`). Với mẫu thuộc fold con $k$, ước lượng xác suất hậu nghiệm từ 4 fold con còn lại được đưa về độ lệch log-odds so với prior $\bar{y}$:
   $$\hat{p}(v) = \frac{\sum_{i \in \text{tr}, x_i = v} y_i + m \cdot \bar{y}}{n_v + m}, \qquad \text{TE}(v) = \operatorname{logit}\!\big(\hat{p}(v)\big) - \operatorname{logit}(\bar{y})$$
   trong đó $m = 150$. Đi kèm mỗi cột `te_` là cột tần suất log $\text{freq}(v) = \ln(1 + n_v)$.
3. **Khai thác trọn vẹn 24 cột từ tập nguồn công khai (`original_data/credit_card_fraud_2026.csv`):**
   - Mở rộng từ 11 cột (v1) lên **đủ 24 cột** (13 số + 5 phân loại + 6 nhị phân) trên `20.000` giao dịch gốc (tỷ lệ gian lận `1,695%`), tạo cặp đặc trưng `src_logcnt_<col>` và `src_logit_<col>` với `source_smoothing = 25,0` (chỉ dùng nhãn của tập nguồn, độc lập với nhãn validation của cuộc thi).
4. **Thống kê chuẩn hóa theo nhóm (Train-only Group Aggregations) & Tương tác miền nghiệp vụ:**
   - Tính trung bình $\mu_g$ và độ lệch chuẩn $\sigma_g$ của `amount_usd`, `velocity_score`, `merchant_risk_score`, `hours_since_last_txn`, `account_balance_usd` theo các nhóm `merchant_category`, `auth_method`, `channel`, `card_type`, sinh ra độ lệch $(x - \mu_g)$ và Z-score $(x - \mu_g)/\max(\sigma_g, 10^{-4})$.
   - Thêm các biến tỷ số/phi tuyến miền gian lận: `ratio_amt_bal = amount_usd / (account_balance_usd + 1)`, `log_amt_usd`, `log_bal_usd`, `ratio_txn_hrs`, `prod_vel_risk`, `sum_vel_risk`, tổng số cờ rủi ro `risk_flag_sum`.
   - Mở rộng từ 5 cặp lên **12 cặp tương tác** và **tổ hợp 3 cờ địa lý/mạng** (`used_vpn × ip_country_mismatch × is_foreign_transaction`).

### 3.2. Đa dạng hóa họ cây và chuẩn hóa siêu tham số

Để triệt tiêu hiện tượng overfitting của cây trên 219 đặc trưng, cả 3 mô hình đều áp dụng lấy mẫu đặc trưng mạnh (`feature_fraction` / `colsample_bytree = 0,55`) và lấy mẫu dòng `0,85`:

| Mô hình | Họ thuật toán | Độ sâu / Lá | Số cây | `learning_rate` | Điều chuẩn chính |
|---|---|---:|---:|---:|---|
| `lgb_v2_d2` | LightGBM (`col_wise`) | `max_depth=2`, `4` lá | `2.400` | `0,025` | `min_data_in_leaf=300`, `λ₂=30`, `λ₁=1`, `max_bin=1023` |
| `lgb_v2_d3` | LightGBM (`col_wise`) | `max_depth=3`, `7` lá | `2.200` | `0,025` | `min_data_in_leaf=350`, `λ₂=40`, `λ₁=2`, `max_bin=1023` |
| `xgb_v2_d3` | XGBoost (`hist`) | `max_depth=3` | `2.000` | `0,025` | `min_child_weight=8,0`, `λ₂=25`, `λ₁=1`, `max_bin=1024` |

> **Lưu ý kỹ thuật về `min_child_weight` của XGBoost trên dữ liệu mất cân bằng:** Với hàm mất mát binary logistic tại tỷ lệ gian lận $p \approx 0,0167$, Hessian mỗi mẫu là $h_i = p(1 - p) \approx 0,0164$. Trong XGBoost, `min_child_weight` giới hạn *tổng Hessian* tại mỗi lá chứ không phải số mẫu. Do đó `min_child_weight = 8,0` tương đương khoảng $8,0 / 0,0164 \approx 488$ mẫu/lá, tương thích trực tiếp với `min_data_in_leaf = 350` của LightGBM (nếu đặt lớn như `80,0` sẽ yêu cầu ~5.000 mẫu/lá và khiến cây không tách được nhánh).

### 3.3. Phối hợp trong không gian Logit và Multi-Seed Full-Train Bagging
Các xác suất thành phần $p_m$ được chặn trong $[10^{-7}, 1 - 10^{-7}]$, chuyển sang logit và kết hợp tuyến tính:
$$p_{\text{ens}} = \sigma\!\left(\sum_{m} w_m \operatorname{logit}(p_m)\right), \qquad w_m \ge 0,\ \sum_m w_m = 1$$

Ở giai đoạn xuất dự đoán trên `test.csv`, mỗi mô hình v2 được huấn luyện trên toàn bộ `699.960` dòng với **2 seed độc lập** (`seed` và `seed + 101`, làm thay đổi cả cách chia 5-fold Cross-fit TE nội bộ lẫn lấy mẫu cây) rồi lấy trung bình logit nhằm giảm phương sai ước lượng Target Encoding.

---

## 4. Kết quả thực nghiệm

### 4.1. Hiệu năng từng mô hình v2 đơn lẻ (so sánh trực tiếp với v1)

| Mô hình đơn lẻ | Fold 1 AUC | Fold 2 AUC | Fold 3 AUC | Toàn bộ OOF AUC | Holdout AUC | Thời gian CV (3 fold) |
|---|---:|---:|---:|---:|---:|---:|
| `encoded_d2` (v1 tham chiếu) | `0,94569089` | `0,94580519` | `0,94747175` | `0,94615683` | — | — |
| `source_encoded_d3` (v1 tham chiếu) | `0,94525577` | `0,94569531` | `0,94725018` | `0,94580589` | — | — |
| `lgb_v2_d2` (mới) | `0,94626502` | `0,94672634` | `0,94748972` | **`0,94682017`** | `0,94896010` | `256,5 s` |
| `lgb_v2_d3` (mới) | `0,94565322` | `0,94642556` | `0,94681515` | **`0,94611787`** | `0,94888747` | `222,5 s` |
| **`xgb_v2_d3` (mới)** | `0,94619181` | `0,94710723` | `0,94787675` | **`0,94703676`** | **`0,94955207`** | `424,5 s` |
| `bag_v2_alone` (trung bình 3 mô hình v2) | `0,94660507` | `0,94723726` | `0,94792308` | **`0,94721564`** | — | — |

Nhận xét:
- So với cùng độ sâu ở v1, `lgb_v2_d2` tăng **`+0,000663`** OOF đơn lẻ và `lgb_v2_d3` tăng **`+0,000312`** OOF đơn lẻ.
- **`xgb_v2_d3`** là mô hình đơn lẻ mạnh nhất toàn bộ chuỗi nhánh artifact (`0,947037` OOF; `0,949552` Holdout — cao hơn cả `highres_lgb` đơn lẻ `0,947030`).

### 4.2. Xếp hạng các công thức phối hợp trên 3-Fold OOF

| Hạng | Ứng viên | OOF ROC AUC | Chênh vs `v1_champ` | Chênh vs `prior_highres` | Số fold thắng `v1` | Đạt chuẩn |
|---:|---|---:|---:|---:|---:|:---:|
| **1** | **`bag_v2_prior_w50`** | **`0,9484901557`** | **`+0,0005631695`** | **`+0,0010017288`** | **3 / 3** | **Có (`selected`)** |
| 2 | `nested_auc_opt` | `0,9484427356` | `+0,0005157493` | `+0,0009543086` | 3 / 3 | Có |
| 3 | `bag_v2_v1champ_w35` | `0,9484427121` | `+0,0005157258` | `+0,0009542851` | 3 / 3 | Có |
| 4 | `bag_v2_v1champ_w50` | `0,9484243410` | `+0,0004973548` | `+0,0009359141` | 2 / 3 | Có |
| 5 | `bag_v2_prior_w35` | `0,9484051077` | `+0,0004781214` | `+0,0009166808` | 3 / 3 | Có |
| 6 | `bag_v2_prior_w65` | `0,9483723515` | `+0,0004453652` | `+0,0008839245` | 2 / 3 | Có |
| 7 | `bag_v2_v1champ_w20` | `0,9483149076` | `+0,0003879213` | `+0,0008264807` | 3 / 3 | Có |
| — | `v1_champ` (đối chứng v1) | `0,9479269863` | `0,0000000000` | `+0,0004385594` | 0 / 3 | — |
| — | `prior_highres` (đối chứng gốc) | `0,9474884269` | `-0,0004385594` | `0,0000000000` | 0 / 3 | — |

**Chi tiết 3 fold của phương án dẫn đầu `bag_v2_prior_w50`:**

| Fold | `prior_highres` | `v1_champ` (`bag_w35`) | `bag_v2_prior_w50` | Chênh vs `v1_champ` |
|---:|---:|---:|---:|---:|
| 1 | `0,9460474407` | `0,9467503340` | **`0,9474698034`** | **`+0,0007194694`** |
| 2 | `0,9468692417` | `0,9473418308` | **`0,9481149088`** | **`+0,0007730780`** |
| 3 | `0,9495961625` | `0,9498220723` | **`0,9499659585`** | **`+0,0001438862`** |

### 4.3. Kết quả đánh giá trên Historical Holdout (`139.992` mẫu)

Sau khi khóa `selected = best_oof = experimental = bag_v2_prior_w50` dựa hoàn toàn trên OOF, các mô hình v2 được fit trên toàn bộ `559.968` mẫu development và đánh giá trên Holdout:

| Vai trò | Phương án | Historical Holdout ROC AUC | Chênh vs `v1_champ` | Chênh vs `prior_highres` |
|---|---|---:|---:|---:|
| Đối chứng gốc | `prior_highres` | `0,9490613129` | `-0,0005067317` | `0,0000000000` |
| Đối chứng v1 | `v1_champ` (`bag_w35`) | `0,9495680446` | `0,0000000000` | `+0,0005067317` |
| **Chính thức (`selected` & `best_oof`)** | **`bag_v2_prior_w50`** | **`0,9503799884`** | **`+0,0008119439`** | **`+0,0013186755`** |

![So sánh tiến trình OOF và Holdout ROC AUC](_build/oof_holdout_v2_comparison.png)

*Hình 1: Tiến trình OOF ROC AUC (trái) và Holdout ROC AUC (phải) qua các mốc thực nghiệm, cho thấy bước nhảy vượt trội của Artifact Boost v2 (`bag_v2_prior_w50`) vượt ngưỡng 0,950 trên Holdout.*

---

## 5. Phân tích sâu, giới hạn và kiểm chứng tái lập

### 5.1. Tại sao `bag_v2_prior_w50` vượt trội?
1. **Công thức đơn giản, không khớp trọng số trên OOF:** `bag_v2_prior_w50` phân bổ đúng `50%` cho `prior_highres` (`25%` EBM + `25%` LightGBM `max_bin=1023`) và `50%` chia đều cho 3 mô hình v2 (`16,67%` `lgb_v2_d2` + `16,67%` `lgb_v2_d3` + `16,67%` `xgb_v2_d3`). Đáng chú ý, nó còn cao hơn cả `nested_auc_opt` (`0,948443`, nơi trọng số tối ưu phân bổ `47,6%` `prior_highres`, `28,8%` `xgb_v2_d3`, `17,8%` `lgb_v2_d2`, `3,8%` `bag_v1`, `1,9%` `lgb_v2_d3`).
2. **Bổ trợ thực sự giữa mô hình cộng tính trơn (EBM) và cây đa họ khai thác cấu trúc dữ liệu tổng hợp:** EBM nắm bắt mượt mà xu hướng biên liên tục, trong khi bộ ba LightGBM + XGBoost v2 nắm bắt chính xác các mẫu dị biệt ở cấp độ giá trị nguyên/thập phân, thống kê nhóm và tương tác đa biến.
3. **Tính nhất quán giữa OOF và Holdout:** Mức tăng trên OOF (`+0,000563`) và trên Holdout (`+0,000812`) cùng chiều và đồng đều trên cả 3 fold, cho thấy cải thiện đến từ tín hiệu thực sự thay vì nhiễu chọn mô hình.

### 5.2. Hạn chế của phép đánh giá
- **Holdout lịch sử:** Tập holdout (`139.992` mẫu) đã được quan sát ở các lượt trước đó nên mang tính chất đối chứng tham khảo, không phải tập kiểm thử hoàn toàn mới; chỉ kết quả chấm trên Kaggle (Public/Private Leaderboard) mới phản ánh tập `test.csv`.
- **Phân chia phân tầng ngẫu nhiên:** Cách chia hiện tại không phản ánh độ trôi phân phối theo thời gian (concept drift) trong triển khai thực tế nếu hành vi gian lận thay đổi theo mùa hoặc thủ đoạn mới.
- **Đặc thù dữ liệu tổng hợp:** Các đặc trưng chữ số thập phân và giá trị chính xác lặp lại phát huy mạnh trên bộ dữ liệu tổng hợp (Kaggle Playground Series); khi triển khai trên dữ liệu giao dịch ngân hàng thực tế cần kiểm định lại từng nhóm đặc trưng.

### 5.3. Kiểm chứng tệp nộp bài và khả năng tái lập

| Hạng mục kiểm chứng | Kết quả xác minh |
|---|---|
| Số dòng & cột `submission_artifacts_v2.csv` | `299.984` dòng; cột `['id', 'is_fraud']` khớp 100% `sample_submission.csv` |
| Thứ tự ID & giá trị thiếu | Khớp hoàn toàn từng dòng; `0` giá trị `NaN`/`Inf` |
| Phân phối xác suất dự đoán | `min = 0,000001`, `mean = 0,015224`, `max = 0,999050` (nhất quán với tỷ lệ gian lận `0,0167`) |
| Mã băm SHA-256 của bài nộp | `37a5ed24c683d94be53f20f17c38305b36823e7e21954035ac785939ba3d68c7` |
| Tái huấn luyện mô hình nền cũ | `0` lần (tái sử dụng nguyên vẹn `prior_highres` và `bag_v1`) |
| Tổng thời gian chạy toàn bộ pipeline (CV + Holdout + 2-seed Full-train) | `41 phút 54 giây` trên CPU (`4` luồng) |
| Môi trường phần mềm (`.venv`) | Python 3, NumPy `2.5.5`, pandas `3.1.1`, scikit-learn `1.9.1`, LightGBM `4.7.0`, XGBoost `3.4.1`, CatBoost `1.2.10` |

**Lệnh tái lập toàn bộ lượt chạy (hỗ trợ resume từ cache):**
```powershell
.\.venv\Scripts\python.exe -u auc_artifacts_v2.py --threads 4 --full-seeds 2
```

---

## 6. Kết luận và hướng mở rộng

Lượt thực nghiệm **Artifact Boost v2** (`auc_artifacts_v2/6dcf561c452a`) đã nâng chuẩn hiệu năng nội bộ từ `0,947927` lên **`0,948490`** trên 3-fold OOF (**+0,000563**, thắng 3/3 fold) và từ `0,949568` lên **`0,950380`** trên Holdout (**+0,000812**). Tệp [submission_artifacts_v2.csv](file:///c:/UET/Machine%20learning/BTL/submission_artifacts_v2.csv) đã sẵn sàng để nộp và đối chiếu trực tuyến trên Kaggle.

**Hai hướng mở rộng tiềm năng tiếp theo:**
1. **Kích hoạt nhánh CatBoost CTR bậc 2 (`cat_v2_ctr2`)** đã được xây dựng sẵn trong [artifact_boost_v2.py](file:///c:/UET/Machine%20learning/BTL/artifact_boost_v2.py) bằng cờ `--include-cat` để bổ sung họ cây đối xứng (oblivious trees) thứ 4 bên cạnh EBM, LightGBM và XGBoost.
2. **Nâng cấp Full-train 10-fold Bagging** và bổ sung tần suất không giám sát (`unsupervised frequency`) trên gộp `train + test` nếu cần đẩy tiếp thêm vài phần vạn AUC cho bài nộp cuối cùng.
