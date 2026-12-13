"""Build standalone academic Word report (.docx) for the Fraud Detection ML Methodology.

Presents the complete pipeline from scratch: data, evaluation design, 219 leak-free
features, 5-model logit ensemble (EBM + LightGBM + XGBoost), experimental results,
reproducibility verification, and limitations.
"""
from pathlib import Path
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports"
BUILD = OUT / "_build"
FIGURE = BUILD / "method_auc_comparison.png"

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.top_margin, sec.bottom_margin = Cm(2.0), Cm(1.9)
sec.left_margin, sec.right_margin = Cm(2.5), Cm(2.1)
sec.header_distance, sec.footer_distance = Cm(0.8), Cm(0.85)

for name in ["Normal", "Title", "Subtitle", "Heading 1", "Heading 2", "Heading 3", "Caption"]:
    st = doc.styles[name]
    st.font.name = "Times New Roman"
    st.font.color.rgb = RGBColor(0, 0, 0)
    rfonts = st._element.get_or_add_rPr().rFonts
    for key in ("asciiTheme", "hAnsiTheme", "eastAsiaTheme", "cstheme"):
        rfonts.attrib.pop(qn("w:" + key), None)
    for key in ("ascii", "hAnsi", "eastAsia", "cs"):
        rfonts.set(qn("w:" + key), "Times New Roman")
    for border in list(st._element.xpath("./w:pPr/w:pBdr")):
        border.getparent().remove(border)

normal = doc.styles["Normal"]
normal.font.size = Pt(12)
normal.paragraph_format.line_spacing = 1.15
normal.paragraph_format.space_after = Pt(6)

for name, size in [("Heading 1", 14.5), ("Heading 2", 12.5), ("Heading 3", 12)]:
    st = doc.styles[name]
    st.font.size = Pt(size)
    st.font.bold = True
    st.paragraph_format.space_before = Pt(10)
    st.paragraph_format.space_after = Pt(5)
    st.paragraph_format.keep_with_next = True

doc.styles["Title"].font.size = Pt(20)
doc.styles["Title"].font.bold = True
doc.styles["Title"].paragraph_format.space_after = Pt(6)
doc.styles["Subtitle"].font.size = Pt(12.5)
doc.styles["Caption"].font.size = Pt(10)
doc.styles["Caption"].font.italic = True

doc.core_properties.title = "Phương pháp học máy phát hiện gian lận giao dịch thẻ tín dụng"
doc.core_properties.subject = "Báo cáo kỹ thuật và thực nghiệm học máy"

# Page number in footer
foot = sec.footer.paragraphs[0]
foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = foot.add_run()
run.font.name, run.font.size = "Times New Roman", Pt(10)
field = OxmlElement("w:fldSimple")
field.set(qn("w:instr"), "PAGE")
run._r.addnext(field)


def p(text, bold=False, style=None, align=None):
    par = doc.add_paragraph(style=style)
    if align is not None:
        par.alignment = align
    else:
        par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY if style is None else WD_ALIGN_PARAGRAPH.LEFT
    par.paragraph_format.widow_control = True
    r = par.add_run(text)
    r.bold = bold
    return par


def bullet(lead, text):
    par = doc.add_paragraph(style="List Bullet")
    par.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    par.paragraph_format.space_after = Pt(4)
    par.paragraph_format.line_spacing = 1.13
    r1 = par.add_run(lead)
    r1.bold = True
    par.add_run(text)
    return par


def h(text, level=1):
    return doc.add_paragraph(text, style=f"Heading {level}")


def caption(text):
    par = p(text, style="Caption", align=WD_ALIGN_PARAGRAPH.CENTER)
    par.paragraph_format.keep_with_next = False
    return par


def eq(text):
    par = doc.add_paragraph()
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    par.paragraph_format.space_before = Pt(3)
    par.paragraph_format.space_after = Pt(7)
    math_node = OxmlElement("m:oMath")
    mr = OxmlElement("m:r")
    mt = OxmlElement("m:t")
    mt.text = text
    mr.append(mt)
    math_node.append(mr)
    par._p.append(math_node)
    return par


def table(headers, rows, widths, font=10.3):
    t = doc.add_table(rows=1, cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for c, w in zip(t.columns, widths):
        c.width = Cm(w)
    for i, header in enumerate(headers):
        t.rows[0].cells[i].text = str(header)
    for row in rows:
        for c, value in zip(t.add_row().cells, row):
            c.text = str(value)
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        b = OxmlElement("w:" + side)
        for key, value in {"val": "single", "sz": "5", "color": "D0D7DE"}.items():
            b.set(qn("w:" + key), value)
        borders.append(b)
    t._tbl.tblPr.append(borders)
    for ri, row in enumerate(t.rows):
        trpr = row._tr.get_or_add_trPr()
        trpr.append(OxmlElement("w:cantSplit"))
        if ri == 0:
            trpr.append(OxmlElement("w:tblHeader"))
        for ci, cell in enumerate(row.cells):
            cell.width = Cm(widths[ci])
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            tcpr = cell._tc.get_or_add_tcPr()
            margins = OxmlElement("w:tcMar")
            for side in ("top", "bottom", "left", "right"):
                e = OxmlElement("w:" + side)
                e.set(qn("w:w"), "80")
                e.set(qn("w:type"), "dxa")
                margins.append(e)
            tcpr.append(margins)
            shd = OxmlElement("w:shd")
            shd.set(qn("w:fill"), "E7EDF3" if ri == 0 else ("F6F8FA" if ri % 2 == 0 else "FFFFFF"))
            tcpr.append(shd)
            for par in cell.paragraphs:
                par.paragraph_format.space_after = Pt(1)
                par.paragraph_format.line_spacing = 1.05
                par.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
                for run in par.runs:
                    run.font.name = "Times New Roman"
                    run.font.size = Pt(font)
                    run.bold = ri == 0
    doc.add_paragraph().paragraph_format.space_after = Pt(0)
    return t


# ===== TITLE BLOCK =====
p("BÁO CÁO PHƯƠNG PHÁP VÀ THỰC NGHIỆM HỌC MÁY", style="Subtitle")
p("Phát hiện gian lận giao dịch thẻ tín dụng bằng kỹ thuật trích xuất đặc trưng đa tầng và phối hợp đa họ mô hình", style="Title")
p("Sinh viên: ............................................    Mã sinh viên: ............................")
p("Lớp: ....................................................    Học phần: ....................................")

# ===== ABSTRACT =====
h("Tóm tắt")
p(
    "Báo cáo trình bày phương pháp xây dựng hệ thống học máy phát hiện gian lận giao dịch thẻ tín dụng dưới dạng bài toán phân loại nhị phân mất cân bằng cao (tỷ lệ gian lận 1,66995%), với mục tiêu tối ưu hóa chỉ số ROC AUC. "
    "Hệ thống kết hợp hai thành phần bổ trợ nhau trong không gian logit: (1) nhánh mô hình cộng tính và cây histogram độ phân giải cao gồm Explainable Boosting Machine (EBM 512 bins) và LightGBM (max_bin = 1023); "
    "(2) nhánh đa họ cây tăng cường gradient gồm LightGBM độ sâu 2, LightGBM độ sâu 3 và XGBoost hist độ sâu 3 được huấn luyện trên bộ 219 đặc trưng chống rò rỉ (tách chữ số, lượng tử hóa giá trị chính xác, Cross-fit Target Encoding 5-fold, thống kê chuẩn hóa theo nhóm và bằng chứng phân phối biên từ dữ liệu nguồn công khai)."
)
p(
    "Trên thiết kế đánh giá phân tầng 3 fold (559.968 mẫu development) và tập kiểm chứng holdout (139.992 mẫu), hệ thống phối hợp 5 mô hình đạt OOF ROC AUC 0,9484901557 và Holdout ROC AUC 0,9503799884. "
    "Tệp dự đoán đầu ra trên 299.984 giao dịch kiểm thử được tạo bằng kỹ thuật huấn luyện đa seed (multi-seed bagging) trên toàn bộ tập huấn luyện nhằm giảm phương sai ước lượng."
)

# ===== SECTION 1 =====
h("1. Đặt vấn đề và mô tả dữ liệu")
p(
    "Phát hiện gian lận thẻ tín dụng là bài toán xếp hạng rủi ro cho từng giao dịch dựa trên đặc trưng hành vi khách hàng, thông tin thiết bị, kênh thanh toán và điểm đánh giá người bán. "
    "Nhãn mục tiêu là biến nhị phân is_fraud (1: gian lận, 0: giao dịch hợp lệ). Do tỷ lệ lớp dương rất thấp (~1,67%), độ chính xác phân loại thông thường (Accuracy) không phản ánh đúng chất lượng mô hình; thay vào đó, diện tích dưới đường cong ROC (ROC AUC) được chọn làm thước đo chính vì đánh giá trực tiếp xác suất mô hình xếp điểm một giao dịch gian lận cao hơn một giao dịch bình thường trên mọi ngưỡng quyết định."
)
eq("ROC AUC = P(s(x⁺) > s(x⁻)) + 0,5 · P(s(x⁺) = s(x⁻))")

table(
    ["Thuộc tính dữ liệu", "Giá trị ghi nhận"],
    [
        ["Tập huấn luyện có nhãn (train.csv)", "699.960 giao dịch (11.689 gian lận — 1,66995%)"],
        ["Tập kiểm thử không nhãn (test.csv)", "299.984 giao dịch"],
        ["Tập dữ liệu nguồn tham chiếu công khai", "20.000 giao dịch (tỷ lệ gian lận 1,695%)"],
        ["Số đặc trưng đầu vào ban đầu", "24 đặc trưng (13 biến số, 5 phân loại, 6 Boolean)"],
        ["Giá trị thiếu trong train và test", "0"],
    ],
    [7.8, 8.6],
)
caption("Bảng 1. Thống kê tổng quan bộ dữ liệu bài toán phát hiện gian lận thẻ tín dụng")

p(
    "24 đặc trưng gốc được phân thành bốn nhóm: (i) 6 biến số thực liên tục gồm amount_usd, hours_since_last_txn, distance_from_home_km, account_balance_usd, velocity_score, merchant_risk_score; "
    "(ii) 7 biến số nguyên rời rạc gồm card_age_months, customer_age, time_of_day_hour, day_of_week, txn_count_last_24h, cvv_retry_count, prior_disputes; "
    "(iii) 5 biến phân loại chuỗi gồm merchant_category, card_type, auth_method, channel, device_type; và "
    "(iv) 6 cờ nhị phân gồm is_foreign_transaction, is_new_merchant, used_vpn, ip_country_mismatch, billing_shipping_mismatch, is_ai_generated_scam_attempt. "
    "Cột định danh id chỉ dùng để ghép kết quả và bị loại hoàn toàn trước khi huấn luyện."
)

# ===== SECTION 2 =====
h("2. Thiết kế đánh giá và nguyên tắc chống rò rỉ dữ liệu")
p(
    "Tập train.csv (699.960 mẫu) được chia phân tầng theo nhãn thành hai phần rời nhau: 80% Development (559.968 mẫu) dùng cho kiểm định chéo 3 fold phân tầng (Stratified 3-Fold CV) và 20% Holdout (139.992 mẫu) dùng để đánh giá chẩn đoán sau khi đã khóa cấu hình mô hình."
)

table(
    ["Phân vùng dữ liệu", "Số mẫu", "Số mẫu gian lận", "Vai trò trong quy trình"],
    [
        ["Development (80%)", "559.968", "9.351", "Huấn luyện và tính OOF ROC AUC trên 3 fold"],
        ["Train mỗi fold", "373.312", "6.234", "Fit toàn bộ tiền xử lý, đặc trưng và mô hình"],
        ["Validation mỗi fold", "186.656", "3.117", "Đánh giá ngoài fold (không dùng để fit)"],
        ["Holdout (20%)", "139.992", "2.338", "Đánh giá độc lập sau khi khóa lựa chọn OOF"],
    ],
    [4.2, 2.5, 2.7, 7.0],
)
caption("Bảng 2. Cấu trúc phân chia dữ liệu huấn luyện và kiểm chứng")

p(
    "Quy trình tuân thủ chặt chẽ nguyên tắc chống rò rỉ dữ liệu (zero data leakage): toàn bộ danh mục phân loại, thống kê trung bình/độ lệch chuẩn theo nhóm và ánh xạ mã hóa mục tiêu (Target Encoding) đều được ước lượng hoàn toàn bên trong tập huấn luyện của từng fold. "
    "Nhãn của tập validation ngoài và tập holdout tuyệt đối không tham gia vào bất kỳ bước tiền xử lý hay trích xuất đặc trưng nào."
)

# ===== SECTION 3 =====
h("3. Phương pháp trích xuất đặc trưng (219 đặc trưng chống rò rỉ)")
p(
    "Ngoài 24 đặc trưng gốc, phương pháp xây dựng bộ biến đổi đặc trưng toàn diện gồm 219 đặc trưng nhằm nắm bắt đồng thời cấu trúc phân phối số học chi tiết, hành vi tương đối theo từng nhóm giao dịch và tương tác đa chiều giữa các tín hiệu rủi ro:"
)

bullet(
    "Tách chữ số và lượng tử hóa giá trị chính xác cho 13 biến số: ",
    "Với 6 biến số thực, dữ liệu được đưa về đơn vị nguyên (nhân 100 cho tiền, khoảng cách, thời gian, số dư; nhân 10 cho velocity_score và merchant_risk_score) để tránh sai số biểu diễn dấu phẩy động, đồng thời tách 6 đặc trưng chữ số gồm phần xu (cent), phần mười (tenth), hàng đơn vị (ones), 1 chữ số đầu (leading1), 2 chữ số đầu (leading2) và bậc độ lớn (order). Toàn bộ 7 biến số nguyên cũng được tạo khóa giá trị chính xác (exact key) nhằm ghi nhận các mốc giá trị rời rạc có tần suất cao."
)
bullet(
    "Mã hóa mục tiêu chéo trong fold (5-Fold Cross-fit Target Encoding) kèm tần suất log: ",
    "Trên tập train của mỗi fold, dữ liệu được chia tiếp thành 5 fold con phân tầng. Với mỗi mẫu thuộc fold con k, xác suất gian lận có làm mượt m = 150 của từng khóa (13 khóa giá trị chính xác, 6 khóa làm tròn 1 chữ số thập phân, 6 khóa phần xu, 5 biến phân loại gốc, 12 cặp tương tác và 1 bộ ba cờ rủi ro) được ước lượng từ 4 fold con còn lại rồi chuyển sang độ lệch log-odds so với prior:"
)
eq("p̂(v) = (Σ_{i ∈ tr, x_i = v} y_i + m · ȳ) / (n_v + m)     ;     TE(v) = logit(p̂(v)) − logit(ȳ)")
p(
    "Song song với mỗi cột TE là đặc trưng mật độ xuất hiện dạng log: freq(v) = ln(1 + n_v). Cách tính chéo 5 fold con bảo đảm nhãn của một dòng không bao giờ xuất hiện trong đặc trưng của chính dòng đó."
)

bullet(
    "Bằng chứng thống kê biên từ bộ dữ liệu nguồn tham chiếu (đủ 24 cột): ",
    "Từ 20.000 giao dịch của tập dữ liệu gốc công khai credit_card_fraud_2026.csv, hệ thống ước lượng độc lập hai thống kê cho từng giá trị trên cả 24 cột đầu vào: log tần suất xuất hiện và độ lệch log-odds có làm mượt (smoothing = 25). Các ánh xạ này chỉ sử dụng nhãn của tập nguồn và được lưu cố định trong mô hình."
)
bullet(
    "Thống kê chuẩn hóa theo nhóm (Group Aggregations) và đặc trưng miền nghiệp vụ: ",
    "Hệ thống ước lượng trung bình μ_g và độ lệch chuẩn σ_g trên tập train cho các biến rủi ro chính (amount_usd, velocity_score, merchant_risk_score, hours_since_last_txn, account_balance_usd) theo từng nhóm merchant_category, auth_method, channel và card_type, sau đó tạo đặc trưng độ lệch (x − μ_g) và Z-score chuẩn hóa (x − μ_g) / max(σ_g, 10⁻⁴). Ngoài ra bổ sung các tỷ số miền nghiệp vụ như tỷ lệ số tiền trên số dư tài khoản, biến đổi log1p cho biến lệch phải, mật độ giao dịch theo giờ, tích/tổng điểm rủi ro và tổng số cờ cảnh báo (risk_flag_sum)."
)
bullet(
    "Tương tác đa biến bậc hai và bậc ba: ",
    "Tạo 12 cặp tương tác phân loại/rời rạc trọng yếu (như auth_method × channel, merchant_category × auth_method, merchant_category × channel, is_ai_generated_scam_attempt × channel, time_of_day_hour × day_of_week, cvv_retry_count × auth_method,...) cùng tổ hợp 3 cờ địa lý và mạng (used_vpn × ip_country_mismatch × is_foreign_transaction)."
)

# ===== SECTION 4 =====
h("4. Kiến trúc mô hình và chiến lược phối hợp")
p(
    "Để dung hòa giữa khả năng tổng quát hóa mượt mà trên từng biến đơn lẻ và khả năng khai thác tương tác phi tuyến phức tạp, hệ thống sử dụng kiến trúc phối hợp 5 mô hình thuộc 3 họ thuật toán khác nhau: Explainable Boosting Machine (EBM), LightGBM và XGBoost."
)

h("4.1. Nhánh mô hình cộng tính và cây histogram độ phân giải cao (tỷ trọng 50%)", 2)
bullet(
    "Explainable Boosting Machine (EBM — 512 bins, tỷ trọng 25%): ",
    "Mô hình cộng tính tổng quát (GAM) học từng hàm ảnh hưởng đơn biến và cặp tương tác có kiểm soát bằng thuật toán cyclic gradient boosting với độ phân giải 512 khoảng chia. Cấu trúc cộng tính giúp EBM hạn chế tối đa hiện tượng quá khớp trên các biến số liên tục."
)
bullet(
    "LightGBM histogram độ phân giải cao (max_bin = 1023, tỷ trọng 25%): ",
    "Cây tăng cường gradient nông (max_depth = 2, 3.079 cây) hoạt động trên 24 đặc trưng gốc với số bin chia khoảng lớn (1.023 bin), cho phép định vị chính xác các ngưỡng tách sắc nét mà vẫn giữ phương sai thấp."
)

h("4.2. Nhánh đa họ GBDT trên bộ 219 đặc trưng (tỷ trọng 50%)", 2)
p(
    "Ba mô hình cây tăng cường gradient được huấn luyện trên cùng bộ 219 đặc trưng chống rò rỉ với cơ chế lấy mẫu cột mạnh (feature_fraction / colsample_bytree = 0,55) và lấy mẫu dòng 0,85 để kiểm soát phương sai và ngăn cây phụ thuộc quá mức vào một vài đặc trưng mã hóa mục tiêu:"
)

table(
    ["Thành phần", "Họ mô hình", "Cấu trúc cây", "Số cây", "Tỷ trọng", "Tham số điều chuẩn chính"],
    [
        ["EBM 512 bins", "EBM (GAM)", "Cộng tính + cặp", "—", "25,00%", "max_bins = 512"],
        ["LGB High-res", "LightGBM", "depth = 2", "3.079", "25,00%", "max_bin = 1023, 24 đặc trưng gốc"],
        ["LGB 219 (d2)", "LightGBM", "depth = 2, 4 lá", "2.400", "16,67%", "min_leaf = 300, λ₂ = 30, λ₁ = 1, colsample = 0,55"],
        ["LGB 219 (d3)", "LightGBM", "depth = 3, 7 lá", "2.200", "16,67%", "min_leaf = 350, λ₂ = 40, λ₁ = 2, colsample = 0,55"],
        ["XGB 219 (d3)", "XGBoost hist", "depth = 3", "2.000", "16,67%", "min_child_weight = 8, λ₂ = 25, λ₁ = 1, max_bin = 1024"],
    ],
    [2.7, 2.3, 2.4, 1.5, 1.6, 5.9],
    9.5,
)
caption("Bảng 3. Cấu hình chi tiết 5 mô hình thành phần trong hệ thống phối hợp")

p(
    "Một điểm kỹ thuật quan trọng trong cấu hình XGBoost cho bài toán mất cân bằng lớp là lựa chọn min_child_weight theo tổng Hessian. "
    "Với hàm mất mát binary logistic tại xác suất gian lận p ≈ 0,0167, Hessian trung bình mỗi mẫu là h_i = p(1 − p) ≈ 0,0164. "
    "Đặt min_child_weight = 8,0 tương ứng ngưỡng tối thiểu khoảng 8,0 / 0,0164 ≈ 488 mẫu trên mỗi lá, đảm bảo sự cân bằng về độ điều chuẩn với min_data_in_leaf = 350 của LightGBM."
)

h("4.3. Cơ chế kết hợp trong không gian Logit và Multi-Seed Bagging", 2)
p(
    "Thay vì lấy trung bình trực tiếp xác suất, dự đoán của từng mô hình thành phần p_m được chặn vào đoạn [10⁻⁷, 1 − 10⁻⁷] để tránh cực trị vô hạn, biến đổi sang log-odds, lấy trung bình có trọng số cố định định trước rồi ánh xạ ngược về xác suất qua hàm sigmoid:"
)
eq("p_ens(x) = σ( Σ_m w_m · logit(p_m(x)) )       với  w_m ≥ 0,  Σ_m w_m = 1")
p(
    "Khi tạo dự đoán cuối cùng trên tập test.csv, mỗi mô hình thuộc nhánh 219 đặc trưng được huấn luyện trên toàn bộ 699.960 mẫu với 2 hạt giống ngẫu nhiên độc lập (multi-seed bagging, thay đổi cả phép chia 5 fold con của Cross-fit Target Encoding lẫn cơ chế lấy mẫu cây) rồi lấy trung bình logit, giúp làm mượt nhiễu chia fold và nâng cao độ ổn định."
)

# ===== SECTION 5 =====
h("5. Kết quả thực nghiệm và phân tích")
p(
    "Bảng 4 tổng hợp hiệu năng ROC AUC của từng mô hình thành phần, nhánh cộng tính/histogram và hệ thống phối hợp 5 mô hình trên cùng 3 fold OOF (559.968 mẫu) và tập Holdout (139.992 mẫu)."
)

table(
    ["Mô hình / Hệ thống", "Fold 1 AUC", "Fold 2 AUC", "Fold 3 AUC", "Toàn bộ OOF", "Holdout AUC"],
    [
        ["LGB 219 (depth 3)", "0,94565322", "0,94642556", "0,94681515", "0,94611787", "0,94888747"],
        ["LGB 219 (depth 2)", "0,94626502", "0,94672634", "0,94748972", "0,94682017", "0,94896010"],
        ["LGB High-res (max_bin=1023)", "—", "—", "—", "0,94702955", "—"],
        ["XGB 219 (hist, depth 3)", "0,94619181", "0,94710723", "0,94787675", "0,94703676", "0,94955207"],
        ["EBM (512 bins)", "—", "—", "—", "0,94724260", "—"],
        ["Nhánh cộng tính + High-res (50%)", "0,94604744", "0,94686924", "0,94959616", "0,94748843", "0,94906131"],
        ["Nhánh đa họ GBDT 219 (50%)", "0,94660507", "0,94723726", "0,94792308", "0,94721564", "—"],
        ["Hệ thống phối hợp cuối (5 mô hình)", "0,94746980", "0,94811491", "0,94996596", "0,94849016", "0,95037999"],
    ],
    [4.8, 2.25, 2.25, 2.25, 2.4, 2.45],
    9.4,
)
caption("Bảng 4. Kết quả ROC AUC trên 3 fold OOF và tập Holdout của các thành phần và hệ thống phối hợp")

par = doc.add_paragraph()
par.alignment = WD_ALIGN_PARAGRAPH.CENTER
par.add_run().add_picture(str(FIGURE), width=Cm(16.2))
caption("Hình 1. So sánh ROC AUC giữa các mô hình thành phần và hệ thống phối hợp trên OOF và Holdout")

p("Các kết quả thực nghiệm cho thấy ba nhận xét quan trọng:")
bullet(
    "Hiệu ứng cộng hưởng rõ rệt giữa hai nhánh biểu diễn: ",
    "Nhánh cộng tính + histogram đạt OOF 0,947488 và nhánh 3 mô hình GBDT 219 đặc trưng đạt OOF 0,947216; tuy nhiên khi phối hợp 50/50 trong không gian logit, điểm OOF vọt lên 0,948490 (+0,001002 so với nhánh mạnh hơn) và điểm Holdout đạt 0,950380 (vượt ngưỡng 0,950). Mức tăng này xuất hiện đồng đều trên cả 3 fold."
)
bullet(
    "Đóng góp nổi bật của đa dạng họ cây (XGBoost hist): ",
    "Trên cùng bộ 219 đặc trưng, XGBoost hist đạt OOF đơn lẻ 0,947037 và Holdout 0,949552 — cao nhất trong nhóm cây quyết định, mang lại tính bổ trợ lớn khi kết hợp với LightGBM và EBM."
)
bullet(
    "Tính ổn định của trọng số cố định định trước: ",
    "Hệ thống sử dụng bộ trọng số cố định đơn giản (50% nhánh cộng tính/high-res, 50% chia đều cho 3 mô hình GBDT 219 đặc trưng) thay vì khớp tham số trọng số trên nhãn OOF, qua đó giảm thiểu rủi ro quá khớp bước tổng hợp."
)

# ===== SECTION 6 =====
h("6. Kiểm chứng triển khai, giới hạn và kết luận")

h("6.1. Kiểm chứng tệp dự đoán và khả năng tái lập", 2)
table(
    ["Hạng mục kiểm chứng", "Kết quả xác minh"],
    [
        ["Tệp dự đoán đầu ra", "submission_artifacts_v2.csv (299.984 dòng; cột id, is_fraud)"],
        ["Tính toàn vẹn dữ liệu xuất", "Khớp 100% thứ tự ID với sample_submission.csv; 0 giá trị NaN/Inf"],
        ["Phân phối xác suất dự đoán", "min = 0,000001; mean = 0,015224; max = 0,999050"],
        ["Mã băm SHA-256 tệp nộp", "37a5ed24c683d94be53f20f17c38305b36823e7e21954035ac785939ba3d68c7"],
        ["Mã nguồn thực thi", "artifact_boost_v2.py và auc_artifacts_v2.py (hỗ trợ cache & resume)"],
        ["Môi trường phần mềm", "Python 3.13, NumPy 2.5.5, pandas 3.1.1, scikit-learn 1.9.1, LightGBM 4.7.0, XGBoost 3.4.1"],
    ],
    [5.6, 10.8],
    9.8,
)
caption("Bảng 5. Kết quả kiểm chứng tính toàn vẹn và khả năng tái lập của hệ thống")

h("6.2. Giới hạn của nghiên cứu", 2)
p(
    "Thứ nhất, cách chia phân tầng ngẫu nhiên chưa phản ánh trực tiếp độ trôi phân phối theo thời gian (concept drift) trong môi trường giao dịch thẻ thực tế khi thủ đoạn gian lận biến đổi liên tục. "
    "Thứ hai, tập kiểm thử test.csv không cung cấp nhãn nên hiệu năng thực tế trên tập kiểm thử chỉ được xác định sau khi nộp lên hệ thống chấm điểm trực tuyến. "
    "Thứ ba, các đặc trưng trích xuất ở mức chữ số thập phân và giá trị chính xác lặp lại đặc biệt phù hợp với cấu trúc dữ liệu dạng bảng tổng hợp; khi áp dụng sang hệ thống giao dịch ngân hàng thực tế cần thẩm định lại tính ổn định của từng nhóm đặc trưng."
)

h("6.3. Kết luận", 2)
p(
    "Báo cáo đã trình bày trọn vẹn phương pháp phát hiện gian lận giao dịch thẻ tín dụng kết hợp bộ 219 đặc trưng chống rò rỉ với kiến trúc phối hợp 5 mô hình đa họ (EBM, LightGBM, XGBoost) trong không gian logit. "
    "Hệ thống đạt OOF ROC AUC 0,9484901557 trên 3 fold development và Holdout ROC AUC 0,9503799884 trên 139.992 mẫu holdout, đồng thời bảo đảm đầy đủ tính nhất quán, chống rò rỉ dữ liệu và khả năng tái lập hoàn chỉnh."
)

h("Tài liệu tham khảo")
refs = [
    "[1] Fawcett, T. An introduction to ROC analysis. Pattern Recognition Letters, 27(8), 861–874, 2006.",
    "[2] Lou, Y., Caruana, R., Gehrke, J., & Hooker, G. Accurate intelligible models with pairwise interactions (EBM/GA2M). KDD 2013.",
    "[3] Ke, G. et al. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. NeurIPS 2017.",
    "[4] Chen, T., & Guestrin, C. XGBoost: A Scalable Tree Boosting System. KDD 2016.",
    "[5] Hồ sơ thực nghiệm và mã nguồn dự án: artifact_boost_v2.py, auc_artifacts_v2.py, auc_artifacts_v2/6dcf561c452a/metrics.json và selection.csv.",
]
for text in refs:
    par = p(text, align=WD_ALIGN_PARAGRAPH.LEFT)
    par.paragraph_format.space_after = Pt(4)
    for r in par.runs:
        r.font.size = Pt(10)

output = OUT / "Bao_cao_phuong_phap_phat_hien_gian_lan_the.docx"
for node in list(doc._element.xpath(".//w:pBdr")):
    node.getparent().remove(node)
doc.save(output)
print("SAVED DOCX:", output)
