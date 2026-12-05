"""Build Word report (.docx) for Artifact Boost v3."""
from pathlib import Path
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports"
FIGURE = OUT / "_build" / "v3_auc_comparison.png"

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

foot = sec.footer.paragraphs[0]
foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
run = foot.add_run()
run.font.name, run.font.size = "Times New Roman", Pt(10)
field = OxmlElement("w:fldSimple")
field.set(qn("w:instr"), "PAGE")
run._r.addnext(field)


def p(text, bold=False, style=None, align=None):
    par = doc.add_paragraph(style=style)
    par.alignment = align if align is not None else (WD_ALIGN_PARAGRAPH.JUSTIFY if style is None else WD_ALIGN_PARAGRAPH.LEFT)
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


def table(headers, rows, widths, font=10.0):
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


# ===== TITLE =====
p("BÁO CÁO KỸ THUẬT VÀ THỰC NGHIỆM", style="Subtitle")
p("Artifact Boost v3: Học phần dư trên không gian Logit, Tần suất không giám sát và Mô hình dữ liệu nguồn đồng thời", style="Title")
p("Sinh viên: ............................................    Mã sinh viên: ............................")
p("Lớp: ....................................................    Mã lượt chạy: auc_artifacts_v3/51c9add59025")

# ===== ABSTRACT =====
h("Tóm tắt")
p(
    "Báo cáo trình bày kiến trúc Artifact Boost v3 cho bài toán phát hiện gian lận giao dịch thẻ tín dụng (699.960 mẫu huấn luyện, tỷ lệ gian lận 1,66995%). "
    "Hệ thống mở rộng bộ đặc trưng chống rò rỉ lên 301 đặc trưng bằng cách bổ sung: (1) tần suất không giám sát trên gần 1 triệu dòng train + test và tỷ số dịch chuyển phân phối tổng hợp; "
    "(2) xác suất đồng thời từ mô hình LightGBM huấn luyện thuần trên 20.000 dòng dữ liệu nguồn công khai (orig_model_logit) cùng 12 cặp source logit bậc 2; "
    "(3) mã hóa mục tiêu chéo 5-fold đa thang làm mượt (m = 25 và m = 200). "
    "Về mặt kiến trúc mô hình, hệ thống kết hợp Residual XGBoost (học trực tiếp phần dư trên base_margin của mô hình nền) với XGBoost hist và LightGBM trên cùng 301 đặc trưng."
)
p(
    "Kết quả thực nghiệm trên 3 fold development (559.968 mẫu) đưa OOF ROC AUC từ mốc v2 (0,94849016) lên 0,94861591 (+0,00012575, thắng cả 3/3 fold) với phương án v3_plus_v2champ_w35. "
    "Trên tập Holdout lịch sử (139.992 mẫu), hệ thống đạt 0,95080925 (+0,00042926 so với v2), trong đó riêng mô hình Residual XGBoost đạt tới 0,95088895. "
    "Tệp nộp bài submission_artifacts_v3.csv (299.984 dòng) được xuất bằng kỹ thuật 2-seed full-train bagging."
)

# ===== 1. FEATURE ENGINEERING v3 =====
h("1. Bộ 301 đặc trưng chống rò rỉ (ArtifactFeatureBuilderV3)")
p(
    "Kế thừa toàn bộ cơ chế tách chữ số, lượng tử hóa 13 biến số, thống kê chuẩn hóa theo nhóm (Group Z-score) và tương tác miền nghiệp vụ, phiên bản v3 bổ sung ba nhóm đặc trưng mới được kiểm soát chặt chẽ chống rò rỉ nhãn:"
)
bullet(
    "Tần suất không giám sát trên tập hợp nhất train + test (~1 triệu dòng): ",
    "Đếm số lần xuất hiện chính xác của từng giá trị lượng tử hóa trên toàn bộ train + test (hoàn toàn không sử dụng nhãn) tạo đặc trưng all_logfreq_<col>, đồng thời tính độ lệch phân phối sinh tổng hợp synth_shift_<col> = ln(1 + cnt_all) − ln(1 + 50 · cnt_orig) nhằm phát hiện các giá trị bị bộ sinh dữ liệu nhân bản bất thường so với 20.000 dòng dữ liệu gốc."
)
bullet(
    "Mô hình phân phối đồng thời từ dữ liệu nguồn (orig_model_logit) và Pairwise Source Logits: ",
    "Huấn luyện một mô hình LightGBM nông (max_depth = 3, 350 cây, min_data_in_leaf = 60) thuần trên 20.000 dòng của original_data/credit_card_fraud_2026.csv để trích xuất dự đoán log-odds đồng thời orig_model_logit (độc lập 100% với nhãn cuộc thi). Đồng thời bổ sung 12 đặc trưng src_pair_logit_<a_b> cho 12 cặp tương tác phân loại/rời rạc."
)
bullet(
    "Mã hóa mục tiêu chéo 5-fold đa thang làm mượt (Dual-Scale Cross-fit TE): ",
    "Thay vì dùng một hệ số làm mượt đơn lẻ, mỗi khóa trong 43 khóa (13 biến số lượng tử hóa, 6 biến làm tròn 1 chữ số thập phân, 6 khóa phần xu, 5 biến phân loại, 12 cặp tương tác và 1 bộ ba cờ rủi ro) được mã hóa đồng thời ở hai thang: m = 25 (giữ tín hiệu sắc nét cho giá trị xuất hiện nhiều) và m = 200 (làm mượt mạnh cho giá trị hiếm), tính chéo qua 5 fold con phân tầng bên trong tập train của từng fold."
)

# ===== 2. MODEL ARCHITECTURE =====
h("2. Kiến trúc mô hình và Học phần dư (Residual Boosting)")
p(
    "Hệ thống huấn luyện 4 mô hình mới thuộc hai họ XGBoost hist và LightGBM trên bộ 301 đặc trưng với feature/column subsampling 0,50 để chống quá khớp:"
)
table(
    ["Mô hình", "Cơ chế học", "Cấu trúc & Siêu tham số chính"],
    [
        ["res_xgb_v3_d3", "Residual trên base_margin OOF của prior_highres", "XGBoost hist, depth=3, 1.200 cây, lr=0,02, min_child_weight=10, λ₂=35"],
        ["xgb_v3_d2", "Độc lập trên 301 đặc trưng", "XGBoost hist, depth=2, 2.400 cây, lr=0,025, min_child_weight=8, λ₂=25"],
        ["xgb_v3_d3", "Độc lập trên 301 đặc trưng", "XGBoost hist, depth=3, 2.200 cây, lr=0,025, min_child_weight=8, λ₂=25"],
        ["lgb_v3_d2", "Độc lập trên 301 đặc trưng", "LightGBM, depth=2, 4 lá, 2.400 cây, lr=0,025, min_leaf=320, λ₂=35"],
    ],
    [3.2, 4.8, 8.4],
    9.5,
)
caption("Bảng 1. Cấu hình 4 mô hình thành phần trong Artifact Boost v3")

p(
    "Điểm cốt lõi của res_xgb_v3_d3 là truyền trực tiếp OOF logit của mô hình nền prior_highres làm base_margin trong XGBoost (đảm bảo mẫu thuộc fold nào chỉ nhận base_margin ngoài fold của chính nó). "
    "Nhờ đó, 1.200 cây quyết định mới không phải học lại đường cong rủi ro biên từ đầu mà tập trung hoàn toàn vào phần sai số còn lại mà mô hình nền bỏ sót."
)
eq("z_res(x) = logit(p_prior_oof(x)) + f_XGB_residual(x_301)     ;     p_res(x) = σ(z_res(x))")

# ===== 3. RESULTS =====
h("3. Kết quả thực nghiệm trên 3-Fold OOF và Holdout")
table(
    ["Mô hình / Phương án", "Fold 1 AUC", "Fold 2 AUC", "Fold 3 AUC", "Toàn bộ OOF", "Holdout AUC"],
    [
        ["prior_highres (nền gốc)", "0,94604744", "0,94686924", "0,94959616", "0,94748843", "0,94906131"],
        ["v2_champ (bag_v2_prior_w50)", "0,94746980", "0,94811491", "0,94996596", "0,94849016", "0,95037999"],
        ["xgb_v3_d3 (đơn lẻ)", "—", "—", "—", "0,94702390", "0,94980096"],
        ["lgb_v3_d2 (đơn lẻ)", "—", "—", "—", "0,94753882", "0,94996688"],
        ["res_xgb_v3_d3 (Residual đơn lẻ)", "0,94637518", "0,94781009", "0,94875951", "0,94757492", "0,95088895"],
        ["xgb_v3_d2 (đơn lẻ)", "0,94683889", "0,94737839", "0,94858837", "0,94758072", "0,95019102"],
        ["bag_v3_standalone (3 mô hình v3)", "—", "—", "—", "0,94778468", "—"],
        ["v3_plus_v2champ_w35 (Chính thức)", "0,94759515", "0,94834482", "0,94999070", "0,94861591", "0,95080925"],
    ],
    [4.9, 2.2, 2.2, 2.2, 2.4, 2.5],
    9.3,
)
caption("Bảng 2. So sánh ROC AUC trên 3-Fold OOF và tập Holdout lịch sử (139.992 mẫu)")

par = doc.add_paragraph()
par.alignment = WD_ALIGN_PARAGRAPH.CENTER
par.add_run().add_picture(str(FIGURE), width=Cm(16.2))
caption("Hình 1. Tiến trình OOF ROC AUC và Holdout ROC AUC của Artifact Boost v3")

p("Các nhận xét chính từ kết quả thực nghiệm:")
bullet(
    "Vượt mốc v2 ở cả 3/3 fold: ",
    "Phương án cố định v3_plus_v2champ_w35 (65% v2_champ + 17,5% res_xgb_v3_d3 + 17,5% chia đều cho xgb_v3_d2, xgb_v3_d3, lgb_v3_d2) đạt OOF 0,94861591 (+0,00012575 so với v2_champ, vượt ngưỡng 0,00005), đồng thời đạt 0,95080925 trên Holdout (+0,00042926 so với v2_champ)."
)
bullet(
    "Hiệu quả vượt trội của Residual Boosting và bộ 301 đặc trưng: ",
    "Ba mô hình đơn lẻ lgb_v3_d2 (0,947539), res_xgb_v3_d3 (0,947575) và xgb_v3_d2 (0,947581) đều vượt qua toàn bộ ensemble nền prior_highres (0,947488). Riêng res_xgb_v3_d3 đạt tới 0,95088895 trên Holdout."
)
bullet(
    "Tính nhất quán của trọng số định trước: ",
    "Công thức cố định v3_plus_v2champ_w35 (0,948616) đạt OOF cao hơn cả phương án tối ưu trọng số Nested CV (0,948588), khẳng định khả năng tổng quát hóa tốt và không bị quá khớp bước phối hợp."
)

# ===== 4. VERIFICATION =====
h("4. Kiểm chứng tệp nộp bài và tái lập")
table(
    ["Hạng mục kiểm chứng", "Kết quả xác minh"],
    [
        ["Tệp nộp bài chính thức", "submission_artifacts_v3.csv (299.984 dòng; cột id, is_fraud)"],
        ["Chiến lược huấn luyện test", "Full-train 699.960 mẫu × 2 seed bagging cho mỗi mô hình v3"],
        ["Phân phối xác suất đầu ra", "min = 0,00000108; mean = 0,015641; max = 0,998858; 0 NaN/Inf"],
        ["Mã băm SHA-256", "c5061de847b4b47a300ee684f841449db37cde58e0ca5a33165fbbef5e617bb0"],
        ["Mã nguồn & Notebook", "artifact_boost_v3.py, auc_artifacts_v3.py, auc_artifacts_v3.ipynb"],
    ],
    [5.4, 11.0],
    9.8,
)
caption("Bảng 3. Kiểm chứng tệp nộp bài và hồ sơ tái lập của Artifact Boost v3")

output = OUT / "Bao_cao_Artifact_Boost_v3.docx"
for node in list(doc._element.xpath(".//w:pBdr")):
    node.getparent().remove(node)
doc.save(output)
print("SAVED DOCX:", output)
