# Bộ dữ liệu UIT v2 — 11 Ngành Đại Trà Khóa 2024 (OULAD-format)

Bộ dữ liệu tổng hợp nâng cấp thay thế bản v1 (`new_dataset/csv/`), được sinh tái lập bằng `python new_dataset/gen_dataset_v2.py --out new_dataset/v2 --seed 42` mà **không cần sửa bất kỳ dòng code nào** trong pipeline `src/` hay `dashboard/app.py`.

## 1. Nguồn thiết kế & Bảo vệ quyền riêng tư

- **Chương trình đào tạo:** 11 ngành **Cử nhân Chương trình Chuẩn (Đại trà)** Khóa 2024 (K19) trích trực tiếp từ 11 file PDF trong `misc/ctdt-*.pdf` (loại trừ Việt–Nhật, Tài năng, Liên thông, Văn bằng 2):
  `ATTT`, `MMT&TTDL`, `CNTT`, `HTTT`, `KHDL`, `KHMT`, `TTNT`, `KTMT`, `TKVM`, `KTPM`, `TMDT`.
- **Cấu trúc bảng điểm (`misc/bangdiem.pdf`):** Chỉ trích xuất *cấu trúc, thang điểm, tải tín chỉ và thành phần đánh giá* — **không sao chép tên, ngày sinh hay MSSV thật**. Toàn bộ `id_student` là MSSV giả lập 8 chữ số bắt đầu bằng `2452` (`24520001..24529999`, bỏ qua dải dự phòng `24521700..24521799`).

## 2. Quy đổi thành phần bảng điểm UIT ↔ Schema 7 bảng OULAD

| Thành phần UIT | Biểu diễn trong v2 (giữ tương thích 100% với `src/`) |
|---|---|
| MSSV (`2452xxxx`, 8 chữ số) | `id_student` (`5.280` MSSV giả lập duy nhất) |
| Tải tín chỉ học kỳ (12–24 TC, chuẩn bảng điểm K2024) | `studied_credits` (`12..24` thay vì `60/120/180/240` kiểu Anh) |
| Điểm miễn (`M`, vd. `ENG01/02/03`) & bảo lưu lab khi học lại | `studentAssessment.is_banked = 1` (`1.472` dòng = `1,82%`) |
| Điểm quá trình (`QT`), Thực hành/Lab (`TH`), Giữa kỳ/Đồ án (`GK`) | `assessments.assessment_type = "TMA"` |
| Quiz / Trắc nghiệm trực tuyến trên Courses/Moodle | `assessments.assessment_type = "CMA"` |
| Thi cuối kỳ (`CK`, trọng số `40%–50%`, `20%` với môn Giới thiệu ngành) | `assessments.assessment_type = "Exam"`, `date = "?"` |
| Thang điểm 100 UIT (`bangdiem.pdf` trang 2) | `>= 90.0` (A+) → `Distinction` · `50.0–89.9` (C..A) → `Pass` · `< 50.0` (D..F) hoặc điểm liệt `CK < 25` → `Fail` · rút môn → `Withdrawn` |
| Khối học kỳ (`2024A` → `2027A`) | Giữ nguyên `code_presentation` khớp `src/config.py`: train `2024A..2026A`, val `2026B`, test `2027A` |

## 3. So sánh nâng cấp v1 (`new_dataset/csv/`) → v2 (`new_dataset/v2/`)

| Hạng mục | v1 (cũ) | v2 (mới) |
|---|---|---|
| Số ngành đại trà | 1 (`ATTT`) | **11 ngành** (toàn bộ hệ đại trà K2024) |
| `courses.csv` | 39 dòng / 39 môn (mỗi môn 1 kỳ) | **186 dòng / 152 môn** (môn nền mở lại nhiều kỳ; `2027A` có 30 môn thay vì 3) |
| `assessments.csv` | 273 dòng (1 mẫu cứng, `CK = 10%`) | **1.164 dòng** (6 mẫu theo LT/TH: `PRACTICE`, `THEORY_MATH`, `THEORY_POL`, `THEORY_ENG`, `INTRO`, `PROJECT`; `CK = 40–50%`) |
| `vle.csv` | 702 site / 6 loại / `100%` khuyết `week_from` | **3.907 site / 12 loại Moodle** / `28,6%` khuyết `week_from` |
| `studentInfo.csv` | 9.742 dòng / 2.887 ID 6 chữ số | **18.763 dòng / 5.280 MSSV `2452xxxx`** |
| `studied_credits` | `60 / 120 / 180 / 240` (UK OU) | **`12 .. 24` TC** (chuẩn UIT) |
| `age_band` / `highest_education` | Có cả `55<=` và `Sau đại học` | Thực tế K2024 đại trà (`0-35`: 97,4%, `35-55`: 2,6%; `THPT`: 89,9%, `Cao đẳng`: 7,9%, `Đại học`: 2,2%) |
| `studentAssessment.csv` | 51.767 dòng (`is_banked=1`: 0) | **80.898 dòng** (`is_banked=1`: 1.472 [1,82%], `score='?'`: 1.144 [1,41%], `date<0`: 1.105) |
| `studentVle.csv` | 1.330.579 dòng (40,53 MB) | **1.291.668 dòng (41,83 MB)**, `date<0`: 72.501 (5,6%), 0 dòng sau `date_unregistration` |
| `final_result` | Pass 50,8%, Dist 7,5%, Fail 13,2%, WD 28,5% | **Pass 50,3%, Dist 7,3%, Fail 21,4%, WD 21,0%** (base rate gốc `0,4239`) |

## 4. Tại sao ML vượt trội Rule-Based trên v2?

Dữ liệu v2 được sinh từ **7 archetype hành vi phi tuyến** kết hợp tương tác `studied_credits × num_of_prev_attempts × course_difficulty`, drift giữa học kỳ và biến cố cuối kỳ:
- `steady` (24,9%) · `offline_indep` (13,9%, ít click nhưng học tốt → phá rule `clicks < P25`) · `late_bloomer` (13,1%, điểm đầu thấp/trễ nhưng tăng dần → phá rule `avg_score < 50`) · `disengager` (15,5%, điểm đầu ổn nhưng tụt nhịp từ tuần 3–6) · `lab_copier` (12,2%, QT/Lab đầu kỳ cao nhưng cramming, rớt CK) · `struggler` (12,3%) · `shock_risk` (8,1%).

Kết quả kiểm định độc lập (bằng NumPy trên tập test `2027A`, tách temporal + group-aware khớp `src/split.py`):

| Phương pháp | Tuần 3 (Rec / Prec / F2 / AUC) | Tuần 5 (Rec / Prec / F2 / AUC) | Tuần 7 (Rec / Prec / F2 / AUC) |
|---|---|---|---|
| Rule: `cum_clicks < P25` | 0,187 / 0,397 / 0,210 / — | 0,210 / 0,405 / 0,232 / — | 0,213 / 0,367 / 0,232 / — |
| Rule: `avg_score < 50` | 0,197 / 0,652 / 0,229 / — | 0,301 / 0,703 / 0,340 / — | 0,349 / 0,785 / 0,392 / — |
| Rule: `n_missed >= 1` | 0,272 / 0,562 / 0,303 / — | 0,453 / 0,614 / 0,478 / — | 0,545 / 0,611 / 0,557 / — |
| Rule: `avg_score < 60` | 0,310 / 0,631 / 0,345 / — | 0,483 / 0,655 / 0,510 / — | 0,563 / 0,658 / 0,579 / — |
| Rule: `combo(sc<55 \| miss>=1 \| l>=2)` | 0,442 / 0,587 / 0,465 / — | 0,636 / 0,586 / 0,625 / — | 0,749 / 0,570 / 0,705 / — |
| **Logistic Regression (L2)** | 0,706 / 0,636 / **0,691** / **0,764** | 0,722 / 0,759 / **0,729** / **0,871** | 0,751 / 0,800 / **0,760** / **0,908** |
| **GBDT (depth=2, 50 trees)** | 0,695 / 0,736 / **0,703** / **0,823** | 0,756 / 0,819 / **0,768** / **0,904** | 0,760 / 0,838 / **0,775** / **0,928** |

## 5. Cách dùng với pipeline/dashboard hiện có (không sửa code)

- Trực tiếp trỏ thư mục **`new_dataset/v2`** trong Streamlit dashboard (`dashboard/app.py`).
- Khi muốn chạy `ML_PROFILE=uit ./run_all.sh` trên bản v2, sao lưu `new_dataset/csv/` rồi chép 7 CSV từ `new_dataset/v2/` vào `new_dataset/csv/` (vì `src/config.py` đọc cố định `new_dataset/csv` theo profile `uit`).
