# Hệ thống Cảnh báo Sớm Sinh viên Có Nguy cơ Rớt môn

Hệ thống cảnh báo sớm sinh viên có nguy cơ rớt/rút môn theo kiến trúc **point-in-time**, triển khai trên **một pipeline duy nhất** (`src/`) hỗ trợ cả dữ liệu **OULAD thật (2013–2014)** và **bộ dữ liệu tổng hợp UIT v2 mới** (11 ngành đại trà Khóa 2024 / K19, 2024–2028) — **không sửa logic pipeline** giữa các bộ dữ liệu.

> **Kim chỉ nam (human-in-the-loop):** *"Tuần 5, sinh viên có xác suất rủi ro 0,74 vì giảm tương tác học liệu + trễ 2 bài → hệ thống gợi ý giảng viên liên hệ hỗ trợ, không tự động đánh giá năng lực hay xử phạt."*

---

## Thông tin nhóm — Nhóm 5

| MSSV | Họ và tên |
|---|---|
| `24521940` | Phan Lê Tuấn |
| `24521749` | Hồ Ngọc Vương Thương |
| `24521791` | Ngô Văn Tĩnh |

---

## Mô tả bài toán

- **Đầu vào:** 7 bảng CSV chuẩn OULAD gồm thông tin đăng ký môn (`studentInfo`, `studentRegistration`), danh mục môn (`courses`), bài đánh giá (`assessments`, `studentAssessment`), tài nguyên và nhật ký học tập LMS (`vle`, `studentVle`). Dữ liệu suy luận **không cần nhãn `final_result`**.
- **Đầu ra:** Xác suất rủi ro đã hiệu chỉnh (calibrated probability), mức cảnh báo theo ngưỡng khóa cứng, top lý do giải thích (SHAP / đóng góp tuyến tính), và gợi ý hỗ trợ cho giảng viên.
- **Nhãn mục tiêu:** Nhị phân — `1` nếu `final_result` ∈ {`Fail`, `Withdrawn`}, `0` nếu ∈ {`Pass`, `Distinction`}.
- **Mốc dự đoán (cutoff):** Cuối **tuần 3 (ngày 21)**, **tuần 5 (ngày 35)**, **tuần 7 (ngày 49)**. Chỉ dùng dữ liệu phát sinh với `date <= 7*w`; sinh viên đã rút môn trước cutoff được loại khỏi cohort của mốc đó.
- **Ràng buộc cốt lõi:** Chống rò rỉ dữ liệu theo thời gian và theo cá nhân sinh viên; không dùng thuộc tính nhạy cảm (`gender`, `region`, `imd_band`, `age_band`, `disability`) làm feature nhưng bắt buộc đo fairness sau dự đoán; quyết định can thiệp thuộc về con người.

---

## Giải pháp và kiến trúc

```text
7 CSV (OULAD / UIT v1 / UIT v2)
  → src.data_load     (na_values='?', Veracity audit, data_hash)
  → src.cohort        (lọc sinh viên còn hiệu lực & gán nhãn theo cutoff w ∈ {3, 5, 7})
  → src.features      (build_snapshot(w) DUY NHẤT: 69/71/73 feature point-in-time)
  → src.leakage_tests (4 nhóm test T1–T4, chặn pipeline nếu fail)
  → src.split         (temporal + group-aware theo id_student)
  → src.train         (3 họ mô hình × 3 tuần = 9 cấu hình + isotonic calibration + khóa ngưỡng trên val)
  → src.fairness      (đo equalized odds, TPR/FPR/ECE gap trên 5 thuộc tính nhạy cảm)
  → src.alerts        (sinh cảnh báo + SHAP + spot-check khớp snapshot)
  → Dashboard Streamlit:
       • /             (Quản trị viên — dashboard/app.py, chỉ số kỹ thuật & SHAP)
       • /giang-vien   (Giảng viên — dashboard/pages/giang-vien.py, chỉ đọc, bảng điểm & liên hệ SV)
```

| Thành phần | Thiết kế kỹ thuật |
|---|---|
| **Feature pipeline dùng chung** | Một hàm `build_snapshot(week)` cho cả train, test và dashboard — tránh lệch feature giữa huấn luyện và suy luận. |
| **3 họ mô hình (`src/models.py`)** | `logistic` (baseline L2 + missing-indicator), `boosting` (LightGBM cây nông `max_depth=4, num_leaves=15`), `time_aware` (LightGBM chỉ dùng chuỗi thời gian, delta/slope, gap, tiến độ nộp bài & `score_trend`; bỏ các feature điểm tổng hợp tĩnh). |
| **Xử lý mất cân bằng & Calibration** | Base rate thực tế `38–45%` nên không dùng `class_weight`/SMOTE; hiệu chỉnh xác suất bằng `CalibratedClassifierCV(FrozenEstimator(...), method="isotonic")` trên tập validation và điều khiển Recall/Precision bằng ngưỡng. |
| **Chính sách ngưỡng (`src/thresholds.py`)** | Xuất 3 chính sách (`recall_floor`, `precision_floor_050`, `apw_budget_10`), khóa trên validation (`06_locked_thresholds.json`) trước khi chấm test. |
| **Giải thích & an toàn** | LightGBM dùng SHAP `TreeExplainer`, `logistic` dùng đóng góp tuyến tính từ `coef_`. Cổng `/giang-vien` tách biệt hoàn toàn, chỉ đọc dataset và lưu lịch sử gửi thông báo ở thư mục riêng. |

---

## Khắc phục sau báo cáo giữa kỳ: Bộ dữ liệu mới `new_dataset/v2/` (UIT K2024 — 11 ngành đại trà)

So với **OULAD** (dữ liệu 2013–2014 của Open University Anh) và **UIT v1** (`new_dataset/csv/`, chỉ có 1 ngành `ATTT`, 39 môn và cơ chế tuyến tính quá đơn giản), bộ dữ liệu **UIT v2 (`new_dataset/v2/`)** được thiết kế lại toàn bộ để bám sát chương trình đào tạo và hành vi học vụ thực tế tại UIT mà vẫn **giữ nguyên 100% schema 7 bảng CSV chuẩn OULAD**:

- **Phủ đủ 11 ngành đại trà (Chương trình Chuẩn) Khóa 2024 (K19):** `ATTT`, `MMT&TTDL`, `CNTT`, `HTTT`, `KHDL`, `KHMT`, `TTNT`, `KTMT`, `TKVM`, `KTPM`, `TMDT` (loại trừ Việt–Nhật, Tài năng, Liên thông, Văn bằng 2), trích từ 11 file PDF kế hoạch đào tạo (lưu cục bộ, không đưa lên git).
- **Quy mô thực tế hơn:** **186 lớp mở môn (`152` môn duy nhất)** qua 7 học kỳ (`2024A` → `2027A`, mỗi kỳ 14 tuần = 98 ngày); học kỳ test `2027A` có **30 môn** phủ cả 11 ngành (thay vì 3 môn ở v1).
- **Bảo vệ quyền riêng tư:** Cấu trúc tín chỉ, thang điểm và thành phần đánh giá tham chiếu từ bảng điểm mẫu thực tế — **tuyệt đối không sao chép tên, ngày sinh hay MSSV thật**. Toàn bộ `id_student` là **5.280 MSSV giả lập 8 chữ số** bắt đầu bằng `2452` (`24520001..24529999`, bỏ qua dải dự phòng `24521700..24521799`).
- **Tài nguyên LMS đa dạng hơn:** `3.907` tài nguyên thuộc `12` loại hoạt động Moodle (`vle.csv`), chỉ khuyết `28,6%` `week_from` (v1 khuyết `100%`).
- **Dữ liệu nhiễu và ngoại lệ thật:** Có điểm khuyết `'?'` (`1,41%`), điểm miễn/bảo lưu `is_banked = 1` (`1,82%`), truy cập sớm trước khai giảng `date < 0` (`7,86%` trong phần `date <= 49`), nộp sớm `date_submitted < 0` (`1,37%`), và `71,9%` sinh viên học nhiều môn qua nhiều kỳ.

### Quy đổi thành phần bảng điểm UIT ↔ Schema 7 bảng OULAD

| Thành phần học vụ UIT | Biểu diễn trong `new_dataset/v2/` |
|---|---|
| MSSV 8 chữ số (`2452xxxx`) | `id_student` (`5.280` MSSV giả lập duy nhất) |
| Tải tín chỉ học kỳ (`12–24` TC) | `studied_credits` (`12..24` thay vì `60/120/180/240` kiểu Anh) |
| Điểm miễn (`M`, vd. `ENG01/02/03`) & bảo lưu lab khi học lại | `studentAssessment.is_banked = 1` (`1.472` dòng = `1,82%`) |
| Điểm quá trình (`QT`), Thực hành/Lab (`TH`), Giữa kỳ/Đồ án (`GK`) | `assessments.assessment_type = "TMA"` |
| Quiz / Trắc nghiệm trực tuyến trên Courses/Moodle | `assessments.assessment_type = "CMA"` |
| Thi cuối kỳ (`CK`, trọng số `40%–50%`, `20%` với môn Giới thiệu ngành) | `assessments.assessment_type = "Exam"`, `date = "?"` |
| Thang điểm 100 UIT | `>= 90,0` (A+) → `Distinction` · `50,0–89,9` (C..A) → `Pass` · `< 50,0` (D..F) hoặc điểm liệt `CK < 25` → `Fail` · rút môn → `Withdrawn` |
| Học kỳ & split theo thời gian | `code_presentation`: train `2024A..2026A`, val `2026B`, test `2027A` (group-aware theo `id_student`) |

### So sánh nhanh v1 (`new_dataset/csv/`) → v2 (`new_dataset/v2/`)

| Hạng mục | UIT v1 (`new_dataset/csv/`) | UIT v2 (`new_dataset/v2/`) |
|---|---|---|
| Số ngành đại trà | 1 (`ATTT`) | **11 ngành** (toàn bộ hệ đại trà K2024) |
| `courses.csv` | `39` dòng / `39` môn (test chỉ `3` môn) | **`186` dòng / `152` môn** (test `30` môn) |
| `assessments.csv` | `273` bài (1 mẫu cứng, `CK = 10%`) | **`1.164` bài** (6 mẫu: `PRACTICE`, `THEORY_MATH`, `THEORY_POL`, `THEORY_ENG`, `INTRO`, `PROJECT`; `CK = 40–50%`) |
| `vle.csv` | `702` site / `6` loại / `100%` khuyết `week_from` | **`3.907` site / `12` loại Moodle** / `28,6%` khuyết `week_from` |
| `studentInfo.csv` | `9.742` dòng / `2.887` ID 6 chữ số | **`18.763` dòng / `5.280` MSSV `2452xxxx`** |
| `studied_credits` | `60 / 120 / 180 / 240` (UK OU) | **`12..24` TC** (chuẩn UIT) |
| `age_band` / `highest_education` | Có cả `55<=` và `Sau đại học` | Thực tế K2024 đại trà (`0-35`: 97,4%, `35-55`: 2,6%; `THPT`: 89,9%, `Cao đẳng`: 7,9%, `Đại học`: 2,2%) |
| `studentAssessment.csv` | `51.767` dòng (`is_banked=1`: `0`) | **`80.898` dòng** (`is_banked=1`: `1.472` [`1,82%`], `score='?'`: `1.144` [`1,41%`]) |
| `studentVle.csv` | `1.330.579` dòng (`40,53 MB`) | **`1.291.668` dòng (`41,83 MB`)**, `0` dòng sau `date_unregistration` |
| `final_result` | Pass `50,8%`, Dist `7,5%`, Fail `13,2%`, WD `28,5%` | **Pass `50,3%`, Dist `7,3%`, Fail `21,4%`, WD `21,0%`** (base rate gốc `0,4239`) |

*(Chi tiết thêm xem tại [new_dataset/v2/README.md](new_dataset/v2/README.md).)*

### Cơ chế sinh dữ liệu phi tuyến (vì sao rule-based không còn theo kịp trên v2)

Ở v1, chỉ một điều kiện `avg_score < 50` ở tuần 5 đã đạt Precision `0,9392` và Accuracy `0,8477` — quá dễ so với thực tế. Ở **v2**, bộ sinh `new_dataset/gen_dataset_v2.py` mô phỏng **7 archetype hành vi phi tuyến** kết hợp tương tác `studied_credits × num_of_prev_attempts × course_difficulty`, drift giữa các học kỳ, hiệu ứng proxy hạ tầng nhẹ theo vùng/IMD và biến cố cuối kỳ (`exam/performance shock`):

- `steady` (`24,9%`) — học đều, ổn định.
- `offline_indep` (`13,9%`) — ít click LMS nhưng tự học tốt *(phá rule `cum_clicks < P25`)*.
- `late_bloomer` (`13,1%`) — điểm đầu thấp hoặc trễ bài nhưng tiến bộ rõ *(phá rule `avg_score < 50`)*.
- `disengager` (`15,5%`) — khởi đầu ổn nhưng tụt nhịp từ tuần 3–6 *(lọt lưới rule điểm đầu kỳ)*.
- `lab_copier` (`12,2%`) — điểm QT/Lab đầu kỳ ổn nhưng học dồn, dễ rớt thi cuối kỳ.
- `struggler` (`12,3%`) — gặp khó khăn xuyên suốt.
- `shock_risk` (`8,1%`) — biến cố đột ngột không quan sát được hoàn toàn trước cutoff.

Đối đầu trực tiếp trên **cùng tập test `2027A` (tuần 5, `n = 2.284`, `base_rate = 0,4199`)** với pipeline gốc `src/` giữ nguyên (`artifacts_uit_v2/`):

| Phương pháp | Recall | Precision | F2 | Accuracy | APW (/120 SV) | AUC |
|---|---:|---:|---:|---:|---:|---:|
| `Rule: cum_clicks < P25(train)` | 0,2096 | 0,4052 | 0,2320 | 0,5390 | 26,1 | — |
| `Rule: avg_score < 50` | 0,3014 | 0,7032 | 0,3402 | 0,6532 | 21,6 | — |
| `Rule: combo(sc<55 \| miss>=1 \| late>=2)` | 0,6361 | 0,5860 | 0,6254 | 0,6585 | 54,7 | — |
| `Rule(tuned val): sc<65 \| miss>=1 \| gap>=10` | 0,7946 | 0,5674 | 0,7357 | 0,6594 | 70,6 | — |
| **`ML: boosting` (locked `τ = 0,6484`)** | 0,6976 | **0,8768** | 0,7273 | **0,8319** | **40,1** | **0,9153** |
| **`ML: boosting` (@ cùng APW `combo`)** | **0,8874** | **0,7394** | **0,8532** | **0,8214** | 60,5 | **0,9153** |
| **`ML: boosting` (@ cùng APW `tuned`)** | **0,9479** | **0,6502** | **0,8684** | **0,7640** | 73,5 | **0,9153** |

Ở tuần 5, `Rule: avg_score < 50` bỏ sót gần **70%** sinh viên nguy cơ; `Rule: cum_clicks < P25` có Precision `0,4052` (thấp hơn cả `base_rate = 0,4199`); còn `ML: boosting` ở ngưỡng khóa cứng `τ = 0,6484` **giảm 43% tải cảnh báo** so với `Rule(tuned val)` (`70,6 → 40,1`) mà Precision tăng `+30,9` điểm phần trăm (`56,7% → 87,7%`).

---

## Hướng dẫn cài đặt và chạy

### 1. Cài thư viện

```bash
# macOS / Linux
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

```powershell
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

### 2. Chạy Dashboard (2 trang tách biệt)

```bash
python -m streamlit run dashboard/app.py
```

- **Trang Quản trị viên (`/` — [dashboard/app.py](dashboard/app.py)):** giữ nguyên giao diện kỹ thuật cũ, cho phép nhập thư mục dataset 7 CSV bất kỳ (mặc định `new_dataset/csv`; chọn `UIT (artifacts_uit)` hoặc `OULAD (artifacts)`), chọn model/tuần/chính sách ngưỡng và kiểm tra giải thích SHAP chi tiết. Dataset mới **không cần nhãn `final_result`**.
- **Cổng Giảng viên (`/giang-vien` — [dashboard/pages/giang-vien.py](dashboard/pages/giang-vien.py)):** trang **chỉ đọc** mới, **mặc định nạp thẳng `new_dataset/v2` + `artifacts_uit_v2`**, dùng ngôn ngữ học vụ (không hiển thị thuật ngữ mô hình), gồm 3 bước nối tiếp:
  1. Chọn học kỳ, tuần và **11 ngành đại trà** (`course_catalog.json`), tìm theo **MSSV (`2452xxxx`) / mã môn**, lọc mức cảnh báo.
  2. Xem **bảng điểm quá trình thực tế** kèm **13 mẫu lý do JSON** (`dashboard/lecturer/templates.json`) — bấm **“Đối chiếu trên bảng”** để tô sáng đúng dòng/ô điểm liên quan (hoặc khung hoạt động học liệu).
  3. **Gửi thông báo & đặt lịch gặp chủ động** qua form có kiểm tra lỗi → *Xem trước* → *Xác nhận gửi*. Khi chưa cấu hình biến môi trường SMTP, hệ thống chạy **chế độ thử nghiệm (dev)**, ghi file `.eml` vào `dashboard/lecturer_storage/dev_outbox/` và lưu lịch sử tách biệt khỏi dataset.

### 3. Sinh lại bộ dữ liệu UIT v2

```bash
python new_dataset/gen_dataset_v2.py --out new_dataset/v2 --seed 42
```

### 4. Chạy pipeline huấn luyện (`src/`)

```bash
# macOS / Linux (run_all.sh dùng .venv/bin/python)
./run_all.sh                  # OULAD gốc -> artifacts/
ML_PROFILE=uit ./run_all.sh   # profile uit (đọc new_dataset/csv) -> artifacts_uit/
```

Chạy từng bước (hoặc trên Windows PowerShell với `python` trong venv):

```bash
python -m src.data_load       # 1. nạp + Veracity audit + data_hash
python -m src.cohort          # 2. cohort + nhãn theo cutoff
python -m src.features        # 3. snapshot tuần 3/5/7
python -m src.leakage_tests   # 4. test leakage (chặn nếu fail)
python -m src.split           # 5. split theo thời gian + group-aware
python -m src.train           # 6. train 9 cấu hình + calibrate + chốt ngưỡng
python -m src.fairness        # 7. fairness theo nhóm (5 thuộc tính)
python -m src.alerts          # 8. cảnh báo + SHAP + spot-check
```

> **Lưu ý:** Trong [src/config.py](src/config.py), profile `uit` hiện trỏ cố định tới `new_dataset/csv` và `artifacts_uit/`. Thư mục `artifacts_uit_v2/` trong repo là kết quả chạy **nguyên vẹn pipeline `src/`** trên `new_dataset/v2/` (chỉ tạm trỏ nguồn dữ liệu khi chạy). Nếu muốn tái chạy `./run_all.sh` bằng bản v2 mà không sửa `src/config.py`, hãy sao lưu `new_dataset/csv/` rồi chép 7 CSV từ `new_dataset/v2/` sang.

---

## Kết quả đạt được

### 1. Bộ dữ liệu UIT v2 — `artifacts_uit_v2/` (test `2027A`, `data_hash = 7d898eb8a74fc391`)

| Model | Tuần | AUC | PR-AUC | Recall | Precision | F2 | ECE | APW | `τ` khóa |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `logistic` | 3 | 0,8258 | 0,7783 | 0,5334 | 0,7898 | 0,5704 | 0,0258 | 36,4 | 0,5424 |
| **`boosting`** | 3 | **0,8584** | **0,8245** | 0,5167 | **0,8389** | 0,5597 | 0,0355 | 33,2 | 0,6083 |
| `time_aware` | 3 | 0,7934 | 0,7456 | 0,6614 | 0,7253 | 0,6733 | 0,0284 | 49,1 | 0,5306 |
| `logistic` | 5 | 0,9023 | 0,8694 | 0,7445 | 0,8264 | 0,7596 | 0,0333 | 45,4 | 0,5845 |
| **`boosting`** | 5 | **0,9153** | **0,8877** | 0,6976 | **0,8768** | 0,7273 | 0,0292 | **40,1** | 0,6484 |
| `time_aware` | 5 | 0,8772 | 0,8354 | 0,6778 | 0,8270 | 0,7032 | 0,0223 | 41,3 | 0,6000 |
| `logistic` | 7 | 0,9237 | 0,8840 | 0,7174 | 0,8703 | 0,7436 | 0,0214 | 37,6 | 0,4966 |
| **`boosting`** | 7 | **0,9353** | **0,8957** | 0,7948 | 0,8627 | **0,8075** | **0,0148** | 42,1 | 0,4334 |
| `time_aware` | 7 | 0,9006 | 0,8481 | 0,8170 | 0,7652 | 0,8061 | 0,0255 | 48,8 | 0,3704 |

Kiểm chứng chất lượng trên `artifacts_uit_v2/`:
- **Leakage (`04_leakage_tests.csv`):** **TẤT CẢ TEST PASS** (`T1` đơn điệu 7 feature tích lũy; `T2` cô lập nhãn/Exam; `T3` xóa `261.935` / `244.803` / `14.380` dòng tương lai ở w3/w5/w7 → snapshot không đổi; `T4` gắn cờ `5` feature có coverage `< 50%` ở tuần 3 và dùng kèm missing-indicator).
- **Calibration:** **9/9 cấu hình đều đạt `ECE < 0,04`** (tốt nhất `0,0148` ở `boosting` tuần 7).
- **Cảnh báo & SHAP (`08_alerts.csv`, `08_shap_spot_check.csv`):** Sinh `664` / `763` / `750` cảnh báo (w3/w5/w7); spot-check **`90/90` (`100%`) khớp giá trị snapshot → PASS**.
- **Học tương tác thật:** `boosting` vượt `logistic` ở cả 3 tuần, và `time_aware` (chỉ dùng chuỗi thời gian & xu hướng, bỏ các feature điểm tổng hợp tĩnh) vẫn đạt `AUC 0,7934–0,9006` (tăng mạnh so với `0,6464–0,7177` ở v1).

### 2. Đối chiếu với OULAD thật và UIT v1

| Bộ dữ liệu | Model | Tuần | AUC | PR-AUC | Recall | Precision | ECE |
|---|---|---:|---:|---:|---:|---:|---:|
| **OULAD thật** (test `2014J`) | `logistic` | 5 | 0,726 | 0,623 | 0,655 | 0,557 | 0,068 |
| **OULAD thật** (test `2014J`) | `boosting` | 3 | 0,721 | 0,627 | 0,647 | 0,561 | 0,061 |
| **OULAD thật** (test `2014J`) | `boosting` | 5 | 0,749 | 0,667 | 0,725 | 0,540 | 0,054 |
| **OULAD thật** (test `2014J`) | `boosting` | 7 | 0,755 | 0,667 | 0,778 | 0,518 | 0,048 |
| **UIT v1** (`artifacts_uit/`, test `2027A`) | `boosting` | 3 | 0,9318 | 0,8835 | 0,6189 | 0,8723 | 0,0378 |
| **UIT v1** (`artifacts_uit/`, test `2027A`) | `boosting` | 5 | 0,9634 | 0,9303 | 0,8341 | 0,8967 | 0,0272 |
| **UIT v1** (`artifacts_uit/`, test `2027A`) | `boosting` | 7 | 0,9866 | 0,9664 | 0,8802 | 0,9235 | 0,0252 |

*(Số liệu UIT v1/v2 cao hơn OULAD thật vì là dữ liệu tổng hợp có tín hiệu nhân quả rõ hơn — không phải do mô hình tốt hơn. Tuy nhiên, v2 đã kéo độ khó về thực tế hơn nhiều so với v1 và loại bỏ tình trạng rule đơn đạt 94% precision.)*

### 3. Bốn điểm OULAD thật khác tài liệu hướng dẫn

Đã kiểm chứng bằng cách đếm trực tiếp trên CSV:

| Tài liệu hướng dẫn | Dữ liệu thật | Xử lý trong code |
|---|---|---|
| Base rate 20–30%, cần class weighting + SMOTE | **52,8%** (42–45% sau lọc cohort) | Bỏ weighting/SMOTE; điều khiển recall/precision bằng **ngưỡng** để giữ calibration |
| `score = -1` = không nộp | OULAD & UIT dùng `'?'`; không có `-1` | `na_values=['?']` mọi lần đọc |
| ~32.593 sinh viên | `32.593` **dòng** / `28.785` sinh viên | Group-aware split theo `id_student` |
| Tuần 3 có điểm đầu môn | Chỉ 11/22 module-presentation có bài đến hạn → 58% chưa có điểm | Missing-indicator, không fill `0` |

### 4. Phát hiện chính: Hai tiêu chí nghiệm thu loại trừ nhau

- Tài liệu §11.3 đòi **recall ≥ 0,60 / 0,70 / 0,80** (tuần 3/5/7), nhưng §6.1 giới hạn **~10 cảnh báo/tuần/lớp 120 SV**.
- Trên **OULAD test** (base rate tuần 5 = `0,378`), đạt recall `0,70` cần ≥ `31,7` cảnh báo/tuần kể cả khi precision = `100%`; với budget `10` cảnh báo, trần recall chỉ `0,221`.
- Trên **UIT v2 test** (`2027A`, `06_threshold_feasibility.csv`), mâu thuẫn tương tự ở cả 3 tuần:

| Tuần | Base rate (`2027A`) | Recall mục tiêu | APW tối thiểu (kể cả Prec 100%) | Trần Recall tại APW = 10 | Tương thích |
|---|---:|---:|---:|---:|---|
| 3 | 0,4486 | 0,60 | `32,3` | 0,1858 | `False` |
| 5 | 0,4199 | 0,70 | `35,3` | 0,1985 | `False` |
| 7 | 0,3806 | 0,80 | `36,5` | 0,2190 | `False` |

`src/thresholds.py` không tự chọn một bên mà xuất **3 chính sách ngưỡng** (`recall_floor`, `precision_floor_050`, `apw_budget_10`) và **khóa ngưỡng trên tập validation (`2026B`)** trước khi chạm test (`06_locked_thresholds.json`).

### 5. Fairness: Loại thuộc tính nhạy cảm khỏi feature vẫn chưa đủ

Cả 5 thuộc tính nhạy cảm (`gender`, `region`, `imd_band`, `age_band`, `disability`) đều không nằm trong feature space (có `assert_no_sensitive_in_features()` tự động). Tuy nhiên:
- **Trên UIT v2 (`07_fairness_gaps.csv`):** Đủ cỡ mẫu đo cả **5/5 thuộc tính (`45` cấu hình)** kể cả `disability`. `gender` (`0,0060–0,0404` ở `boosting`) và `disability` (`0,0123–0,0562`) khá cân bằng, nhưng vẫn có **`20/45` cấu hình có `equalized_odds_gap > 0,10`** — tập trung ở `region` (vd. `boosting` w3 `0,1732`, w5 `0,1176`, nhóm thấp nhất `Tây Nguyên`) và `imd_band` (`0,1392–0,1565`). Đây là bằng chứng rõ của **proxy gián tiếp qua hành vi**.
- **Trên OULAD:** `age_band` có TPR gap `0,12–0,17` (nhóm `55<=` bị bắt kém nhất).

Biện pháp giảm thiểu (ngưỡng theo nhóm / reweighting) chưa triển khai — là bước tiếp theo.

---

## Cấu trúc thư mục

```text
src/                             pipeline dùng chung (không sửa khi đổi dataset)
  config.py                      DATA_PROFILE (oulad|uit), split theo profile
  data_load.py                   nạp 7 bảng CSV, na_values='?', Veracity audit, data_hash
  cohort.py                      cohort còn hiệu lực + nhãn tại từng cutoff
  features.py                    build_snapshot(w) DUY NHẤT cho cả 3 tuần
  leakage_tests.py               4 nhóm test leakage, chặn nếu fail
  split.py                       temporal + group-aware split theo id_student
  models.py                      logistic, boosting (LightGBM), time_aware + isotonic
  metrics.py                     AUC, PR-AUC, F2, ECE, Brier, recall@k, APW
  thresholds.py                  3 chính sách ngưỡng + bảng feasibility
  train.py                       train 9 cấu hình, khóa ngưỡng, lưu provenance
  fairness.py                    đo metric & equalized odds theo 5 thuộc tính nhạy cảm
  alerts.py                      sinh cảnh báo + SHAP + spot-check

new_dataset/
  gen_dataset_v2.py              generator bộ dữ liệu UIT v2 (11 ngành đại trà K2024)
  v2/                            7 CSV v2 (~18,8K studentInfo, 1,29M studentVle) + README.md
  csv/                           7 CSV v1 cũ (~9,7K studentInfo, chỉ ngành ATTT)

dashboard/
  app.py                         dashboard quản trị viên (/) — giữ nguyên
  pages/giang-vien.py            cổng giảng viên chỉ đọc (/giang-vien) — mặc định nạp v2
  lecturer/                      engine.py, notifier.py, templates.json (13 mẫu), course_catalog.json

artifacts_uit_v2/                kết quả chạy pipeline gốc trên new_dataset/v2/
artifacts_uit/                   kết quả UIT v1
open+university+learning+analytics+dataset/   dữ liệu OULAD gốc (2013–2014)
```

---

## Ghi chú trung thực về giới hạn

- **Nguồn ánh xạ ngành & tên môn:** Format CSV gốc chuẩn OULAD không có cột `major` hay tên môn, nên cổng `/giang-vien` dùng bảng tham chiếu ngoài `dashboard/lecturer/course_catalog.json` (các môn đại cương/cơ sở ngành dùng chung giữa nhiều ngành).
- **Ẩn danh & cắt thời gian:** Không có họ tên thật của sinh viên (tìm kiếm theo MSSV giả lập `2452xxxx`/mã môn) và không có điểm thi cuối kỳ (`Exam`) trong bảng điểm quá trình tại tuần 3/5/7.
- **Định tuyến `dashboard/app.py`:** Trang quản trị `/` hiện giữ nguyên danh sách chọn model bundle (`artifacts_uit`, `artifacts`) để không thay đổi code cũ; trang `/giang-vien` nạp trực tiếp `new_dataset/v2` và `artifacts_uit_v2`.
- **Recall khóa cứng hơi dưới mục tiêu ở `boosting` w3/w5 trên v2:** Do không chạm lại ngưỡng sau khi khóa trên `2026B`, recall test tuần 3 là `0,5167` (mục tiêu `0,60`) và tuần 5 là `0,6976` (mục tiêu `0,70`).
- **Chuẩn hóa per-module** tính trong cohort của snapshot (gồm cả val/test cùng presentation) — đúng point-in-time về thời gian nhưng chưa tách hoàn toàn theo split.
- **Chưa triển khai:** giảm thiểu fairness (group-specific threshold / reweighting), hyperparameter sweep, multi-seed, monitoring/drift (§9), và governance (§10).
- **Mâu thuẫn APW vs Recall:** Ở `recall_floor`, APW vẫn là `40,1` cảnh báo/tuần (v2) và `53–67` (OULAD), vượt ngân sách `10` cảnh báo/tuần — hệ quả toán học tất yếu khi `base_rate` cao (`0,38–0,42`).
