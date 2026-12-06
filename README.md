# Hệ thống Cảnh báo Sớm Sinh viên Có Nguy cơ Rớt môn

Hiện thực của `Student_At_Risk_Early_Warning_Instruction.md` trên **hai bộ dữ liệu**:
OULAD thật (2013–2014) và bộ dữ liệu tổng hợp mới theo chương trình UIT khóa 19
(2024–2028) — cả hai dùng chung một pipeline, một code, không sửa logic.

> Kim chỉ nam: *"Tuần 5, sinh viên có risk = 0.74 vì giảm VLE activity + trễ 2 bài
> → hệ thống đề xuất giảng viên kiểm tra, không tự động xử phạt."*

## Chạy

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

./run_all.sh                  # OULAD gốc -> artifacts/
ML_PROFILE=uit ./run_all.sh   # bộ dữ liệu UIT -> artifacts_uit/

# Dashboard cảnh báo (Streamlit):
.venv/bin/python -m streamlit run dashboard/app.py
```

Dashboard nhận **đường dẫn thư mục chứa 7 CSV format OULAD bất kỳ** (mặc định là
`new_dataset/csv`), chọn model/tuần/chính sách ngưỡng, và hiển thị danh sách cảnh
báo: risk + top-k lý do SHAP + hành động đề xuất + disclaimer. Dataset mới **không
cần có nhãn** (`final_result`) — đúng use case thật: cảnh báo cho học kỳ đang diễn
ra. Nếu có nhãn, dashboard tính thêm recall/precision/APW ước lượng.

Chạy pipeline từng bước:

```bash
.venv/bin/python -m src.data_load       # 1. nạp + Veracity audit + data_hash
.venv/bin/python -m src.cohort          # 2. cohort + nhãn theo cutoff
.venv/bin/python -m src.features        # 3. snapshot tuần 3/5/7
.venv/bin/python -m src.leakage_tests   # 4. test leakage (chặn nếu fail)
.venv/bin/python -m src.split           # 5. split theo thời gian
.venv/bin/python -m src.train           # 6. train 9 cấu hình + chốt ngưỡng
.venv/bin/python -m src.fairness        # 7. fairness theo nhóm
.venv/bin/python -m src.alerts          # 8. cảnh báo + SHAP
```

## Bộ dữ liệu mới (profile `uit`) — bảo đảm tính mới

OULAD là dữ liệu 2013–2014. Bộ dữ liệu kèm theo mô phỏng **chương trình đào tạo
chính thức ngành An toàn Thông tin, UIT khóa 19 (2024)**:

- **39 môn × 7 học kỳ** (`2024A` → `2027A`, mỗi kỳ 14 tuần = 98 ngày), trích từ
  PDF kế hoạch giảng dạy chính thức; difficulty từng môn calibrate theo bảng điểm
  thật trong `Odoo Report.pdf` (MA006 Giải tích 6.0 → khó; IT006 Kiến trúc MT 9.1 → dễ).
  Các môn "chuyên ngành/tự chọn" (PDF chỉ ghi tên chung) được cụ thể hóa thành
  NT522–NT527 và ghi chú rõ trong generator.
- **~9.700 dòng studentInfo** / ~2.900 sinh viên, 1,33 triệu event VLE.
- **Ánh xạ:** `code_module` = mã môn UIT (IT001, NT140, ...); `region` = vùng Việt
  Nam; `final_result` theo thang UIT (Distinction ≥ 9.0/10 = ≥90/100).
- **Có cấu trúc nhân quả thật**: mỗi sinh viên có 3 biến tiềm ẩn (ability,
  diligence, risk_propensity) + "performance shock" riêng theo (sinh viên, môn)
  chỉ ảnh hưởng kết quả cuối kỳ mà feature tuần 3/5/7 không quan sát được —
  nên mô hình học được nhưng không rơi vào vùng leakage (AUC không chạm 1.0).

Chạy pipeline: `ML_PROFILE=uit ./run_all.sh` — split train `2024A..2026A`, val
`2026B`, test `2027A` (temporal, group-aware theo `id_student`).

Sinh lại bộ dữ liệu:

```bash
.venv/bin/python -m new_dataset.gen_dataset                 # ~10K studentInfo
.venv/bin/python -m new_dataset.gen_dataset --n-per-mp 60   # bản gọn để test
```

## Bốn chỗ OULAD thật khác tài liệu hướng dẫn

Đã kiểm chứng bằng cách đếm trực tiếp trên CSV:

| Tài liệu | Dữ liệu thật | Xử lý trong code |
|---|---|---|
| Base rate 20–30%, cần class weighting + SMOTE | **52,8%** (42–45% sau lọc cohort) | Bỏ weighting/SMOTE; điều khiển recall/precision bằng **ngưỡng** để giữ calibration |
| `score = -1` = không nộp | OULAD dùng `?`; không có `-1` | `na_values=['?']` mọi lần đọc |
| ~32.593 sinh viên | 32.593 **dòng** / 28.785 sinh viên | Group-aware split theo `id_student` |
| Tuần 3 có điểm đầu môn | Chỉ 11/22 module-presentation có bài đến hạn → 58% chưa có điểm | Missing-indicator, không fill 0 |

## Phát hiện chính: hai tiêu chí nghiệm thu của tài liệu loại trừ nhau

- §11.3 đòi **recall ≥ 0,70** ở tuần 5; §6.1 giới hạn **~10 cảnh báo/tuần**.
- Với base rate 0,378 (OULAD test), đạt recall 0,70 cần ≥ 31,7 cảnh báo/tuần kể cả
  khi precision = 100%. Với budget 10 cảnh báo, trần recall = 0,221 cho mọi mô hình.

Code không tự chọn một bên: `src/thresholds.py` xuất **3 chính sách ngưỡng**
(`recall_floor`, `precision_floor_050`, `apw_budget_10`) + bảng chứng minh số học
(`06_threshold_feasibility.csv`). Ngưỡng được **khóa trên validation trước khi
chạm test** (`06_locked_thresholds.json`).

## Kết quả

### OULAD (test 2014J, chính sách recall-first, sau isotonic calibration)

| Model | Tuần | AUC | PR-AUC | Recall | Precision | ECE |
|---|---|---|---|---|---|---|
| logistic (baseline) | 5 | 0,726 | 0,623 | 0,655 | 0,557 | 0,068 |
| **boosting** | 3 | 0,721 | 0,627 | 0,647 | 0,561 | 0,061 |
| **boosting** | 5 | 0,749 | 0,667 | **0,725** | 0,540 | 0,054 |
| **boosting** | 7 | 0,755 | 0,667 | **0,778** | 0,518 | 0,048 |

### Bộ dữ liệu UIT (test 2027A)

| Model | Tuần | AUC | PR-AUC | Recall | Precision | ECE |
|---|---|---|---|---|---|---|
| **boosting** | 3 | 0,932 | 0,884 | 0,619 | 0,872 | 0,038 |
| **boosting** | 5 | 0,963 | 0,930 | **0,834** | 0,897 | 0,027 |
| **boosting** | 7 | 0,987 | 0,966 | **0,880** | 0,924 | 0,025 |
| logistic | 5 | 0,948 | 0,908 | 0,887 | 0,815 | 0,028 |

(Số liệu UIT cao hơn OULAD vì dữ liệu mô phỏng có tín hiệu nhân quả đậm hơn dữ
liệu thật — đây là tính chất của dữ liệu tổng hợp, không phải mô hình tốt hơn.
Báo cáo phải ghi rõ điều này.)

Ở cả hai bộ dữ liệu: 4/4 test leakage PASS, SHAP spot-check khớp 100%, demographic
không nằm trong feature space (có assert tự động).

## Nghiệm thu (§11.3) trên OULAD

| # | Tiêu chí | Trạng thái |
|---|---|---|
| 1 | Recall đạt ngưỡng công bố trước | w3 0,647 ≥ 0,60 ✓ · w5 0,725 ≥ 0,70 ✓ · w7 0,778 < 0,80 ✗ (thiếu 0,022) |
| 2 | ECE < 0,05 sau calibration | w7 = 0,048 ✓ · w3 = 0,061, w5 = 0,054 ✗ (boosting) |
| 3 | Equalized odds có báo cáo | ✓ đã đo; `age_band` gap lớn nhất; biện pháp giảm chưa triển khai |
| 4 | SHAP khớp dữ liệu | ✓ spot-check khớp 100% |
| 5 | Không feature tương lai | ✓ 4 test tự động PASS |
| 6 | Tài liệu ngưỡng/trade-off | ✓ 3 chính sách + feasibility table |

## Fairness: loại demographic khỏi feature vẫn chưa đủ

5 thuộc tính nhạy cảm không vào feature space (có `assert_no_sensitive_in_features()`
kiểm tra cả trong model bundle). Nhưng trên OULAD, `age_band` vẫn có TPR gap
0,12–0,17 (nhóm `55<=` bị bắt kém nhất) — đúng cảnh báo §3.5 về **proxy gián tiếp
qua hành vi**. Trên UIT, `region` và `imd_band` có equalized-odds gap ~0,15–0,20.
Fairness phải được *đo*, không được *giả định*. Biện pháp giảm (threshold theo
nhóm / reweighting) là bước tiếp theo, chưa triển khai.

## Dashboard (`dashboard/app.py`)

- **Input:** thư mục dataset OULAD-format bất kỳ (validate schema 7 bảng trước,
  fail-loud kèm bảng thiếu gì); chọn bộ model (OULAD/UIT), mô hình, tuần 3/5/7,
  chính sách ngưỡng, số lý do SHAP, số cảnh báo hiển thị.
- **Xử lý:** dùng chính `build_snapshot()` của pipeline (một code path duy nhất —
  không có feature skew giữa training và inference); model bundle có provenance
  (`profile`, `data_hash`, `git_commit`) nên dashboard **cảnh báo khi dùng nhầm
  model của profile khác**.
- **Output:** metric tổng quan (cohort size, risk TB, số cảnh báo, APW); bảng cảnh
  báo xếp theo risk; chi tiết từng sinh viên với câu đúng dạng kim chỉ nam
  (*"Tuần 5, sinh viên X có risk = 0.74 vì ... → đề xuất giảng viên kiểm tra"*),
  bảng evidence SHAP + giá trị feature thật để spot-check; disclaimer ở mọi màn hình.
- **An toàn:** xác suất =1.0 hiển thị ">0.99" (không tạo cảm giác chắc chắn tuyệt
  đối); logistic dùng giải thích tuyến tính từ `coef_` thay vì TreeExplainer;
  không có bất kỳ nhãn năng lực hay hành động trừng phạt nào trong UI.

## Cấu trúc

```
src/config.py          hằng số, DATA_PROFILE (oulad|uit), split theo profile
src/data_load.py       nạp 7 bảng từ thư mục bất kỳ, na_values='?', audit, data_hash nội dung
src/cohort.py          cohort còn hiệu lực + nhãn tại từng cutoff
src/features.py        build_snapshot(w) DUY NHẤT cho cả 3 tuần
src/leakage_tests.py   4 test leakage, chạy TRƯỚC train
src/split.py           temporal + group-aware split
src/models.py          3 model + isotonic calibration (FrozenEstimator)
src/metrics.py         recall/precision/F2/PR-AUC/ECE/Brier/recall@k/Wilson/APW
src/thresholds.py      3 chính sách ngưỡng + bảng feasibility
src/train.py           train 9 cấu hình, khóa ngưỡng, provenance vào model bundle
src/fairness.py        metric theo nhóm, equalized odds, calibration theo nhóm
src/alerts.py          cảnh báo + SHAP + spot-check
dashboard/app.py       Streamlit dashboard (deliverable 5)
new_dataset/gen_dataset.py   generator bộ dữ liệu UIT
new_dataset/csv/       7 CSV đã sinh (~10K studentInfo)
artifacts/             kết quả OULAD
artifacts_uit/         kết quả UIT
```

## Ghi chú trung thực về giới hạn

- **T3 perturbation ở tuần 7 yếu hơn w3/w5**: `studentVle` bị cắt tại ngày 49 ngay
  lúc load — lớp phòng thủ tốt nhưng khiến test này ít lực ở cutoff cuối (đã bổ
  sung assessment có deadline trong (49,63] ở generator UIT để test vẫn có dữ liệu).
- **Chuẩn hóa per-module tính trong cohort của snapshot**, gồm cả sinh viên
  val/test cùng presentation — point-in-time về thời gian thì đúng, chưa tách hoàn
  toàn theo split. Ảnh hưởng nhỏ (không chạm nhãn) nhưng là khoảng trống đã biết.
- **`CalibratedClassifierCV` với FrozenEstimator dùng cv mặc định (5 fold)** trên
  validation; với val set nhỏ, isotonic có thể hơi overfit. Cải thiện: PredefinedSplit
  hoặc cv=2. Chưa triển khai.
- **Chưa làm**: hyperparameter sweep, multi-seed, monitoring/drift (§9),
  governance (§10) — các phần này là deliverable tài liệu.
- APW recall-first trên OULAD là 53–67 cảnh báo/tuần/lớp 120 SV — vượt xa budget
  §6.1; đó là hệ quả trực tiếp của mâu thuẫn hai tiêu chí, không phải lỗi cài đặt.
