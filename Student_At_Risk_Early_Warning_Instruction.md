# Hệ thống Cảnh báo Sớm Sinh viên Có Nguy cơ Học kém/Rớt môn

**Tài liệu Hướng dẫn Dự án Đầy đủ (Full Instruction Document)**

> **Kim chỉ nam xuyên suốt:** *"Tuần 5, sinh viên có risk = 0.74 vì giảm VLE activity + trễ 2 bài → hệ thống đề xuất giảng viên kiểm tra, không tự động xử phạt."*

**Dữ liệu tham khảo:** OULAD (Open University Learning Analytics Dataset) — https://research.stem.open.ac.uk/ouanalyse/dataset/

**Nền tảng lý thuyết:** *Machine Learning Systems*, Vols. 1–2, Vijay Janapa Reddi (MIT Press)

**Cấu trúc tài liệu:** 12 phần theo ML Lifecycle (Vol.1, Ch.3) — mỗi phần ứng một giai đoạn, kết thúc bằng Checkpoint liệt kê sản phẩm phải hoàn thành.

---

# Phần 1: Giới thiệu Tổng quan (Tổng quan Dự án)

---

## 1.1 Bối cảnh và động lực (Background and Motivation)

### 1.1.1 Bối cảnh: tỷ lệ rớt môn và thoát học trong mô-đun trực tuyến

Giáo dục trực tuyến và mô-đun học qua LMS (Learning Management System) đã trở thành hình thức giảng dạy chủ đạo tại nhiều đại học. Tuy nhiên, chính đặc tính của học tập trực tuyến — người học tự chủ về thời gian, ít tương tác trực tiếp với giảng viên, khoảng cách vật lý giữa người học và tổ chức hỗ trợ — làm cho hiện tượng **rớt môn (course failure)** và **thoát học giữa kỳ (module withdrawal/dropout)** trở nên phổ biến và khó phát hiện sớm hơn so với lớp học truyền thống. Nghiên cứu trên chính dữ liệu OULAD (Open University Learning Analytics Dataset) cho thấy tỷ lệ thất bại/thoát học ở một số presentation (khóa triển khai) có thể lên tới 20–30% tùy mô-đun (ví dụ mô-đun STEM nổi tiếng `EEE`, `GGG` trong OULAD có biến động kết quả lớn giữa các presentation).

Nghiêm trọng hơn, ở môi trường trực tuyến, quá trình suy giảm năng lực học tập của sinh viên thường diễn ra **âm thầm theo thời gian**: sinh viên giảm dần số lượt truy cập VLE (Virtual Learning Environment), trì hoãn nộp bài, điểm quá trình sa sút — nhưng không có tín hiệu cảnh báo nào tự động đến với giảng viên. Khi kết quả cuối kỳ được công bố, cửa sổ can thiệp đã đóng.

### 1.1.2 Giá trị của can thiệp sớm ở tuần 3/5/7

Động lực cốt lõi của đề tài là chuyển trọng tâm từ **phản ứng sau (reactive)** sang **can thiệp sớm (proactive)**:

| Thời điểm | Giá trị can thiệp | Rào cản dữ liệu |
|---|---|---|
| **Tuần 3** | Can thiệp sớm nhất: kịp điều chỉnh thói quen học, nhắc lịch, kết nối advisor trước khi nợ kiến thức tích lũy | Tín hiệu còn mờ (ít bài nộp, ít tương tác LMS) |
| **Tuần 5** | Điểm quá trình và hành vi VLE đã đủ độ phân biệt; kịp can thiệp học thuật (tutor, học nhóm) | Thời gian can thiệp ngắn hơn |
| **Tuần 7** | Tín hiệu chắc chắn nhất (mid-course grades, xu hướng trễ bài rõ ràng) | Nợ kiến thức đã tích lũy đáng kể |

Cấu trúc dự đoán theo nhiều mốc thời gian (tuần 3, 5, 7) là một **ràng buộc thiết kế (design constraint)** của toàn bộ hệ thống — nó quy định độ trễ dữ liệu tối đa được phép (data lag), độ phức tạp feature tối thiểu, và kỳ vọng hiệu năng tối đa có thể đạt được của mô hình. Đây chính là biểu hiện của nguyên lý **data-first** trong ML Systems: chất lượng feature vào tuần 3 giới hạn chất lượng mô hình vào tuần 3, không có kiến trúc thuật toán nào vượt qua được giới hạn đó.

### 1.1.3 Kim chỉ nam của dự án: ví dụ chuẩn (guiding example)

Xuyên suốt tài liệu này, một ví dụ chuẩn được dùng làm **kim chỉ nam thiết kế**:

> **"Tuần 5, sinh viên A có risk = 0.74 vì giảm VLE activity + trễ 2 bài → hệ thống đề xuất giảng viên kiểm tra, không tự động xử phạt."**

Ví dụ này cô đọng bốn nguyên tắc nền tảng:

1. **Xác suất, không phải nhãn tuyệt đối:** đầu ra là `risk = 0.74` — một xác suất có ý nghĩa thống kê, cần được đọc cùng biên độ không chắc chắn (uncertainty), không phải phán quyết "sinh viên này kém".
2. **Giải thích kèm cảnh báo (explanation with the alert):** "vì giảm VLE activity + trễ 2 bài" — người nhận cảnh báo phải thấy được *lý do* để tự đánh giá, mô hình không được là hộp đen đối với giảng viên.
3. **Human-in-the-loop là bắt buộc:** "đề xuất giảng viên kiểm tra" — quyết định can thiệp thuộc về con người, mô hình chỉ hỗ trợ sàng lọc và ưu tiên hóa.
4. **Cấm phản ứng trừng phạt tự động:** "không tự động xử phạt" — hệ thống không được nối trực tiếp vào bất kỳ quy trình kỷ luật, chấm điểm, hay hạn chế quyền lợi nào của sinh viên.

Mọi quyết định kỹ thuật trong dự án (chọn feature, chọn mô hình, chọn metric, chọn ngưỡng) đều phải trả lời được câu hỏi: *quyết định này phục vụ hay phá vỡ bốn nguyên tắc trên?*

### 1.1.4 Vì sao đây là bài toán ML Systems, không phải bài toán Kaggle

Một điểm rớt môn không chỉ mất cơ hội học tập của một người — nó kéo theo chi phí học lại, chậm tiến độ tốt nghiệp, và tác động tâm lý. Nhưng giải pháp không nằm ở việc "chọn đúng thuật toán". Sớm nhất có thể can thiệp, dữ liệu còn nghèo và phân phối lệch; cảnh báo sai nhiều sẽ gây **cảnh báo mệt mỏi (alert fatigue)** ở giảng viên và **dán nhãn tự kích thích (self-fulfilling labeling)** cho sinh viên. Do đó bài toán đòi hỏi tư duy hệ thống: dữ liệu tuần nào sẵn có, mô hình nào đáng tin ở dữ liệu đó, xác suất nào đủ calibration để nói chuyện với con người, và cảnh báo nào được giáo viên thực sự đọc và hành động.

---

## 1.2 Tuyên bố phạm vi (Scope Statement)

### 1.2.1 Phạm vi trong (in scope)

Dự án xây dựng một **quy trình cảnh báo–hỗ trợ (alerting–support pipeline)** hoàn chỉnh cho việc dự đoán sớm nguy cơ rớt môn, với các ranh giới rõ ràng:

1. **Dữ liệu:** OULAD (Open University Learning Analytics Dataset, https://research.stem.open.ac.uk/ouanalyse/dataset/) — dữ liệu học tập ẩn danh từ Open University (Anh), gồm ~32.593 sinh viên, 22 mô-đun, 7 khóa triển khai (presentation) từ 2013–2014. Ba nguồn tín hiệu chính:
   - **Điểm quá trình (assessment scores):** từ bảng `studentAssessment`, gồm cả điểm đã chấm và trạng thái "bài nộp muộn"/"không nộp" (`is_banked`, `score`, `date_submitted`).
   - **Thời điểm nộp bài (submission timing):** chênh lệch giữa `date_submitted` và `date` (hạn nộp), tính theo ngày, theo từng bài đánh giá.
   - **Tương tác LMS theo tuần (weekly VLE interactions):** từ bảng `vle` + `studentVle` — tổng số click (sum_click) trên từng loại tài nguyên, tổng hợp theo tuần học của presentation.
2. **Nhiệm vụ dự đoán:** phân loại nhị phân "có nguy cơ rớt/thoát môn" (nhãn từ `studentInfo.final_result ∈ {Fail, Withdrawn}`) tại **ba mốc cutoff: tuần 3, tuần 5, tuần 7** của presentation. Mỗi mốc là một bài toán con riêng với tập feature riêng bị giới hạn bởi thời gian.
3. **Ba họ mô hình để so sánh:**
   - **Logistic Regression** (baseline: được diễn giải, là nền cho phân tích calibration);
   - **Tree Boosting** (gradient-boosted decision trees, ví dụ LightGBM/XGBoost: mạnh trên feature bảng phẳng, hỗ trợ SHAP);
   - **Time-aware model** (mô hình tôn trọng cấu trúc thời gian, ví dụ longitudinal/rời rạc-hoá chuỗi tuần, hoặc các mô hình có cơ chế xử lý độ dài chuỗi khác nhau giữa các cutoff).
4. **Đánh giá:** ưu tiên **recall trên nhóm risk** (rớt nhãn nguy cơ nào cũng không được lọt), **calibration** (xác suất phải đúng nghĩa xác suất), và **fairness** giữa các nhóm nhân khẩu học đã ẩn danh trong OULAD (region, disability, band tuổi, IMD band — dùng làm proxy nhóm, không làm feature để tránh phân biệt gián tiếp).
5. **Đầu ra:** cảnh báo hỗ trợ kèm giải thích cho giảng viên, dạng: danh sách sinh viên ưu tiên + xác suất + top nguyên nhân đóng góp (SHAP) + hành động đề xuất.

### 1.2.2 Phạm vi ngoài (out of scope) — các ranh giới "KHÔNG"

| Ranh giới | Giải thích |
|---|---|
| **KHÔNG gắn nhãn năng lực cá nhân** | `risk = 0.74` là xác suất về *trạng thái học tập hiện tại*, không phải đánh giá năng lực/tiên lượng lâu dài của con người |
| **KHÔNG tự động xử phạt** | Cấm mọi kết nối trực tiếp từ output hệ thống sang quy trình kỷ luật, chặn đăng ký môn, điều chỉnh học bổng, v.v. |
| **KHÔNG dùng feature tương lai** | Nghiêm cấm leakage: mọi feature tại cutoff tuần w chỉ được tính từ dữ liệu có trước hoặc tại tuần w |
| **KHÔNG thay thế quyết định giáo dục** | Hệ thống là công cụ sàng lọc và ưu tiên hóa (triage), quyết định cuối cùng thuộc giảng viên/cố vấn học tập |
| **KHÔNG phóng đại kết quả sang dữ liệu khác** | Kết quả trên OULAD là kết quả nội bộ OULAD; việc khái quát hóa sang LMS khác là một bài toán transfer riêng (Vol.2 Ch.14, concept drift) |

### 1.2.3 Câu hỏi nghiên cứu chính

- **RQ1:** Ở tuần 3/5/7, với feature bị giới hạn bởi thời gian, mức recall trên nhóm risk đạt được là bao nhiêu ở mức precision chấp nhận được cho giảng viên?
- **RQ2:** Ba họ mô hình khác nhau ra sao về recall, calibration (ECE), fairness — và có tồn tại không một lựa chọn "trội tuyệt đối", hay mỗi cutoff nên dùng một mô hình khác nhau?
- **RQ3:** Giải thích dạng "giảm VLE activity + trễ 2 bài" (top-N SHAP feature) có đủ tin cậy để giảng viên hành động không?

---

## 1.3 Yêu cầu đề tài chi tiết (Detailed Requirements)

Liệt kê đầy đủ năm nhóm yêu cầu, mỗi yêu cầu được quy đổi thành tiêu chí nghiệm thu kiểm chứng được:

### R1. Nguồn dữ liệu anonymized/OULAD

- **Dữ liệu đầu vào:** OULAD, 7 bảng quan hệ: `courses` (mô-đun × presentation), `assessments` (bài đánh giá, loại TMA/Exam/CMA, trọng số), `studentInfo` (thông tin nhân khẩu học ẩn danh + `final_result`), `studentRegistration` (ngày đăng ký/thoát), `studentAssessment` (điểm), `vle` (mô tả tài nguyên VLE), `studentVle` (tương tác theo ngày: số click).
- **Ba nhóm feature bắt buộc:**
  1. *Điểm quá trình:* điểm trung bình có trọng số đến cutoff, số bài đã chấm, xu hướng điểm (độ dốc hồi quy tuyến tính đơn giản trên chuỗi điểm), tỷ lệ "chưa nộp/không nộp" đến cutoff.
  2. *Thời điểm nộp bài:* độ trễ trung bình/quỹ đạo (ngày), số bài nộp muộn, biến đếm trễ mới nhất so với kỳ trước.
  3. *Tương tác LMS theo tuần:* tổng click tuần w, tổng click tích lũy, xu hướng click (tuần hiện tại so với trung bình 3 tuần trước — "giảm VLE activity"), số loại tài nguyên khác nhau được truy cập, tuần tương tác cuối cùng.
- **Điều kiện về chất lượng dữ liệu:** áp dụng khung **Four Pillars (Vol.1, Ch.4)** — Volume (đủ lượng sinh viên mỗi mô-đun × presentation để chia train/test), Variety (đủ ba loại tín hiệu trên), Veracity (xử lý điểm thiếu do "Withdrawn trước hạn nộp" đúng bản chất — thiếu không phải vì lỗi), Velocity (dữ liệu tuần phải sẵn có đúng tuần, mô phỏng đúng độ trễ vận hành).
- **Nghiệm thu:** schema dữ liệu có tài liệu; bảng kiểm (data audit report) thể hiện phân phối từng feature tại từng cutoff, tỷ lệ missing và lý do.

### R2. Dự đoán sớm ở tuần 3/5/7 — cấm dùng feature tương lai

- **Ràng buộc point-in-time correctness:** feature vector của sinh viên s tại cutoff tuần w chỉ được sử dụng các sự kiện có `date ≤ (presentation_start + w×7 ngày)`. Cụ thể: điểm của bài đánh giá nào chưa đến hạn chấm thì phải là "chưa có" (NaN/missing flag), không được backward-fill.
- **Cấm các hình thức leakage phổ biến:**
  - Dùng nhãn `final_result` để tạo feature trung gian (vd. "điểm cuối kỳ");
  - Dùng thông tin diễn ra sau cutoff (tổng tương tác cả học kỳ, điểm bài đánh giá cuối);
  - Dùng `date_unregistration` (ngày thoát học) như feature — đây là thông tin tương lai lộ ra *sau* khi sinh viên đã thoát;
  - Chia train/test ngẫu nhiên không theo presentation, khiến cùng một sinh viên/mô-đun xuất hiện cả hai phía → leakage nhóm (group leakage).
- **Nghiệm thu:** mỗi feature có "thẻ nguồn" ghi rõ ngày hiệu lực tối đa; một kiểm thử tự động (unit test leakage) quét feature pipeline và fail nếu phát hiện truy cập dữ liệu sau cutoff.

### R3. So sánh ba họ mô hình

- Logistic Regression (có chuẩn hóa feature, xử lý missing tường minh);
- Tree Boosting (gradient boosting trees);
- Time-aware model (mô hình tôn trọng trục thời gian, xử lý chuỗi tuần có độ dài thay đổi theo cutoff).
- **Nghiệm thu:** bảng kết quả đồng nhất ba mô hình × ba cutoff trên các metric chung (xem R4); quy trình train dùng cùng split, cùng seed; code huấn luyện có config file để tái lập (Vol.1, Ch.14: reproducibility là điều kiện tối thiểu của MLOps Maturity cấp 1).

### R4. Đánh giá recall nhóm risk, calibration, fairness

- **Recall nhóm risk:** `Recall_risk = TP / (TP + FN)` — mỗi sinh viên thực sự rớt/thoát bị bỏ sót là một cơ hội can thiệp bị mất. Bổ sung **recall@k** (top-k sinh viên được cảnh báo) vì giảng viên có băng thông giới hạn (phần 1.5 định nghĩa).
- **Calibration:** Reliability diagram + **ECE (Expected Calibration Error):** `ECE = Σ_b (n_b/N) |acc(b) − conf(b)|` trên các bin xác suất; mô hình có recall cao nhưng calibration kém sẽ nói "0.9" khi sự thật là "0.4" — giảng viên mất niềm tin ngay.
- **Fairness:** báo cáo per-group metric theo các nhóm ẩn danh sẵn có của OULAD (`region`, `gender`, `disability`, `age_band`, `imd_band`):
  - *Demographic parity:* tỷ lệ cảnh báo (positive rate) giữa nhóm;
  - *Equalized odds:* chênh lệch TPR (recall nhóm) và FPR giữa nhóm;
  - **Lưu ý anti-discrimination:** các thuộc tính nhóm **chỉ dùng để đánh giá**, không dùng làm feature đầu vào của mô hình, để tránh mô hình học shortcut phân biệt nhóm.
- **Nghiệm thu:** báo cáo đánh giá đầy đủ metric trên; mỗi phát hiện chênh lệch nhóm vượt ngưỡng phải kèm phân tích nguyên nhân và biện pháp giảm thiểu (pre/in/post-processing — Vol.2, Ch.16).

### R5. Output là cảnh báo hỗ trợ (hỗ trợ, không phán xét)

- Mỗi cảnh báo gồm: (a) mã sinh viên ẩn danh, (b) xác suất rủi ro `p̂`, (c) top-N yếu tố đóng góp (SHAP), (d) hành động đề xuất (kiểm tra, liên hệ cố vấn — không bao gồm hành động trừng phạt), (e) văn bản từ chối trách nhiệm: "đây là tín hiệu hỗ trợ, không phải đánh giá năng lực".
- **Nghiệm thu:** một cảnh báo mẫu hoàn chỉnh đúng dạng ví dụ chuẩn ("tuần 5, risk=0.74, vì giảm VLE activity + trễ 2 bài") kèm giao diện/ngữ cảnh trình bày cho giảng viên (kể cả dạng mockup nếu chưa có UI).

---

## 1.4 Triết lý hệ thống: Từ Model đến System (From Model to System)

### 1.4.1 Luận điểm cốt lõi

Luận điểm trung tâm của giáo trình *Machine Learning Systems* (V. Janapa Reddi, MIT Press) là: **một model đã huấn luyện không phải là một hệ thống.** Giữa model và hệ thống triển khai là một khoảng trống kỹ thuật và tổ chức — Vol.1 gọi đây là *verification gap*: ta không thể chứng minh model hành xử đúng như hệ thống logic truyền thống; chỉ có thể đo lường, giám sát và kiểm soát rủi ro của nó trong ngữ cảnh vận hành.

Áp vào dự án này:

- Một LightGBM đạt AUC 0.85 trên dữ liệu OULAD **không có ý nghĩa gì** cho đến khi nó được nhúng vào một quy trình: dữ liệu tuần được tổng hợp đúng giờ → feature được tính đúng point-in-time → model chấm điểm → xác suất được chuyển thành cảnh báo có giải thích → giảng viên đọc, cân nhắc, hành động → kết quả hành động được ghi nhận.
- Deliverable cuối của dự án là **QUY TRÌNH cảnh báo–hỗ trợ hoàn chỉnh (pipeline dữ liệu → model → cảnh báo → con người xem xét)**, không phải một notebook.

### 1.4.2 Tư duy chuỗi nhân quả hệ thống (systems thinking)

Vol.1 Ch.3 nhấn mạnh: quy trình ML là một hệ thống liên kết — quyết định ở một giai đoạn lan truyền đến mọi giai đoạn còn lại. Trong dự án này:

- Chọn nhãn `final_result ∈ {Fail, Withdrawn}` (giai đoạn 1) → quyết định cân bằng lớp, sampling (giai đoạn 2–3);
- Chọn cutoff tuần 3 (giai đoạn 1) → giới hạn feature → giới hạn trần hiệu năng mô hình (giai đoạn 3) → buộc hạ ngưỡng cảnh báo τ (giai đoạn 5) → tăng số cảnh báo sai → ảnh hưởng alert fatigue của giảng viên (giai đoạn 6).

Không giai đoạn nào được quyết định "cục bộ tối ưu" mà không xét tác động xuống dòng.

### 1.4.3 Ánh xạ dự án vào quy trình 6 giai đoạn (Vol.1, Ch.3)

| Giai đoạn | Quyết định chính của dự án | Phần tài liệu |
|---|---|---|
| **1. Định nghĩa bài toán** | Nhãn rủi ro, mốc cutoff 3/5/7, kim chỉ nam "cảnh báo hỗ trợ, không nhãn năng lực" | Phần 1, 2 |
| **2. Thu thập dữ liệu** | OULAD: 7 bảng quan hệ, chuẩn hóa theo presentation-week, kiểm soát Four Pillars | Phần 3 |
| **3. Phát triển mô hình** | Ba họ mô hình, kiểm soát leakage, xử lý class imbalance | Phần 4 |
| **4. Đánh giá/Thẩm định** | Recall nhóm risk, ECE/calibration, fairness theo nhóm | Phần 5 |
| **5. Triển khai/Tích hợp** | Cảnh báo dạng "risk + SHAP + hành động đề xuất", batch inference hàng tuần, ngưỡng τ theo cutoff | Phần 6 |
| **6. Giám sát/Bảo trì** | Concept drift giữa các presentation, feedback giảng viên, cập nhật mô hình, tái thẩm định fairness định kỳ | Phần 7 |

Ba khung lý thuyết được dùng xuyên suốt và dẫn chiếu theo chương sách:

- **Four Pillars (Data: Volume, Variety, Veracity, Velocity)** — Vol.1 Ch.4: khung kiểm soát chất lượng dữ liệu tại Phần 3;
- **D-A-M (Data–Algorithm–Machine)** — Vol.1 Ch.1 & Phụ lục A: khung chẩn đoán khi hệ thống có vấn đề (lỗi do dữ liệu, thuật toán hay nền tảng);
- **MLOps Maturity Framework** — Vol.1 Ch.14: thang đánh giá mức trưởng thành vận hành của quy trình cảnh báo (từ cấp 0 "notebook chạy tay" đến cấp 2 "batch pipeline có giám sát drift và rollback").

### 1.4.4 Hệ quả thực hành: các tiêu chí "hệ thống" của dự án

- Feature pipeline phải chạy được **lặp lại (reproducible)** từ dữ liệu thô tới cảnh báo, có versioning (dữ liệu, code, config, mô hình);
- Suy luận theo **batch inference hàng tuần** (Vol.1 Ch.13): cảnh báo là quyết định rời rạc theo tuần, không phải real-time serving — kiến trúc được chọn theo tính chất bài toán, không theo xu hướng;
- Luôn đặt câu hỏi vận hành: ai đọc cảnh báo, đọc lúc nào, làm gì sau khi đọc, và điều gì xảy ra nếu hệ thống im lặng một tuần?

---

## 1.5 Định nghĩa thuật ngữ và quy ước (Terminology and Conventions)

### 1.5.1 Bảng thuật ngữ Việt–Anh

| Thuật ngữ tiếng Anh | Diễn giải tiếng Việt |
|---|---|
| **Point-in-time correctness** | Tính đúng đắn theo thời điểm: feature tại cutoff tuần w chỉ chứa thông tin tồn tại tại/before tuần w |
| **Leakage (data leakage)** | Rò rỉ dữ liệu: thông tin tương lai (hoặc nhãn) lọt vào feature/huấn luyện, thổi phồng kết quả offline, sụp đổ khi vận hành |
| **Cutoff** | Mốc cắt dữ liệu: thời điểm tuần w mà tại đó hệ thống "đóng băng" dữ liệu để chấm điểm rủi ro |
| **Calibration** | Độ chuẩn xác xác suất: xác suất dự đoán p̂ phản ánh đúng tần suất thực (cảnh báo 0.7 thì ~70% thực sự rớt) |
| **ECE (Expected Calibration Error)** | Sai số kỳ vọng chuẩn xác: ECE = Σ_b (n_b/N)·\|acc(b) − conf(b)\|, tổng theo bin xác suất b |
| **Recall (nhóm risk)** | Tỷ lệ sinh viên thực sự rớt/thoát được hệ thống cảnh báo đúng: TP/(TP+FN) |
| **Recall@k** | Recall nếu chỉ xem k sinh viên có p̂ cao nhất (giảng viên chỉ kịp liên hệ k người) |
| **Demographic parity** | Công bằng tỷ lệ cảnh báo: tỷ lệ dương tính dự đoán xấp xỉ bằng nhau giữa các nhóm |
| **Equalized odds** | Công bằng TPR & FPR: cả recall lẫn tỷ lệ cảnh báo sai xấp xỉ bằng nhau giữa các nhóm |
| **Human-in-the-loop (HITL)** | Con người trong vòng quyết định: cảnh báo chỉ có hiệu lực khi có người đọc và phán quyết |
| **Concept drift** | Trôi khái niệm: quan hệ P(y\|x) thay đổi theo thời gian (vd. hành vi VLE ở presentation 2014J khác 2013B) |
| **Batch inference** | Suy luận theo lô: chấm điểm toàn bộ sinh viên một lần mỗi tuần (so với online inference từng yêu cầu) |
| **SHAP (SHapley Additive exPlanations)** | Giá trị Shapley cộng tính: phân rã đóng góp của từng feature vào chênh lệch giữa p̂ và mức nền, dùng tạo phần "vì..." của cảnh báo |
| **Class imbalance** | Mất cân bằng lớp: nhóm rớt thường là thiểu số (≈20–30%), cần xử lý trọng số/threshold thay vì accuracy |
| **Alert fatigue** | Mệt mỏi cảnh báo: quá nhiều cảnh báo sai/không quan trọng khiến người dùng bỏ qua toàn bộ hệ thống |
| **Fairness proxy** | Thuộc tính nhóm dùng để *đánh giá* tính công bằng (region, disability, age_band...) — không dùng làm feature |
| **Threshold (τ)** | Ngưỡng cảnh báo: p̂ ≥ τ thì sinh viên vào danh sách cảnh báo; τ được chọn theo cutoff và băng thông giảng viên |
| **Presentation** | Một khóa triển khai của mô-đun trong OULAD (vd. `BBB-2013J`); đơn vị thời gian và đơn vị chia train/test |
| **VLE** | Môi trường học tập ảo (Virtual Learning Environment) — nơi ghi nhận tương tác của sinh viên trong OULAD |

### 1.5.2 Quy ước ký hiệu

- **w:** chỉ số tuần học, w ∈ {3, 5, 7}; W_start(w) = ngày bắt đầu tuần w của presentation;
- **cutoff (c_w):** thời điểm đóng băng dữ liệu — mọi sự kiện với ngày > c_w bị loại khỏi feature;
- **p̂(s, w):** xác suất rủi ro dự đoán của sinh viên s tại cutoff tuần w, p̂ ∈ [0,1];
- **τ_w:** ngưỡng cảnh báo tại tuần w (có thể khác nhau giữa các cutoff — điều chỉnh theo precision kỳ vọng và băng thông giảng viên);
- **y(s):** nhãn thực (1 nếu `final_result ∈ {Fail, Withdrawn}`, 0 nếu `{Pass, Distinction}`);
- **D_w:** tập feature hợp lệ tại tuần w (đã qua kiểm thử leakage);
- **FPR/TPR:** tỷ lệ dương giả/âm giả chuẩn — TPR chính là recall;
- **G:** tập nhóm đánh giá fairness (region, disability, age_band, imd_band, gender);
- **C(s):** danh sách cảnh báo: C(w) = {s : p̂(s,w) ≥ τ_w}, mỗi phần tử kèm top-N SHAP reason.

---

## 1.6 Cấu trúc tài liệu (Document Roadmap)

Tài liệu gồm 7 phần lớn, mỗi phần ứng với một giai đoạn của ML lifecycle (Vol.1 Ch.3):

| Phần | Nội dung | Giai đoạn lifecycle tương ứng |
|---|---|---|
| **1** | Giới thiệu tổng quan, phạm vi, yêu cầu, thuật ngữ | Định nghĩa bài toán |
| **2** | Phân tích bài toán & thiết kế chỉ số mục tiêu (recall@k, ECE, fairness budget) | Định nghĩa bài toán |
| **3** | Kỹ thuật dữ liệu OULAD: schema, tổng hợp theo presentation-week, Four Pillars, kiểm thử point-in-time | Thu thập dữ liệu |
| **4** | Feature & mô hình: feature theo cutoff, ba họ mô hình, kiểm soát leakage & imbalance | Phát triển mô hình |
| **5** | Đánh giá: recall nhóm risk, calibration, fairness per-group, so sánh 3 mô hình × 3 cutoff | Đánh giá/Thẩm định |
| **6** | Triển khai cảnh báo: batch pipeline hàng tuần, định dạng cảnh báo (risk + SHAP + đề xuất), ngưỡng τ, human-in-the-loop workflow | Triển khai/Tích hợp |
| **7** | Giám sát & bảo trì: phát hiện concept drift giữa presentation, feedback giảng viên, tái huấn luyện, tái thẩm định fairness, MLOps maturity roadmap | Giám sát/Bảo trì |

**Nguyên tắc trình bày:**

- **Dẫn chiếu lý thuyết có nguồn:** các khung lý thuyết (Four Pillars → Vol.1 Ch.4; D-A-M → Vol.1 Ch.1/Phụ lục A; MLOps Maturity → Vol.1 Ch.14; fairness & explainability → Vol.2 Ch.16; drift → Vol.2 Ch.14) luôn được ghi rõ để người đọc tra cứu nguyên bản;
- **Ví dụ chuẩn xuyên suốt:** "tuần 5, risk=0.74 vì giảm VLE activity + trễ 2 bài" được tái sử dụng ở mọi phần để làm mốc cụ thể hóa — từ thiết kế feature (Phần 4), thiết kế metric (Phần 5) đến định dạng cảnh báo (Phần 6);
- **Checkpoint cuối mỗi phần:** mục "Checkpoint" liệt kê các sản phẩm (artifacts) phải hoàn thành trước khi chuyển sang phần sau — ví dụ Checkpoint Phần 3 yêu cầu: schema đã tài liệu hóa, báo cáo kiểm thử leakage PASS, bảng phân phối feature theo cutoff. Checkpoint biến tài liệu từ văn mô tả thành công cụ quản lý tiến độ.

**Đối tượng đọc:** tài liệu viết cho nhóm phát triển (sinh viên/kỹ thuật) và giảng viên hướng dẫn; các phần liên quan fairness, định dạng cảnh báo, và human-in-the-loop workflow (Phần 5–6) cũng được viết để giảng viên sử dụng trực tiếp làm quy trình vận hành.

---

**Checkpoint Phần 1 — hoàn thành khi có đủ:**

1. Kim chỉ nam 4 nguyên tắc (xác suất, giải thích, human-in-the-loop, cấm trừng phạt) được cả nhóm xác nhận;
2. Bảng phạm vi in-scope/out-of-scope được phê duyệt;
3. Năm nhóm yêu cầu R1–R5 có tiêu chí nghiệm thu cụ thể;
4. Bảng thuật ngữ và quy ước ký hiệu được thống nhất dùng xuyên suốt;
5. Mỗi thành viên chỉ ra được ánh xạ công việc của mình vào một trong 6 giai đoạn lifecycle.

---

## 2. Định nghĩa Bài toán (Problem Definition)

### 2.1 Phân tích D-A-M cho bài toán (D-A-M Taxonomy Analysis)

Áp dụng khung phân tích D-A-M (Data-Algorithm-Machine) từ Machine Learning Systems để định vị bài toán cảnh báo sớm sinh viên có nguy cơ học kém:

**Trục Data (Dữ liệu):**
Bài toán sử dụng **OULAD** (Open University Learning Analytics Dataset) bao gồm:
- **Clickstream VLE (Virtual Learning Environment):** Chuỗi tương tác của sinh viên với tài liệu học tập, video, quiz, forum theo từng ngày. Ví dụ: sinh viên A có 127 clicks vào tài liệu tuần 4, giảm xuống 43 clicks tuần 5.
- **Điểm assessment:** Điểm các bài kiểm tra, bài tập được chấm (TMA - Tutor Marked Assessment, CMA - Computer Marked Assessment) kèm thời điểm nộp và deadline.
- **Metadata sinh viên:** Thông tin nhân khẩu học đã được anonymized (vùng địa lý, độ tuổi, học vị trước đó, số lần đăng ký trước đây).

Đặc điểm dữ liệu: bảng quan hệ, temporal (có thứ tự thời gian), sparse (nhiều sinh viên có tương tác thưa thớt), heterogeneous (kết hợp categorical và numerical features).

**Trục Algorithm (Thuật toán):**
- **Bản chất:** Phân loại nhị phân (binary classification) trên dữ liệu bảng có tính thời gian.
- **Không phải:** Time-series forecasting thuần túy, sequence modeling, hoặc bài toán cần kiến trúc neural phức tạp.
- **Lựa chọn phù hợp:** Logistic Regression (baseline interpretable), Gradient Boosting Decision Trees (XGBoost/LightGBM — hiệu quả với tabular data), hoặc time-aware models có khả năng mô hình hóa decay của features theo thời gian.

**Trục Machine (Hạ tầng tính toán):**
- **Compute requirement:** KHÔNG đáng kể. Dataset OULAD có ~32,000 sinh viên, ~10M interaction records — CPU laptop/workstation là **đủ**.
- **Không cần:** GPU clusters, distributed training, hay hạ tầng cloud phức tạp.
- **Training time:** Vài phút đến vài giờ tùy thuật toán trên single machine.

**Bài học data-centric:**
Theo nguyên lý data-centric từ Volume 1 Chapter 4 (Four Pillars Framework), **phần lớn giá trị dự án nằm ở chất lượng dữ liệu và feature engineering, không ở độ phức tạp thuật toán.** Với bài toán này:
- Thiết kế features tuân thủ point-in-time correctness (§2.3) quan trọng hơn việc thử 10 thuật toán khác nhau.
- Data quality checks (verifying no future leakage, handling missing interactions) tạo ra impact lớn hơn hyperparameter tuning.
- Quan trọng: Đây là bài toán **Data-dominant** — độ phức tạp nằm ở tính đúng đắn của feature pipeline, không ở model architecture hay compute power.

---

### 2.2 Định nghĩa nhãn kết quả (Label Definition)

**Định nghĩa chính thức:**
```
Sinh viên bị coi là "rớt môn" nếu:
final_result ∈ {Fail, Withdrawn}
```

Trong OULAD:
- **Fail:** Sinh viên hoàn thành môn học nhưng không đạt điểm tối thiểu.
- **Withdrawn:** Sinh viên rút khỏi môn học trước khi kết thúc.
- **Pass/Distinction:** Sinh viên đạt môn học (nhãn âm - negative class).

**QUAN TRỌNG — Xử lý Withdrawn để tránh leakage:**

Sinh viên Withdrawn **trước thời điểm dự đoán** (ví dụ: rút môn ở tuần 2 khi ta muốn dự đoán tuần 5) phải được **loại bỏ khỏi tập đánh giá tại cutoff đó**. Lý do:

1. **Label leakage qua nhãn:** Nếu giữ Withdrawn sớm trong evaluation set, model sẽ học các pattern của sinh viên đã biết chắc chắn rớt (vì đã rút), làm lạm phát recall và precision một cách giả tạo.

2. **Định nghĩa nhiệm vụ:** Mục tiêu hệ thống là cảnh báo **trước khi** sinh viên quyết định rút môn, để can thiệp kịp thời. Sinh viên đã Withdrawn không còn là đối tượng cần cảnh báo.

**Giao thức xử lý:**
```python
# Ví dụ cho tuần 5 cutoff
def filter_evaluation_set(df, week_cutoff=5):
    """
    Loại bỏ sinh viên Withdrawn trước week_cutoff
    """
    # Giữ lại:
    # - Pass/Distinction (negative class)
    # - Fail (positive class)
    # - Withdrawn SAU tuần cutoff (positive class — vẫn ở trường tại thời điểm dự đoán)
    
    # Loại bỏ:
    # - Withdrawn TRƯỚC hoặc TẠI tuần cutoff
    
    withdrawn_early = (df['final_result'] == 'Withdrawn') & (df['withdrawal_week'] <= week_cutoff)
    return df[~withdrawn_early]
```

**Tầm quan trọng — Quyết định cấp Problem Definition:**

Đây **KHÔNG phải** quyết định kỹ thuật phụ hay data preprocessing step nhỏ. Đây là **quyết định định nghĩa bài toán** (Problem Definition tier), và quyết định này **cascade xuống toàn bộ kết quả:**

- Nó thay đổi distribution của positive class trong evaluation set.
- Nó ảnh hưởng đến recall, precision, và calibration metrics báo cáo.
- Nó xác định chính xác "ai là đối tượng cần cảnh báo" — câu hỏi trung tâm của bài toán.

**Ghi chép bắt buộc:** Mọi báo cáo kết quả PHẢI ghi rõ cách xử lý Withdrawn và week cutoff áp dụng. Ví dụ: "Evaluation set tại tuần 5 loại bỏ 1,247 sinh viên Withdrawn trước tuần 5, giữ lại 28,901 sinh viên (3,892 Fail, 1,156 Withdrawn sau tuần 5, 23,853 Pass/Distinction)."

---

### 2.3 Quy tắc không dùng feature tương lai (Point-in-Time Correctness)

**Nguyên tắc nền tảng:**

Tại thời điểm dự đoán tuần `w`, **mọi feature chỉ được dùng dữ liệu TỒN TẠI VÀ ĐÃ BIẾT** trước hoặc tại thời điểm đó. Đây là yêu cầu **point-in-time correctness** — điều kiện bắt buộc để model deployment không sụp đổ khi chuyển sang production.

**Các loại features hợp lệ tại tuần w:**

✅ **Cho phép:**
- Tổng số VLE clicks **từ tuần 1 đến hết tuần w** (cumulative).
- Điểm các assessment **đã được chấm và công bố trước tuần w**.
- Số bài tập nộp trễ **đã biết tính đến tuần w** (bài deadline tuần w-1 nộp muộn → được tính).
- Metadata sinh viên (cố định, không đổi theo thời gian).
- Features derived: trung bình clicks/tuần từ tuần 1-w, xu hướng giảm dần, v.v.

❌ **CẤM tuyệt đối:**
- `final_result` (nhãn cuối kỳ — đây là mục tiêu dự đoán, không phải input).
- Điểm tổng kết môn học hoặc điểm final exam (diễn ra sau tuần w).
- VLE clicks của tuần w+1, w+2, ... (hành vi trong tương lai).
- Điểm assessment có deadline tuần w nhưng **chưa được chấm** tại thời điểm dự đoán.
- Bất kỳ thông tin nào sinh ra hoặc quan sát được **sau** cutoff.

**Ví dụ cụ thể — Tuần 5:**

Sinh viên B có:
- VLE clicks tuần 1-5: [145, 132, 98, 67, 43] → Cumulative = 485 clicks ✅
- Assessment 1 (deadline tuần 3, chấm xong tuần 4): 72/100 ✅
- Assessment 2 (deadline tuần 5, chấm xong tuần 6): KHÔNG dùng ❌
- Số bài nộp trễ đến tuần 5: 2 bài ✅
- Giảm xu hướng clicks: (43 - 145) / 145 = -70.3% ✅

→ **Output ví dụ:** `risk_score = 0.74` vì kết hợp giảm VLE activity (-70%) + trễ 2 bài + điểm assessment 1 dưới trung bình.

**Đề xuất:** Giảng viên kiểm tra sinh viên B qua email hoặc gặp cố vấn, **không tự động xử phạt** (human-in-the-loop, xem §2.5).

**Giao thức kiểm tra leakage tự động:**

Trước mỗi lần training, chạy **audit feature theo ngày dữ liệu**:

```python
def audit_feature_leakage(feature_pipeline, week_cutoff):
    """
    Kiểm tra tự động: mọi feature tại week_cutoff 
    chỉ reference dữ liệu <= week_cutoff
    """
    for feature_name, feature_fn in feature_pipeline.items():
        # Extract data dependencies của feature
        dependencies = feature_fn.get_data_dependencies()
        
        for dep in dependencies:
            if dep.timestamp > week_cutoff:
                raise ValueError(
                    f"LEAKAGE DETECTED: Feature '{feature_name}' "
                    f"uses data from {dep.timestamp} > cutoff {week_cutoff}"
                )
    
    print(f"✓ All features pass point-in-time correctness for week {week_cutoff}")
```

Audit này phải được tích hợp vào CI/CD pipeline (Volume 2 Chapter 12) và chặn training nếu phát hiện leakage.

**Tại sao quan trọng:**

Theo Volume 1 Chapter 3 (ML Workflow) và Chapter 14 (MLOps), **temporal leakage là một trong những lỗi phổ biến nhất khiến model sụp đổ khi deploy.** Model training với future leakage sẽ có accuracy cao giả tạo trong offline evaluation, nhưng performance thảm họa trong production khi không còn dữ liệu tương lai.

---

### 2.4 Điểm dự đoán tuần 3/5/7 (Prediction Snapshots)

**Thiết kế snapshot-based prediction:**

Hệ thống cảnh báo hoạt động tại **3 điểm thời gian rời rạc:** cuối tuần 3, tuần 5, và tuần 7. Tại mỗi điểm, một prediction được tạo ra với features tuân thủ point-in-time correctness của tuần đó.

**Xây dựng 3 pipeline riêng biệt:**

| Snapshot | Features Available | Training Set Size | Use Case |
|---|---|---|---|
| **Tuần 3** | VLE tuần 1-3, assessment đầu môn (nếu có), metadata | Smallest | Cảnh báo cực sớm, recall thấp hơn |
| **Tuần 5** | VLE tuần 1-5, 1-2 assessments, engagement pattern | Medium | Cân bằng sớm/chính xác |
| **Tuần 7** | VLE tuần 1-7, nhiều assessments, xu hướng rõ | Largest | Cảnh báo chính xác, còn thời gian can thiệp |

**Hai lựa chọn thiết kế architecture phải so sánh:**

**(a) Khóa model riêng cho từng tuần (Separate Models):**

```python
model_week3 = train_model(features_week3, labels)
model_week5 = train_model(features_week5, labels)
model_week7 = train_model(features_week7, labels)
```

**Ưu điểm:**
- Mỗi model tối ưu hóa riêng cho feature set của tuần đó.
- Tuần 3 với ít features có thể dùng logistic regression đơn giản; tuần 7 với nhiều features có thể dùng boosting phức tạp hơn.
- Dễ debug và maintain riêng lẻ.

**Nhược điểm:**
- 3 models riêng → 3x storage, 3x maintenance overhead.
- Không tận dụng shared representation giữa các tuần.
- Risk scores không nhất quán: sinh viên có thể có risk=0.8 tuần 3, nhưng risk=0.3 tuần 5 (mặc dù thêm evidence) nếu models khác nhau scale khác nhau.

**(b) Single model với week-as-context (Unified Model):**

```python
# Thêm week_id làm feature
features_unified = concatenate([
    features_common,
    one_hot(week_id),  # [0,0,1] cho tuần 3, [0,1,0] cho tuần 5, [1,0,0] cho tuần 7
    interaction(features_common, week_id)  # Cho phép model học behavior khác nhau theo tuần
])
model_unified = train_model(features_unified, labels)
```

**Ưu điểm:**
- Single model → đơn giản hóa deployment và maintenance.
- Shared representation: patterns học được từ tuần 7 có thể improve prediction tuần 3.
- Risk scores nhất quán hơn theo thời gian (cùng một scale).

**Nhược điểm:**
- Model phức tạp hơn, cần học conditional behavior theo tuần.
- Potential performance trade-off: có thể không tối ưu cho từng tuần riêng lẻ.

**Trade-off phải cân nhắc:**

- **Độ chính xác sớm (Early Precision):** Separate models thường cho recall cao hơn ở tuần 3 vì tối ưu hóa riêng.
- **Tính nhất quán giữa các tuần (Temporal Consistency):** Unified model tạo ra risk trajectories mượt mà hơn (sinh viên không "nhảy" bất thường giữa các tuần).
- **Operational complexity:** Unified model đơn giản hơn trong production (Volume 2 Chapter 10 — Inference at Scale).

**Yêu cầu bắt buộc:**

Dự án PHẢI so sánh cả hai thiết kế và **ghi rõ lựa chọn cuối cùng vào tài liệu kỹ thuật** với justification. Ví dụ:

> "Sau khi so sánh, dự án chọn **Separate Models** vì recall@week3 tăng 8% (0.68 → 0.76) so với unified model, và operational overhead chấp nhận được với 3 models nhẹ (mỗi model <5MB). Trade-off: mất tính nhất quán temporal, nhưng giá trị của early detection cao hơn."

Quyết định này ảnh hưởng trực tiếp đến architecture code, deployment pipeline, và A/B testing strategy (nếu có).

---

### 2.5 Mô hình sử dụng: Con người trong vòng quyết định (Human-in-the-Loop)

**Workflow cảnh báo:**

```
[Dữ liệu tuần w] 
    → [Feature pipeline] 
    → [Model prediction: risk_score] 
    → [Cảnh báo cuối tuần] 
    → [Giảng viên đọc] 
    → [Giảng viên quyết định hành động] 
    → [Can thiệp: nhắc nhở, gặp cố vấn, hỗ trợ học tập]
```

**Nguyên tắc: Con người luôn ở trong vòng quyết định (Human-in-the-Loop bắt buộc).**

Model chỉ tạo ra **công cụ sàng lọc** (screening tool), giảng viên/cố vấn học tập ra **quyết định hành động cuối cùng**. Hệ thống KHÔNG tự động:
- ❌ Gửi email cảnh cáo đến sinh viên
- ❌ Đưa sinh viên vào danh sách "có vấn đề"
- ❌ Kích hoạt quy trình xử phạt/đánh giá năng lực

**Sociotechnical Integration (Volume 2 Chapter 16):**

Theo nguyên lý sociotechnical integration, technical solution (model) phải tích hợp với organizational processes (quy trình làm việc của giảng viên) và human judgment. Lý do:

1. **Context mà model không thấy:** Giảng viên biết sinh viên đang làm việc part-time, có vấn đề gia đình, hoặc đang bị bệnh → không nên can thiệp aggressive.

2. **False positive consequences:** Model dự đoán sai có thể gây stigma cho sinh viên nếu tự động công khai.

3. **Interpretability và trust:** Giảng viên cần hiểu "tại sao model cảnh báo sinh viên này" để quyết định có tin tưởng hay không.

**Điểm tương đồng: Diabetic Retinopathy Screening (Volume 1 Case Study):**

Trong DR screening system (Volume 1, Chapter 1-2 case study):
- Model phân loại ảnh võng mạc → referable/non-referable.
- **Output của model KHÔNG phải chẩn đoán cuối cùng.**
- Referable cases được chuyển đến bác sĩ nhãn khoa, bác sĩ ra quyết định điều trị.
- Con người trong vòng quyết định đảm bảo safety và trust.

Tương tự, early-warning system:
- Model dự đoán risk score.
- **Output KHÔNG phải nhãn năng lực cá nhân sinh viên.**
- High-risk cases được chuyển đến giảng viên, giảng viên quyết định can thiệp.

**Thiết kế giao diện cảnh báo:**

```
Sinh viên ID: 29847
Risk Score: 0.74 (High Risk)

Lý do (SHAP explanation):
- VLE activity giảm 70% (tuần 1→5): -0.28 contribution
- Nộp trễ 2/3 bài tập: -0.19 contribution  
- Điểm TMA-1 dưới P25 (72/100): -0.11 contribution

Đề xuất hành động:
☐ Gửi email nhắc nhở thân thiện
☐ Mời gặp cố vấn học tập
☐ Kết nối với hỗ trợ kỹ thuật (nếu vấn đề VLE access)
☐ Không hành động (có context đặc biệt)

[Giảng viên ghi chú và quyết định]
```

Thiết kế này cung cấp **explainability** (SHAP values, Volume 2 Chapter 16) và **actionable recommendations**, nhưng giữ quyền quyết định cho con người.

---

### 2.6 Chi phí lỗi bất cân xứng và mục tiêu metric (Asymmetric Error Costs)

**Phân tích confusion matrix:**

|  | Predicted: Pass | Predicted: Fail |
|---|---|---|
| **Actual: Pass** | TN (đúng) | **FP (cảnh báo sai)** |
| **Actual: Fail** | **FN (bỏ sót)** | TP (đúng) |

**Chi phí lỗi bất cân xứng:**

- **False Negative (FN — bỏ sót sinh viên nguy cơ thật):**
  - Hậu quả: Sinh viên thật sự có nguy cơ không được can thiệp → rớt môn, ảnh hưởng học tập dài hạn, tốn chi phí học lại.
  - **Chi phí cao — nghiêm trọng về mặt học tập.**

- **False Positive (FP — cảnh báo sai):**
  - Hậu quả ngắn hạn: Giảng viên mất thời gian kiểm tra sinh viên không có vấn đề → **alert fatigue** (khi quá nhiều FP, giảng viên ngừng tin tưởng hệ thống).
  - Hậu quả dài hạn: Sinh viên bị cảnh báo sai có thể cảm thấy **stigma** hoặc bị đánh giá tiêu cực ("hệ thống nghĩ tôi sắp rớt").
  - **Chi phí trung bình — ảnh hưởng đến trust và workload.**

**Bất cân xứng:** Cost(FN) >> Cost(FP), nhưng KHÔNG thể bỏ qua FP hoàn toàn vì nó ảnh hưởng đến usability của hệ thống.

**Mục tiêu metric chính: Recall của nhóm at-risk**

Vì chi phí FN cao, **recall (sensitivity) là chỉ tiêu chính:**

```
Recall = TP / (TP + FN)
```

Mục tiêu: Phát hiện được **ít nhất 75-80% sinh viên thật sự có nguy cơ** tại tuần 5 (trade-off giữa sớm và chính xác).

**NHƯNG: Phải báo cáo kèm precision và alert budget**

Chỉ tối ưu recall mà không quan tâm precision sẽ dẫn đến "dự đoán tất cả là Fail" → recall=100% nhưng hệ thống vô dụng.

Cần báo cáo:

1. **Precision:**
   ```
   Precision = TP / (TP + FP)
   ```
   Trong số sinh viên được cảnh báo, bao nhiêu % thật sự có nguy cơ?

2. **Alert Budget — Chi phí dự báo:**
   - Mỗi tuần, hệ thống cảnh báo bao nhiêu sinh viên? Ví dụ: 120 cảnh báo/tuần.
   - Giảng viên trung bình có thể xử lý bao nhiêu? Ví dụ: 15-20 cases/tuần với 8 giảng viên → ~150 capacity.
   - **Alert budget = số lượng cảnh báo/tuần mà đội ngũ giảng viên có thể hành động một cách có chất lượng.**

**Thiết kế operating point:**

Model output là probability: `p(Fail | features)`. Chọn threshold `τ` để quyết định cảnh báo:

```python
if risk_score >= τ:
    alert = True
```

Threshold `τ` được chọn dựa trên:
- **Recall constraint:** Recall >= 0.75 (phát hiện ít nhất 75% cases thật)
- **Alert budget constraint:** Số cảnh báo/tuần <= capacity của giảng viên

Ví dụ:
- τ = 0.4 → Recall=0.82, Precision=0.31, 180 alerts/tuần (vượt budget, alert fatigue)
- τ = 0.6 → Recall=0.76, Precision=0.48, 95 alerts/tuần (chấp nhận được)
- τ = 0.8 → Recall=0.61, Precision=0.67, 45 alerts/tuần (bỏ sót quá nhiều)

→ Chọn τ=0.6 để cân bằng recall và workload.

**Metrics bổ sung:**

- **F2-score** (nhấn mạnh recall hơn precision):
  ```
  F2 = 5 * Precision * Recall / (4*Precision + Recall)
  ```

- **Calibration** (§ tiếp theo): `risk_score=0.74` có thật sự nghĩa là 74% xác suất rớt môn không?

- **Fairness metrics** (Volume 2 Chapter 16): Recall có bằng nhau giữa các nhóm nhân khẩu học không? (Xem thêm phần Responsible AI)

**Tóm tắt thiết kế metric:**

| Priority | Metric | Target | Rationale |
|---|---|---|---|
| **1 (Chính)** | Recall | ≥ 0.75 | Phát hiện sinh viên nguy cơ, giảm FN |
| **2** | Alert Budget | ≤ 150/tuần | Workload của giảng viên |
| **3** | Precision | ≥ 0.45 | Tránh alert fatigue |
| **4** | Calibration Error | ≤ 0.10 | Tin cậy probability estimates |
| **5** | Fairness (Recall parity) | Δ ≤ 0.10 | Công bằng giữa các nhóm |

Thiết kế này phản ánh **asymmetric error costs** và **operational constraints** của hệ thống, đảm bảo model không chỉ accurate mà còn **usable và fair trong thực tế**.

---

# Phần 3: Thu thập và Kỹ thuật Dữ liệu (Data Collection & Engineering)

Mục này đặc tả toàn bộ lớp dữ liệu của hệ thống cảnh báo sớm sinh viên có nguy cơ học kém/rớt môn. Nguyên tắc xuyên suốt: **dữ liệu là công dân hạng nhất** (data-centric paradigm, Vol.1 Ch.1) — chất lượng dự đoán ở tuần 3/5/7 phụ thuộc vào kỷ luật kỹ thuật dữ liệu trước khi nói đến bất kỳ thuật toán nào (logistic, tree boosting hay time-aware model). Mọi quyết định làm dữ liệu phải được ghi chép, phiên bản hóa và **không bao giờ âm thầm loại bỏ hoặc điền giá trị** (no silent drops/imputations).

---

## 3.1. Tổng quan OULAD và 7 bảng dữ liệu

**Nguồn dữ liệu:** Open University Learning Analytics Dataset (OULAD) — https://research.stem.open.ac.uk/ouanalyse/dataset/ — bộ dữ liệu học tập đã anonymized, công bố kèm giấy phép mở cho mục đích nghiên cứu học thuật.

OULAD ghi lại hoạt động của khoảng **~30.000 sinh viên** qua 22 module trình bày (presentations) thuộc 7 môn học (code_module) trong các học kỳ 2013B–2014J, tại một đại học từ xa lớn của Vương quốc Anh (Open University). Đây là nền tảng dữ liệu lý tưởng cho bài toán cảnh báo sớm vì nó chứa đủ ba loại tín hiệu sớm mà yêu cầu đề tài nêu: **điểm quá trình**, **thời điểm nộp bài**, và **tương tác LMS theo tuần**.

Cấu trúc quan hệ gồm 7 bảng (khóa chính/ngoại chuẩn của OULAD):

| # | Bảng | Vai trò trong hệ thống | Khóa chính | Liên kết |
|---|---|---|---|---|
| 1 | **Courses** | Liệt kê 22 cặp `code_module` × `code_presentation` — đơn vị cohort của bài toán. Là trục để chia temporal holdout (mục 3.4). | `code_module`, `code_presentation` | — |
| 2 | **Assessments** | Danh sách bài kiểm tra/điểm quá trình của từng module-presentation: `assessment_type` (TMA/CMA/Exam), `date` (deadline quy về số ngày kể từ ngày bắt đầu module), `weight`. Nguồn để tính **điểm quá trình và deadline**. | `id_assessment` | → Courses |
| 3 | **Vle** (VLE materials) | Danh mục tài liệu/trang VLE: `id_site`, `activity_type` (resource, oucontent, quiz, forum, homepage, …), `week_from`/`week_to` (tuần mà tài liệu được kích hoạt). Cung cấp ngữ cảnh để nhóm clickstream theo loại hoạt động và theo tuần. | `id_site` | → Courses |
| 4 | **StudentInfo** | Metadata nhân khẩu học của sinh viên theo từng module-presentation: `gender`, `region`, `imd_band` (chỉ số nghèo khó khu vực), `age_band`, `disability`, `num_of_prev_attempts`, `studied_credits`, và **nhãn đầu ra** `final_result` (Pass/Fail/Withdrawn/Distinction). | `code_module`, `code_presentation`, `id_student` | → Courses |
| 5 | **StudentRegistration** | `date_registration` (ngày đăng ký so với ngày bắt đầu module), `date_unregistration` (ngày rút, trống nếu hoàn thành). Tín hiệu quan trọng: sinh viên rút sớm là dạng "rớt" tự nguyện cần tách khỏi "học kém". | `code_module`, `code_presentation`, `id_student` | → Courses, StudentInfo |
| 6 | **StudentAssessment** | Điểm và ngày nộp thật: `score` (0–100, **giá trị -1 nghĩa là không nộp bài**), `date_submission` (ngày nộp so với ngày bắt đầu module, có thể **muộn hơn deadline**). Nguồn của feature điểm quá trình và trễ bài. | `id_assessment`, `id_student` | → Assessments |
| 7 | **StudentVle** | Clickstream tương tác LMS: mỗi dòng là số lần click (`sum_click`) của một sinh viên trên một site VLE trong một ngày (`date`). Kết hợp với `Vle` để tổng hợp thành feature hành vi theo tuần. Bảng lớn nhất của OULAD (~10 triệu dòng). | `code_module`, `code_presentation`, `id_student`, `id_site`, `date` | → Vle, StudentInfo |

**Điểm cần lưu ý về lược đồ:** khóa tự nhiên là bộ ba (`code_module`, `code_presentation`, `id_student`) — cùng một sinh viên xuất hiện nhiều lần khi học nhiều module. Điều này quyết định cách chia dữ liệu group-aware ở mục 3.4.

---

## 3.2. Đánh giá theo Bốn Trụ cột Dữ liệu (Volume, Variety, Veracity, Velocity)

Áp dụng **Four Pillars Framework** (Vol.1, Ch.4) để kiểm định xem OULAD có đủ điều kiện làm nền dữ liệu cho một hệ thống ML cảnh báo sớm không.

### Volume (Khối lượng)
- ~30.000 sinh viên × ~22 module-presentation ≈ **~32.593 dòng StudentInfo** (mỗi dòng là một sinh viên-một module) và ~10 triệu dòng clickstream.
- **Đủ lớn để huấn luyện** logistic và tree boosting với feature tổng hợp theo tuần; không đủ lớn cho deep learning thuần túy — đây là lập luận ủng hộ các model dạng bảng (tabular).
- **Câu hỏi chủ chốt của bài toán bất cân bằng lớp:** nhãn "rớt" (Fail + Withdrawn) chiếm ~40% toàn dữ liệu nhưng nhóm **"risk" thực sự** — sinh viên rớt mà có tín hiệu dự đoán được ngay từ tuần 3–5 — hẹp hơn nhiều. Với 22 module-presentation, khi chỉ giữ các presentation trong tập huấn luyện, số mẫu dương ở snapshot tuần 3 có thể chỉ còn vài nghìn. **Hành động:** (i) kiểm đếm mẫu dương/âm ở từng mốc tuần 3/5/7 **trước khi** chọn ngưỡng chia train/test; (ii) nếu lớp thiểu số < ~10% ở một mốc, dự kiến trọng số lớp hoặc Focal Loss cho tree boosting; (iii) ghi lại cỡ mẫu hiệu dụng vào experiment log để các chỉ số recall của nhóm risk không được diễn giải ngoài khoảng hội tụ thống kê (khoảng tin cậy Wilson ~95% phải được báo cáo cùng recall).

### Variety (Đa dạng nguồn)
Hệ thống kết hợp đúng **3 nguồn tín hiệu sớm** theo yêu cầu đề tài:
1. **Clickstream tương tác LMS** (StudentVle + Vle): tổng click theo tuần, số site truy cập, độ phủ activity_type, xu hướng so với trung bình cá nhân và cohort.
2. **Điểm quá trình** (Assessments + StudentAssessment): điểm TMA/CMA đã công bố, tình trạng nộp/-1, độ lệch so với trung bình module.
3. **Metadata quá khứ** (StudentInfo + StudentRegistration): `num_of_prev_attempts`, `studied_credits`, `date_registration` — đây là tín hiệu **không phải demographic** và được phép dùng làm feature (khác gender/region/imd_band — xem mục 3.5).

Điểm mạnh của Variety ở đây là cho phép truy vết nguyên nhân của một cảnh báo: ví dụ chuẩn của đề tài — *"tuần 5 risk=0.74 vì giảm VLE activity + trễ 2 bài"* — cần cả nguồn (1) lẫn (2) để giải thích.

### Veracity (Độ tin cậy)
Dữ liệu đã anonymized nhưng vẫn có các bất thường phải xử lý có hệ thống — xem mục 3.3. Ba vấn đề tiêu biểu: giá trị `-1` trong điểm, ngày nộp muộn hơn deadline phải quy về **tuần học** (không phải ngày tuyệt đối), và sinh viên rút module giữa kỳ vẫn nằm trong dữ liệu.

### Velocity (Tốc độ sinh dữ liệu)
Dữ liệu hành vi sinh **theo từng ngày**, nhưng đơn vị tiêu thụ của hệ thống là **tuần học**. Kiến trúc pipeline:
- **Chốt snapshot cuối tuần W** (tối Chủ nhật): tổng hợp clickstream, điểm, tình trạng nộp của mọi sinh viên đến hết tuần W.
- **Chạy dự đoán đầu tuần W+1** và đẩy cảnh báo tới giảng viên — đúng nhịp vận hành thực tế của một học kỳ mới.
- Ràng buộc cứng: **feature chỉ được dùng dữ liệu có `date` ≤ cuối tuần W**; mọi feature "tương lai" (điểm của assessment có deadline sau tuần W, click của tuần sau) bị lọc bằng assertion tự động trong pipeline. Cảnh báo thực thi bằng kiểm thử: với mọi mốc dự đoán W ∈ {3, 5, 7}, pipeline phải fail-fast nếu phát hiện bất kỳ giá trị feature nào có mốc thời gian > W.

Kết luận Four Pillars: OULAD đạt yêu cầu Volume/Variety/Veracity sau vệ sinh, và Velocity ép pipeline có kiến trúc snapshot tuần — chính là hình dạng của hệ thống khi deploy thật.

---

## 3.3. Kiểm tra chất lượng và vệ sinh dữ liệu (Data Hygiene & Veracity Audit)

Thực hiện một **Veracity Audit** có hệ thống (Vol.1 Ch.4 — data health monitoring) trước khi feature hóa. Mỗi bất thường được ghi vào một bảng audit với: hiện tượng, số dòng ảnh hưởng, quy tắc xử lý, và lý do. **Nguyên tắc: không lặng lẽ drop hoặc điền giá trị.**

| # | Bất thường | Hiện tượng | Quy tắc xử lý bắt buộc |
|---|---|---|---|
| 1 | **Điểm `-1`** trong StudentAssessment | Giá trị -1 nghĩa là **không nộp bài** (withdrawn/thiếu bài), KHÔNG phải 0 điểm thật. Nếu để nguyên, mô hình học sai semantics. | Tách thành hai feature: `is_missing_submission ∈ {0,1}` và `score` (chỉ tính khi nộp, trung bình cộng có trọng số `weight`). **Không** điền -1 → 0, không điền mean/median. Số bài không nộp đến tuần W tự nó là feature dự đoán mạnh. |
| 2 | **`date_submission` muộn hơn deadline** | Sinh viên nộp trễ vẫn có điểm (tùy chính sách module). Dùng ngày tuyệt đối sẽ làm feature không so sánh được giữa module. | Quy đổi tất cả mốc thời gian về **tuần học tương đối**: `late_days = date_submission − assessment.date`; feature `n_late_submissions` (đếm số bài trễ > 0 ngày đến tuần W) và `avg_late_days`. Cùng quy ước cho clickstream: `date` → `week = ceil((date − module_start)/7)`. |
| 3 | **Sinh viên không có tương tác VLE nào** (dòng StudentVle bằng 0 hoặc không tồn tại) đến tuần W | Có thể là: (a) chưa bắt đầu thật sự, (b) rút sớm, (c) lỗi ghi log. | Không drop. Feature hóa một cách tường minh: `total_clicks_w1..wW`, `weeks_inactive` (số tuần liên tiếp cuối có 0 click), `has_any_interaction ∈ {0,1}`. Đối chiếu với `date_unregistration`: nếu sinh viên đã rút trước tuần W thì **loại khỏi tập dự đoán của tuần W** (không còn đối tượng để cảnh báo) — đây là loại bỏ có lý do được ghi trong audit log, không phải silent drop. |
| 4 | **Module có cấu trúc assessment khác nhau** | Số lượng, loại (TMA/CMA/Exam), trọng số và lịch deadline khác nhau giữa code_module; một số assessment có `date` = trống (Exam cuối kỳ). | Không so sánh điểm tuyệt đối giữa module. Feature điểm phải **chuẩn hóa theo module-presentation**: `score_z = (score − μ_module) / σ_module` tính trên tập huấn luyện (tránh leakage chuẩn hóa); feature `n_assessments_due_by_wW` và `n_assessments_completed_by_wW` mô tả tiến độ tương đối. Assessment có `date` trống được coi là sự kiện cuối kỳ — bị loại khỏi feature ở mọi mốc W ≤ 7 vì là thông tin tương lai. |
| 5 | **Presentation khác nhau có cohort khác nhau** | 2013B vs 2014B (cùng module) có thể khác tỉ lệ rớt, khác cấu trúc VLE, khác độ khó. | Kiểm định phân phối các feature then chốt giữa các presentation (KS test, Vol.2 Ch.12) và ghi chênh lệch. Đây không phải lỗi dữ liệu mà là **sự thật về drift theo học kỳ** — lý do trực tiếp dẫn đến temporal holdout ở mục 3.4. Tỉ lệ base-rate rớt theo presentation được ghi lại để dùng trong phân tích calibration sau này. |
| 6 | **`imd_band`/`age_band` thiếu nhãn "Missing"** hoặc giá trị rỗng; `date_registration` âm sâu (đăng ký trễ) | Thiếu metadata ở một bộ phận sinh viên. | Giữ nguyên nhãn thiếu là một giá trị category riêng ("Unknown") — không suy đoán. Với demographic, các cột này chỉ dùng để **đo fairness** (mục 3.5), nên thiếu nhãn được báo cáo trong nhóm "Unknown" của bảng fairness. `date_registration` trễ (gần hoặc sau ngày bắt đầu module) là một feature hành chính hợp lệ: đăng ký muộn liên quan tới rớt. |

**Tổng kết audit:** xuất một báo cáo tự động (data quality report) mỗi lần nạp phiên bản dữ liệu mới — số dòng, tỉ lệ từng bất thường, và diff so với phiên bản trước. Báo cáo này là artifact bắt buộc trong experiment log (mục 3.6).

---

## 3.4. Chia dữ liệu temporal theo presentation/module (Temporal Holdout Split)

**Quy tắc cứng: KHÔNG chia random theo sinh viên.** Random split đo lường khả năng nội suy trong một học kỳ đã biết — không phản ánh điều kiện vận hành thật: **cảnh báo luôn chạy trên một học kỳ mới mà mô hình chưa từng thấy**.

**Thiết kế chia:**
- **Train:** các presentation 2013B, 2013J (và 2014B nếu giữ 2014J cho test).
- **Validation (điều chỉnh siêu tham số, chọn ngưỡng cảnh báo):** một presentation giấu, ví dụ 2014B.
- **Test (đánh giá cuối):** presentation 2014J — temporal holdout "tương lai" so với mọi dữ liệu huấn luyện.

Cấu trúc này mô phỏng đúng dòng thời gian triển khai: huấn luyện trên quá khứ, dự đoán học kỳ tới. Nó cũng là **biện pháp chống leakage và drift theo học kỳ** theo tinh thần Robust AI (Vol.2 Ch.14): nếu hiệu năng trên temporal holdout giảm rõ so với random split, ta đã đo được covariate/prior shift thực tế (P(x), P(y) đổi theo cohort) thay vì bị đánh lừa bởi đánh giá lạc quan.

**Group-aware split:** sinh viên học nhiều module xuất hiện nhiều dòng trong dữ liệu. Nếu một sinh viên rơi vào cả train và test, mô hình có thể "nhớ" cá nhân đó (leakage cấp cá nhân) và làm phồng hiệu năng. Do đó:
- Chia theo **nhóm sinh viên**: hàm `GroupShuffleSplit`/`GroupKFold` với `groups = id_student` (hoặc chia theo nguyên phân hoạch presentation, vốn đã tự group).
- Kiểm thử tự động sau khi chia: `assert intersect(train_students, test_students) == ∅`. Assertion này nằm trong CI của pipeline.

**Kiểm tra bổ sung trước khi khóa split:**
- Báo cáo phân phối nhãn `final_result` theo presentation để xác nhận mức drift base-rate giữa train/test.
- Báo cáo cỡ nhóm risk ở mỗi mốc tuần trên tập test để đảm bảo recall của nhóm risk được ước lượng trên cỡ mẫu đủ lớn (kèm khoảng tin cậy).
- Nếu dữ liệu gộp nhiều `code_module`, cân nhắc chéo module: train trên một tập module, test trên module ít thấy — báo cáo cả hai kịch bản (in-module temporal và cross-module) vì hệ thống thật sẽ được áp cho module mới.

**Không dùng feature tương lai:** chia temporal không tự động chống feature leakage. Cơ chế snapshot tuần W (mục 3.2 — Velocity) và assertion "mọi mốc thời gian trong feature ≤ W" là lớp phòng thủ thứ hai. Điều này áp dụng cho cả việc chuẩn hóa feature (μ, σ chỉ tính trên train) và mọi thống kê cohort (trung bình click của module chỉ tính trên sinh viên tập train).

---

## 3.5. Đối xử với thuộc tính nhạy cảm (Handling Sensitive Attributes)

Các thuộc tính demographic trong StudentInfo — `gender`, `region`, `imd_band` (bậc nghèo khó khu vực), `age_band`, `disability` — được đối xử theo một quy tắc hai vai trò tách bạch:

1. **KHÔNG dùng làm feature dự đoán.** Lý do:
   - **Tránh mô hình học định kiến gián tiếp:** với demographic trong feature, mô hình có thể suy ra "risk cao" từ proxy của hoàn cảnh kinh tế - xã hội (imd_band, region) thay vì từ hành vi học tập — tức là gán nhãn định kiến lên nhóm thay vì phát hiện tín hiệu can thiệp được. Tín hiệu hành vi (click, nộp bài, điểm) là thứ giảng viên *có thể tác động*; hoàn cảnh demographic thì không.
   - **Đúng bản chất hệ thống:** đề tài yêu cầu output là **cảnh báo hỗ trợ, không gắn nhãn năng lực cá nhân**. Một mô hình dùng demographic để chấm điểm rủi ro cá nhân đi ngược nguyên tắc này một cách có hệ thống.

2. **GIỮ LẠI trong dữ liệu để đo fairness ở giai đoạn đánh giá.** Nhóm này được giữ ở nhánh riêng của pipeline (đường "evaluation-only") và chỉ JOIN vào sau khi dự đoán xong để tính các chỉ số công bằng theo nhóm (Vol.2 Ch.16):
   - **Demographic parity gap:** chênh lệch tỉ lệ cảnh báo dương giữa các nhóm.
   - **Equalized odds gap:** chênh lệch TPR (≡ recall của nhóm risk — chỉ số chính của đề tài) và FPR giữa các nhóm; ví dụ: hệ thống không được kém bắt sinh viên nguy cơ nhóm `disability=Yes` so với `No`.
   - **Calibration theo nhóm:** độ tin cậy của điểm risk phải như nhau giữa nhóm — nếu "risk = 0.74" nghĩa là ~74% thật sự rớt ở nhóm này nhưng chỉ ~55% ở nhóm kia thì điểm số không trung thực, phá vỡ yêu cầu calibration của đề tài.
   - Trong báo cáo fairness, nhóm `Unknown` (metadata thiếu) được trình bày riêng, không gộp vào nhóm lớn nhất.

**Đây là một quyết định Responsible-AI-by-design và phải được ghi rõ trong tài liệu hệ thống:** loại demographic khỏi feature space là rào chắn ở cấp dữ liệu (pre-processing bias mitigation), nhưng fairness vẫn phải được *đo lường*, không được *giả định* — vì proxy gián tiếp (pattern hành vi tương quan với hoàn cảnh) vẫn có thể tạo chênh lệch hệ thống. Ghi nhận thêm: loại demographic khỏi feature làm tradeoff predictive-performance-vs-fairness trở nên tường minh; nếu accuracy giảm nhẹ nhưng recall của nhóm thiểu số được san bằng, đó là lựa chọn đúng cho hệ thống cảnh báo hỗ trợ.

---

## 3.6. Quản lý phiên bản dữ liệu và quyền riêng tư (Data Versioning & Privacy)

### Phiên bản hóa dữ liệu (Data Versioning)
- Mỗi bản snapshot OULAD (gốc và đã qua Veracity Audit) được phiên bản hóa bằng **DVC hoặc tương đương** (data version control song song với git của code); tag rõ: `oulad-raw-v1`, `oulad-clean-v2`, kèm ngày nạp, nguồn tải và **mã hash SHA-256 của toàn bộ dữ liệu đầu vào**.
- **Hash dữ liệu được ghi vào mọi experiment log:** mỗi lần huấn luyện, bản ghi experiment (MLflow/W&B) phải chứa: `data_hash`, cấu trúc split (danh sách presentation train/validation/test), seed, mã hash của file cấu hình feature, và phiên bản code (git commit). Đây là điều kiện tối thiểu của **reproducibility** (Vol.1 Ch.14 — MLOps: version control, experiment tracking, reproducibility): một kết quả không truy vết được về dữ liệu + code + cấu hình thì không phải kết quả khoa học.
- Mọi thay đổi quy tắc vệ sinh (mục 3.3) tạo phiên bản dữ liệu mới và phải chạy lại bộ kiểm định chất lượng + diff report so với phiên bản trước.

### Quyền riêng tư và nguy cơ tái định danh
- **Rủi ro thật dù đã anonymized:** dữ liệu clickstream hành vi chi tiết (mẫu truy cập ngày này qua ngày khác, lịch nộp bài, chuỗi module học) có tính **tính duy nhất cao** — các nghiên cứu về reidentification cho thấy ít nhất vài chục sự kiện hành vi thường đủ để suy ra cá nhân khi kết hợp với nguồn ngoài. OULAD không chứa tên/email, nhưng điều đó không đồng nghĩa ẩn danh theo nghĩa quy phạm pháp lý (anonymization ≠ pseudonymization).
- **Biện pháp theo ngữ cảnh:**
  - **Phạm vi nội bộ:** giới hạn truy cập theo vai trò (RBAC); không xuất bảng cá nhân hóa ra ngoài nhóm phát triển; khóa mọi bản ghi truy vấn.
  - **Nếu công bố kết quả/dữ liệu tổng hợp** (báo cáo, dataset feature): áp dụng **differential privacy** — thêm nhiễu calibrated và cam kết hình thức Pr[M(D) ∈ S] ≤ exp(ε)·Pr[M(D′) ∈ S] + δ cho mọi thống kê công bố (Vol.2 Ch.13), ví dụ DP-noise cho các bảng phân bố theo nhóm demographic; chọn ε theo mục tiêu công bố (ε nhỏ cho bảng nhóm nhỏ).
  - **Ứng viên nâng cao:** huấn luyện federated/DP-SGD nếu bài toán mở rộng sang nhiều trường — không bắt buộc cho phạm vi OULAD nội bộ nhưng nêu trong thiết kế để mở rộng.

### Quyền được xóa dữ liệu (Right-to-be-forgotten) và unlearning
- Đề xuất quy trình **machine unlearning** cho trường hợp sinh viên yêu cầu xóa (Vol.2 Ch.16): (1) đánh dấu `id_student` cần xóa trong sổ đăng ký dữ liệu; (2) tái huấn luyện mô hình trên dữ liệu đã loại (exact unlearning — khả thi vì chi phí huấn luyện thấp với dữ liệu OULAD và model dạng bảng, đây là lựa chọn chính); (3) nếu cần lazy removal cho deployed model, áp dụng approximated unlearning (loại ảnh hưởng mẫu/lưu ảnh hưởng qua influence functions) và chạy kiểm định không-thành-viên (membership-inference test) để xác minh ảnh hưởng đã giảm; (4) ghi vào audit trail: ai yêu cầu, dữ liệu nào xóa, mô hình nào được tái tạo, ngày giờ.
- Với hệ thống cảnh báo: **không lưu "điểm risk" lịch sử dính mắc cá nhân** lâu hơn chu kỳ can thiệp (ví dụ: xóa cảnh báo chi tiết sau khi học kỳ kết thúc + thời gian giữ tối thiểu theo quy định); báo cáo lưu hành chỉ ở dạng tổng hợp hoặc hashed.

### Ghi chú vận hành liên kết mục tiêu đề tài
Toàn bộ lớp dữ liệu này phục vụ trực tiếp hình cảnh báo chuẩn: *"Tuần 5, risk = 0.74 vì tổng click tuần 4 giảm 62% so với trung bình 3 tuần trước của chính sinh viên + 2 bài nộp trễ deadline; đề xuất giảng viên chủ động liên hệ kiểm tra — không tự động xử phạt, không gắn nhãn năng lực."* Mỗi thành phần câu này tương ứng một quyết định dữ liệu: điểm risk calibration (đo ở nhóm, mục 3.5), feature clickstream theo tuần và trễ bài (mục 3.2–3.3), và ranh giới hành động con người-trong-vòng (human-in-the-loop) là một ràng buộc thiết kế kế thừa xuống mọi tầng sau của hệ thống.

---

# 4. Thiết kế Feature (Feature Engineering)

Feature engineering là giai đoạn quyết định chất lượng của toàn bộ hệ thống cảnh báo sớm. Theo nguyên lý *data-centric* của ML Systems (Vol. 1, Ch. 4), chất lượng đầu ra bị ràng buộc trước hết bởi **Veracity** (độ tin cậy dữ liệu) và **Velocity** (tính thời điểm của dữ liệu) chứ không bởi sự tinh vi của thuật toán. Do đó, Section này được tổ chức quanh bốn cam kết kỹ thuật:

1. **Thật (Veracity):** mọi feature phản ánh đúng hành vi học tập đến thời điểm dự đoán, không rò rỉ dữ liệu tương lai (data leakage).
2. **Đúng thời điểm (Point-in-time):** feature tại tuần $w$ chỉ dùng dữ liệu có `date <= cutoff(w)`.
3. **So sánh được (Comparability):** feature được chuẩn hóa theo module để so sánh hành vi giữa các môn có pattern rất khác nhau.
4. **Có trách nhiệm (Responsible):** feature mô tả *hành vi tương tác*, không được trở thành proxy gián tiếp cho đặc điểm cá nhân (giới tính, vùng miền, disability) — vì output của hệ thống là **cảnh báo hỗ trợ**, không phải nhãn năng lực.

**Quy ước thời gian.** Với OULAD, trục thời gian chuẩn hóa theo module-presentation: $t_0$ = ngày bắt đầu presentation (cột `module_presentation_length` từ bảng `courses`). "Tuần $w$" được định nghĩa là $t_0 + 7w$ ngày. Mốc dự đoán: $w \in \{3, 5, 7\}$, tương ứng $t_0+21$, $t_0+35$, $t_0+49$ ngày. Cutoff strict:

$$\text{cutoff}(w) = t_0 + 7w \quad (\text{dữ liệu hợp lệ: } \text{date} \le \text{cutoff}(w))$$

Mọi feature bên dưới được tính từ ba bảng nguồn chính của OULAD: `studentVle` (tương tác LMS), `studentAssessment` + `assessments` (điểm và nộp bài), `vle` (metadata loại tài nguyên). Điểm cuối kỳ/nhãn `final_result` chỉ dùng làm **label** ở giai đoạn huấn luyện, tuyệt đối không dùng làm feature.

---

## 4.1 Nhóm feature VLE (tương tác LMS theo tuần)

### 4.1.1. Cơ sở dữ liệu

Bảng `studentVle` gồm các cột `(code_module, code_presentation, id_student, id_site, date, sum_click)` — mỗi dòng là số click của một sinh viên vào một site VLE trong một ngày. Bảng `vle` ánh xạ `id_site` sang `activity_type` (resource, oucontent, url, quiz, forum, subpage, ouwiki, oucollaborate, ...). Nhóm feature này trả lời câu hỏi trung tâm của đề tài: **sinh viên này có đang "rơi ra" khỏi nhịp học tập của môn hay không, và từ bao giờ?**

### 4.1.2. Feature tích lũy (cumulative)

Với sinh viên $s$, module-presentation $m$, tuần $w$:

$$C_{\text{click}}(s, w) = \sum_{\text{date} \le \text{cutoff}(w)} \text{sum\_click}(s, \text{date})$$

- `cum_clicks_w`: tổng clicks từ đầu module đến hết tuần $w$.
- `cum_active_days_w`: số ngày có ít nhất 1 lần truy cập VLE — feature này thường phân biệt tốt hơn tổng clicks, vì tổng clicks bị chi phối bởi vài sinh viên "spam click" (yếu tố nhiễu của thang đo; cân nhắc Winsor hóa ở phân vị 99).
- `cum_clicks_m1`, `cum_clicks_m3`: tổng clicks sau 1 và 3 tuần đầu — cho phép model tự suy ra tốc độ tích lũy; với mốc $w=3$, `cum_clicks_m3` chính là tổng hiện tại.

Lưu ý engineering: feature tích lũy phụ thuộc *tuần* lẫn *module* (module PPP ngắn và thưa hơn GGG rất nhiều), nên nhóm này gần như bắt buộc phải qua bước chuẩn hóa ở 4.3 trước khi đưa vào model.

### 4.1.3. Feature xu hướng (delta & trend) — bắt tín hiệu "giảm activity"

Đây là nhóm feature phản chiếu trực tiếp ví dụ của đề tài ("tuần 5 risk=0.74 vì **giảm VLE activity** + trễ 2 bài"). Tín hiệu suy giảm không nằm ở giá trị tuyệt đối mà ở **đạo hàm theo thời gian**:

$$\Delta_w(s) = \text{clicks}_w(s) - \text{clicks}_{w-1}(s) \qquad \text{(clicks trong tuần } w \text{ so với tuần } w-1)$$

- `clicks_delta_w1`: $\text{clicks}_w - \text{clicks}_{w-1}$ — delta 1 tuần, nhạy nhưng nhiễu cao.
- `clicks_delta_3w`: $\text{clicks}_w - \bar{W}_{3}(s)$ với $\bar{W}_3$ là trung bình 3 tuần gần nhất trước $w$ — phiên bản trơn (smoothed), ưu tiên dùng cho mốc $w=5, 7$ khi đã đủ lịch sử.
- `active_days_delta_w1`: thay đổi số ngày active — tín hiệu "biến mất khỏi VLE" thường rõ ràng hơn giảm clicks.
- `trend_slope_w`: hệ số hồi quy tuyến tính đơn giản của `clicks` theo số tuần, ước tính bằng bình phương tối thiểu trên các tuần $1..w$:

$$\hat{\beta}_1 = \frac{\sum_{i=1}^{w}(i - \bar{i})(x_i - \bar{x})}{\sum_{i=1}^{w}(i - \bar{i})^2} \quad \text{với } x_i = \text{clicks tuần } i$$

  Slope âm kéo dài là chỉ báo sớm của nguy cơ rút lui khỏi môn học (withdrawn) — nhóm label mà ta cần recall cao.
- `gap_days_last_active`: số ngày từ lần truy cập VLE cuối cùng đến cutoff($w$). Một sinh viên có `cum_clicks` bình thường nhưng `gap_days_last_active = 12` tại tuần 5 là tín hiệu mạnh hơn mọi feature tích lũy.

### 4.1.4. Feature đa dạng loại tài nguyên (activity-type profile)

Đếm số lần truy cập (distinct `id_site` với ít nhất 1 click) theo từng `activity_type`, đến tuần $w$:

$$N_{\text{type}}(s, w, k) = \left| \{ \text{id\_site} \in \text{type } k : \exists \, \text{click}(s, \text{site}, \text{date} \le \text{cutoff}(w)) \} \right|$$

- `n_resource_w`, `n_forum_w`, `n_quiz_w`, `n_oucontent_w`: số site thuộc mỗi loại đã từng truy cập.
- `type_diversity_w = \frac{|\text{các loại đã truy cập}|}{|\text{các loại material đã mở trong module đến tuần } w|}` — tỷ lệ đa dạng tiếp cận tài nguyên. Sinh viên chỉ đọc oucontent nhưng bỏ qua forum và quiz là một profile rủi ro khác với sinh viên truy cập đều nhưng ít cường độ.
- `forum_ratio_w`: tỷ trọng clicks vào forum — forum là kênh tương tác xã hội-học thuật; rời forum thường đi trước rời hẳn môn học.

Tại tuần 3, nhóm 4.1.4 còn thưa (nhiều module chưa mở đủ loại tài nguyên), nên cần kiểm tra độ phủ feature (fraction of non-null) theo từng mốc $w$ và từng module trước khi đưa vào model — đây là một kiểm định **Volume/Veracity** theo Four Pillars của Data Engineering.

### 4.1.5. Đặc tính phân phối và xử lý nhiễu

- Phân phối clicks là heavy-tailed (log-normal-ish): chuẩn hóa bằng `log1p(cum_clicks)` trước khi z-score theo module.
- Sinh viên "click nhiều nhưng không học" (idle clicking) gây nhiễu; `active_days` và `type_diversity` đóng vai trò kiểm tra chéo.
- Với model logistic regression, một feature aggregate tốt thường đủ; với tree boosting, việc tách clicks theo tuần rời rạc (`clicks_w1..clicks_wk`) cho model tự tìm pattern nonlinearity là hợp lý — đây là một điểm khác biệt thiết kế giữa hai dòng model được so sánh trong đề tài.

---

## 4.2 Nhóm feature điểm quá trình và nộp bài (Assessment Features)

### 4.2.1. Cơ sở dữ liệu

Bảng `assessments` chứa `(code_module, code_presentation, id_assessment, assessment_type ∈ {TMA, CMA, Exam}, date, weight)`; bảng `studentAssessment` chứa `(id_assessment, id_student, date_submitted, score, is_banked)`. Lưu ý quan trọng về tính toàn vẹn dữ liệu (Veracity): trong OULAD, một số dòng của `assessments.date` bị khuyết (thường là bài kiểm tra cuối kỳ/Exam); các dòng này phải bị **loại khỏi tập feature** vì không thể đối chiếu thời gian (xem 4.4), và score `is_banked=1` phải bị loại vì điểm mang từ presentation trước không phản ánh hành vi học hiện tại.

### 4.2.2. Feature nộp bài trễ / bỏ bài

Với mỗi assessment $a$ có deadline $d_a \le \text{cutoff}(w)$:

$$\text{late}(s, a) = \max\left(0, \; \text{date\_submitted}(s, a) - d_a\right)$$

- `n_late_w`: **số bài nộp trễ tính đến tuần $w$** — feature tương ứng trực tiếp với "trễ 2 bài" trong ví dụ đề tài (tuần 5, risk 0.74).
- `n_missed_w`: số bài **đã quá deadline mà chưa nộp** — tín hiệu mạnh nhất của disengagement; phân biệt rõ với trễ vì missed thường preceding withdrawn.
- `avg_late_days_w`, `max_late_days_w`: độ trễ trung bình/tối đa (ngày).
- `has_any_submission_w`: binary — đã từng nộp ít nhất một bài chưa; với tuần 3, sinh viên chưa nộp gì dù đã có deadline là tín hiệu rất sớm.

Trường hợp đặc biệt: `date_submitted` bị khuyết nhưng deadline chưa tới không tính là missed (chưa đến hạn); `date_submitted` khuyết và deadline đã qua mới tính missed. Cẩn trọng để không nhầm "chưa có kết quả ghi nhận" với "bỏ bài" — đây là lỗi điển hình làm feature mang nhiễu giả.

### 4.2.3. Feature điểm quá trình

- `avg_score_w`: điểm trung bình có trọng số đến tuần $w$:

$$\bar{S}(s, w) = \frac{\sum_{a \in A_w(s)} \text{weight}_a \cdot \text{score}(s, a)}{\sum_{a \in A_w(s)} \text{weight}_a} \quad \text{với } A_w(s) = \{a : d_a \le \text{cutoff}(w), \text{score đã chấm}\}$$

  Điểm của CMA (computer-marked, thường weight 0 hoặc rất nhỏ) và TMA cần được tách riêng: `avg_tma_w`, `avg_cma_w`, vì ý nghĩa dự báo rất khác nhau (CMA phản ánh compliance, TMA phản ánh hiểu bài). Nếu $A_w(s) = \emptyset$ (chưa có bài nào chấm — phổ biến ở tuần 3), feature phải được đánh dấu missing và xử lý bằng missing-indicator + giá trị sentinel, **không** điền 0 (0 là một giá trị nghĩa "điểm tệ", sẽ làm sai lệch hoàn toàn nhóm tuần đầu).
- `score_trend`: khác điểm giữa bài gần nhất và trung bình các bài trước — cho thấy chiều hướng đi xuống.
- `score_vs_module_median_w`: $\text{score}_s - \text{median}_m$ của cohort cùng module — dạng chuẩn hóa nhẹ trước khi vào bước 4.3 đầy đủ.

### 4.2.4. Feature thời hạn và tiến độ

- `days_to_next_deadline`: khoảng cách từ cutoff($w$) đến deadline gần nhất chưa trễ — sinh viên sát deadline mà chưa nộp và đồng thời VLE giảm activity là profile rủi ro điển hình (chính là tổ hợp trong ví dụ đề tài).
- `completion_ratio_w`:

$$\rho(s, w) = \frac{|\{a : d_a \le \text{cutoff}(w), \text{đã nộp}\}|}{|\{a : d_a \le \text{cutoff}(w)\}|}$$

- `n_assessments_opened_w`: số assessment đã mở (deadline đã công bố) đến tuần $w$ — dùng làm mẫu số chuẩn hóa để tỷ lệ hoàn thành không bị trôi theo cấu trúc đề cương từng module.

### 4.2.5. Điều chỉnh deadline về tuần học (week alignment)

Các module OULAD có cấu trúc deadline lệch nhau: cùng "tuần 5" nhưng ở module GGG có thể đã có 2 TMA qua hạn, ở BBB có thể chưa có bài nào. Điều này gây sai lệch so sánh tuyệt đối (xem 4.3). Hai điều chỉnh bắt buộc:

1. **Chuẩn hóa deadline về tuần module:** $\text{week}_a = \lfloor (d_a - t_0) / 7 \rfloor$, mọi feature assessment được index theo `week_a` thay vì `date` tuyệt đối.
2. **Tính feature theo "deadline đã mở" chứ không theo "tuần tuyệt đối":** nhóm feature `n_late_w`, `completion_ratio_w` luôn được tính trên tập assessment có $\text{week}_a \le w$, kèm `n_assessments_opened_w` làm normalizer để model tự điều chỉnh.

---

## 4.3 Chuẩn hóa theo module (Per-Module Normalization)

### 4.3.1. Tại sao bắt buộc

Mỗi module OULAD có một "chân dung VLE" rất khác nhau: PPP thưa và ngắn, GGG dài và dày tương tác, BBB ở giữa; số lượng assessment, timing TMA, mật độ resource cũng khác hẳn. Học sinh click 40 lần/tuần ở PPP có thể là mức tích cực, nhưng ở GGG là mức thấp. So sánh giá trị tuyệt đối qua ranh giới module là lỗi so sánh không cùng thang đo ( apples-to-oranges ), và hậu quả nghiêm trọng về **fairness**: module nào LMS dày đặc sẽ có sinh viên bị "điểm feature thấp" một cách hệ thống dù hành vi học bình thường — model sẽ sinh cảnh báo sai lệch theo module thay vì theo rủi ro thật.

Giải pháp chuẩn: tính các thống kê chuẩn hóa **bên trong từng module-presentation** $m$ (đơn vị chuẩn hóa nhỏ nhất có đủ cohort, thông thường vài trăm sinh viên — đủ ổn định về mặt thống kê):

$$z_{m}(x) = \frac{x - \mu_m}{\sigma_m} \qquad \text{hoặc} \qquad r_m(x) = \frac{\text{rank of } x \text{ trong cohort } m}{|m|}$$

- Z-score: tuyến tính, phù hợp logistic regression; dễ diễn giải ("thấp hơn 1.5 độ lệch chuẩn so với mặt bằng môn").
- Rank/quantile (empirical CDF): phi tham số, robust với heavy tail của clicks, phù hợp làm input cho tree boosting và làm cơ sở cho các nhóm fairness (so sánh phân phối điểm risk giữa các nhóm không bị méo bởi thang đo).
- **Nguy hiểm nhất cần tránh:** chuẩn hóa dùng thống kê của **toàn bộ presentation gồm cả dữ liệu sau cutoff** (ví dụ tính $\mu_m$ trên cả học kỳ). Đây là một dạng data leakage tinh vi (look-ahead qua thống kê chuẩn hóa). Thống kê $\mu_m, \sigma_m$ phải được tính **chỉ trên dữ liệu đến cutoff($w$)** và chỉ trên sinh viên thuộc presentation (cohort) — tức normalizer cũng phải point-in-time (xem 4.4).

Với label imbalance theo presentation (thuật ngữ B/J có thời điểm nghỉ khác nhau), rank-normalization theo module-presentation cũng giúp giảm confound giữa "mùa presentation" và "rủi ro cá nhân".

### 4.3.2. Module embedding cho tree boosting

Bên cạnh chuẩn hóa số học, với các model tree boosting (XGBoost/LightGBM), một cách tiếp cận bổ sung là học **module embedding**:

- Biến `code_module` × `code_presentation` được encode thành learned dense embedding (kích thước 4–8) hoặc để LightGBM tự xử lý categorical (`categorical_feature`). Model có thể tự điều chỉnh "mức click nào là thấp **tùy module**" thông qua tương tác giữa embedding và feature clicks.
- Ưu điểm: giữ được nonlinearity và interaction mà z-score xóa bỏ. Nhược điểm: module ít dữ liệu (PPP) sẽ có embedding kém ổn định — cần kiểm tra bằng cross-validation theo presentation (train 2013B/J, test 2014B/J) thay vì split ngẫu nhiên.
- So sánh thiết kế: logistic regression + z-score (phiên bản transparent, dễ audit calibration) vs. boosting + embedding (phiên bản performance). Chính sự so sánh này là một phần kết quả nghiên cứu của đề tài, không phải lựa chọn tiện tay.

### 4.3.3. Metadata sinh viên — dùng hạn chế và có lý do

Bảng `studentInfo` có các cột `gender`, `region`, `highest_education`, `imd_band`, `age_band`, `disability`. **Nguyên tắc: không đưa các cột này vào feature.** Lý do:

1. **Về phẩm chất dự báo:** chúng là proxy yếu so với hành vi tuần; và đã được phản ánh gián tiếp qua hành vi thực.
2. **Về đạo đức và fairness:** đưa giới tính/địa vị kinh tế (imd_band)/trình độ vào input mở đường cho phân biệt đối xử trực tiếp và gián tiếp (proxy discrimination); output của hệ thống là cảnh báo hỗ trợ, và nhãn năng lực không được vay mượn thông tin đặc điểm cá nhân.
3. **Vai trò hợp lệ duy nhất:** các cột này được giữ lại trong **tập phân tích fairness** (đánh giá recall/calibration theo nhóm ở giai đoạn evaluation, như yêu cầu đề tài) — dùng để *kiểm tra* model, không dùng để *dự đoán*. Một feature metadata duy nhất được cân nhắc đưa vào là `num_of_prev_attempts` (số lần học lại) vì (a) là yếu tố dữ liệu hành vi, (b) mô tả trạng thái thực hiện môn, và (c) lý do sử dụng được ghi rõ trong feature catalog; kể cả feature này cũng cần audit xem nó tạo chênh lệch recall giữa các nhóm như thế nào trước khi chốt.

Nguyên tắc tổng: **mọi feature trong catalog phải có (i) nguồn dữ liệu gốc, (ii) công thức tính, (iii) lý do nghiệp vụ, (iv) mức độ rò rỉ tiềm năng đã audit** — tương ứng tư duy "documentation as first-class artifact" của MLOps (Vol. 1, Ch. 14).

---

## 4.4 Kiểm định point-in-time tự động (Point-in-Time Feature Audit)

### 4.4.1. Nguyên lý

Data leakage là lỗi phá hủy âm thầm nhất của hệ thống dự đoán sớm: model "biết trước" tương lai trong lúc validation cho kết quả đẹp, nhưng khi deploy thì sụp đổ hoàn toàn. ML Systems gọi đây là sự kiện **silent failure** — không có lỗi runtime nào được báo; chỉ có drift kết quả khi vào production. Do đó rào chắn chống leakage phải là **kiểm thử tự động, chạy trong CI, fail loud** — không phải review thủ công.

Nguyên tắc cứng (invariant):

> Với mọi feature $f$ trong catalog, mọi snapshot tại tuần $w$: tập dòng dữ liệu nguồn tham gia tính $f$ phải thỏa mãn điều kiện thời gian của nguồn — `studentVle.date ≤ cutoff(w)`, `studentAssessment.date_submitted ≤ cutoff(w)` và `assessments.date ≤ cutoff(w)` (đối với tính "đã mở/trễ"), và mọi thống kê chuẩn hóa chỉ tính trên dữ liệu ≤ cutoff(w).

### 4.4.2. Pipeline snapshot duy nhất với tham số (w, cutoff)

Kiến trúc bắt buộc: **một pipeline duy nhất** `build_snapshot(w, cutoff, config)` sinh feature cho cả ba mốc 3/5/7 — không viết ba pipeline riêng, vì ba pipeline riêng gần như chắc chắn lệch nhau theo thời gian (đây là dạng "pipeline debt" trong taxonomy technical debt của MLOps). Cấu trúc khuyến nghị:

```python
# Sơ đồ khái niệm (chứ không phải code chạy được)
def build_snapshot(w: int, presentation: tuple) -> Snapshot:
    cutoff = presentation_start + 7 * w
    vle = studentVle.filter(date <= cutoff)              # CHỈ dữ liệu quá khứ
    asmt = studentAssessment.filter(date_submitted <= cutoff)
    opened = assessments.filter(date <= cutoff)          # bài đã mở đến tuần w
    feats = FeatureBuilder(vle, asmt, opened).derive()   # 4.1 + 4.2
    feats = feats.module_normalize(stats=cohorts_stats(w))  # 4.3, normalizer cũng point-in-time
    assert feat_audit(feats, cutoff) == 0                # 4.4, fail loud trong CI
    return Snapshot(w, cutoff, feats, feature_schema_version, data_version)
```

- Ba snapshot $w=3,5,7$ được sinh bằng **cùng một** hàm, chỉ khác tham số $w$ — bảo đảm sinh code tái sử dụng.
- Mỗi snapshot được gắn `data_version` (hash của tập OULAD) và `feature_schema_version`; huấn luyện model đọc snapshot đã version, không bao giờ tính feature ad-hoc trong script huấn luyện. Đây là mô hình thu nhỏ của **feature store** (Vol. 2, Ch. 12): một nơi duy nhất sinh feature, mọi consumer (logistic, boosting, time-aware) dùng cùng một nguồn, tránh skew giữa các model so sánh.

### 4.4.3. Kiểm thử tự động đối chiếu thời gian từng nguồn

Bộ test chạy trong CI (mỗi commit và mỗi lần build snapshot), gồm các lớp:

1. **Test lọc thời gian (row-level):** với mỗi snapshot $w$, sinh ngẫu nhiên N mẫu feature, truy ngược về dòng nguồn; mọi dòng nguồn phải thỏa điều kiện `date ≤ cutoff(w)` của bảng tương ứng. Bất kỳ vi phạm nào → pipeline fail.
2. **Test tính đơn điệu theo w:** feature tích lũy phải không giảm khi $w$ tăng: `cum_clicks_3 ≤ cum_clicks_5 ≤ cum_clicks_7`; `n_late_3 ≤ n_late_5 ≤ n_late_7`. Vi phạm đơn điệu là dấu hiệu leakage hoặc bug index.
3. **Test thay đổi khi dịch cutoff (perturbation test):** với cùng $w$, xóa các dòng dữ liệu có `date` trong khoảng $(\text{cutoff}(w), \text{cutoff}(w)+\delta]$ của dữ liệu gốc — kết quả snapshot **không được thay đổi**. Nếu thay đổi, feature đã nhìn trộm tương lai. (Cách làm ngược cũng được: thêm dữ liệu tương lai bị lọc bớt so với không bị lọc.)
4. **Test label cách ly:** kiểm tra metadata snapshot xác nhận `final_result`/Exam score không xuất hiện trong bất kỳ cột feature nào (tìm theo tên cột và theo lineage nguồn).
5. **Test chuẩn hóa point-in-time:** tính lại $z_m$ với thống kê rút gọn chỉ đến cutoff — phải bằng $z_m$ trong snapshot. Đối chiếu normalizer như đối chiếu feature.
6. **Test độ phủ (coverage):** tỷ lệ missing của từng feature theo từng (module, w); feature có độ phủ < 50% tại $w=3$ bị đánh dấu và chỉ được dùng với missing-indicator hoặc bị loại — tránh model học "missing = rủi ro" giả tạo ở tuần đầu.

Mọi test fail phải chặn việc commit snapshot vào feature store và in ra dòng nguồn vi phạm cụ thể (ngày, bảng, sinh viên anonymous-ID) để debug — tư duy "measure everything" của Vol. 2: không thể đảm bảo điều mình không đo được.

### 4.4.4. Tái hiện (Reproducibility) và liên kết đến cảnh báo

- Snapshot gắn `(w, cutoff, data_version, schema_version, git commit)` → bất kỳ kết quả "tuần 5, risk = 0.74" nào cũng truy được ngược về đúng snapshot đã sinh feature. Khi giảng viên nhận cảnh báo, dòng giải thích "giảm VLE activity (z = −1.6, delta tuần 4→5 = −38 clicks) + trễ 2 bài" được sinh từ chính các feature 4.1.3/4.2.2 của snapshot đó — bảo đảm tính **explain-by-construction** của cảnh báo.
- Cảnh báo được thiết kế như thông tin hỗ trợ quyết định: đề xuất giảng viên chủ động kiểm tra và liên hệ sinh viên; **không** gắn nhãn năng lực cá nhân, **không** dùng làm căn cứ tự động xử phạt hay hạn chế quyền đăng ký. Feature engineering giữ vai trò của nó trong chuỗi đó: feature mô tả *hành vi tương tác với môn học tại một thời điểm*, không mô tả *con người*.

---

## 4.5. Bảng tổng kết feature (Feature Catalog — bản tóm tắt)

| Nhóm | Feature tiêu biểu | Nguồn OULAD | Ghi chú kỹ thuật |
|---|---|---|---|
| VLE tích lũy | cum_clicks_w, cum_active_days_w, log1p(cum_clicks) | studentVle | heavy-tail → log transform; chuẩn hóa 4.3 |
| VLE xu hướng | clicks_delta_w1, clicks_delta_3w, trend_slope_w, gap_days_last_active | studentVle | tín hiệu "giảm activity" trong ví dụ đề tài |
| VLE đa dạng | n_resource_w, n_forum_w, n_quiz_w, type_diversity_w, forum_ratio_w | studentVle + vle | kiểm coverage theo module × tuần |
| Nộp bài | n_late_w, n_missed_w, avg_late_days_w, has_any_submission_w | assessments + studentAssessment | "trễ 2 bài" = n_late_5 |
| Điểm quá trình | avg_score_w (trọng số), avg_tma_w, score_trend, score_vs_module_median | studentAssessment | missing ở w=3 → indicator, không fill 0 |
| Tiến độ | completion_ratio_w, days_to_next_deadline, n_assessments_opened_w | assessments | week_a alignment bắt buộc |
| Chuẩn hóa | z_m(x) hoặc rank_m(x), module embedding | — | normalizer point-in-time, tính theo module-presentation |

Nguyên tắc đóng Section: feature catalog, pipeline snapshot, và bộ kiểm định point-in-time là **một khối hạ tầng dữ liệu** — được version, được test trong CI, và được truy hồi được (traceable) từ cảnh báo cuối cùng về dòng dữ liệu gốc. Đó là điều kiện cần để ba so sánh model (logistic / boosting / time-aware) và các đánh giá recall, calibration, fairness ở các section sau có ý nghĩa — so sánh model trên feature không sạch là so sánh vô nghĩa.

---

# Phần 5: Phát triển Mô hình (Model Development)

Phần này trình bày toàn bộ quy trình phát triển mô hình dự đoán sinh viên có nguy cơ học kém/rớt môn trên bộ dữ liệu OULAD, với mục tiêu **dự báo sớm tại tuần 3, 5, 7** chỉ dùng các feature quá khứ (không dùng feature tương lai), và so sánh ba họ mô hình: logistic regression, tree boosting, và time-aware model. Nguyên tắc xuyên suốt: *mô hình là một thành phần của hệ thống, không phải là hệ thống* — mọi quyết định kiến trúc phải xuất phát từ đặc điểm dữ liệu và bối cảnh vận hành, theo tinh thần của **D-A-M Taxonomy** (Data–Algorithm–Machine, Vol.1 Ch.1). Điểm nhấn đạo đức xuyên suốt: **output là cảnh báo hỗ trợ, không phải nhãn năng lực cá nhân** — ví dụ "tuần 5, risk=0.74 vì giảm VLE activity + trễ 2 bài; đề xuất giảng viên kiểm tra", tuyệt đối không dùng để tự động xử phạt hay xếp loại sinh viên.

---

## 5.1 Lựa chọn kiến trúc theo đặc điểm bài toán (Architecture Selection)

Áp dụng **Architecture Selection Framework** (Vol.1 Ch.6) — chọn kiến trúc từ đặc tính *pattern* của dữ liệu, không từ xu hướng:

| Tiêu chí | Đặc điểm bài toán | Hệ quả kiến trúc |
|---|---|---|
| Loại dữ liệu | Dữ liệu bảng (tabular): điểm quá trình, số lần nộp trễ, số click VLE theo tuần | Deep neural networks **không** có lợi thế nội tại trên tabular |
| Quy mô | OULAD: ~32.593 sinh viên × 22 module, ~10 triệu dòng clickstream; feature aggregate theo sinh-viên×module×tuần → vài chục nghìn quan sát | Quy mô nhỏ–vừa; không đủ dữ liệu để "nuôi" kiến trúc lớn |
| Pattern | Chuỗi tuần của activity + quan hệ phi tuyến giữa feature | Logistic (tuyến tính) + gradient boosting (phi tuyến, tương tác) |
| Ràng buộc vận hành | Suy diễn batch, tuần một lần; giải thích được cho giảng viên | Không cần serving latency thấp hay compression |

Ba hệ quả:

1. **Không cần neural architecture cho bài toán chính.** Trong OULAD, sau khi aggregate feature về mức sinh-viên×module, số quan sát hiệu dụng thuộc hàng 10⁴. Ở quy mô này, gradient boosting (XGBoost/LightGBM) là trạng thái kỹ thuật trên dữ liệu bảng, và mô hình linear được ưa chuộng vì tính giải thích được. Đây chính là ví dụ minh họa luận điểm của Vol.1 Ch.6: kiến trúc chỉ phát huy khi khớp loại pattern (MLP cho dense, CNN cho spatial, RNN cho temporal) — và dữ liệu bảng nhỏ–vừa rơi vào vùng mà **thứ bậc ưu tiên: logistic → gradient boosting → sequence model nhẹ**, dừng ở mức nào có lợi ích đo lường được.

2. **Time-aware ≠ sequence model nặng.** "Time-aware" ở đây nghĩa là *tôn trọng tính tuần của dữ liệu*: (a) feature cumulative đến tuần t chỉ chứa thông tin đến tuần t (không leakage tương lai — mô tả chi tiết ở mục 4), (b) huấn luyện/đánh giá theo thời gian để phản ánh đúng điều kiện vận hành. Một per-week model trên feature tổng lũy kế đã "time-aware" mà không cần LSTM.

3. **Bài học Bitter Lesson ở quy mô dự án.** Rich Sutton's Bitter Lesson (Vol.1 Ch.1) — phương pháp tổng quát tận dụng compute cuối cùng thắng kỹ thuật thủ công — áp dụng *có giới hạn* ở đây: compute rẻ cho phép sweep hyperparameter rộng và CV thời gian nhiều fold, nhưng nó **không** biện minh cho việc dùng mô hình lớn hơn dữ liệu. Nguyên tắc thực thi: **làm baseline đơn giản trước (logistic, tuần 3), đo lường, và chỉ thêm độ phức tạp khi lợi ích được định lượng trên metric suite đầy đủ (mục 6)** — từng bước thêm phức tạp phải "trả nợ" bằng cải thiện recall@k hoặc calibration, không bằng cảm tính. Mỗi lớp phức tạp thêm vào (từ logistic → boosting → sequence model) là một khoản **technical debt** (Vol.1 Ch.14: entanglement, pipeline debt) phải được bù lại bằng lợi ích thực.

---

## 5.2 Mô hình 1 — Logistic Regression (Baseline)

**Baseline bắt buộc** — mọi báo cáo kết quả của dự án phải quy chiếu về mô hình này.

### Công thức mô hình

Xác suất rủi ro của sinh viên $i$ tại module $m$, tuần $t$:

$$p_{i,m,t} = \sigma\left(\beta_0 + \sum_{j} \beta_j x_{i,m,t}^{(j)}\right) = \frac{1}{1 + e^{-(\beta_0 + \mathbf{\beta}^T \mathbf{x}_{i,m,t})}}$$

với $\mathbf{x}_{i,m,t}$ gồm: điểm assessment quá trình đến tuần $t$ (đã chuẩn hóa), số bài nộp trễ, số ngày trễ trung bình, số click VME cumulative/tuần, slope hoạt động (xu hướng giảm), số forum post, độ trễ lần click đầu tiên sau mở tài liệu…

- **Mất cân bằng lớp**: `class_weight="balanced"` (scikit-learn) đặt trọng số $w_1 = N/(2N_1)$, $w_0 = N/(2N_0)$; label dương là `fail` ∪ `withdrawn` (theo định nghĩa `final_result` trong OULAD).
- **Chuẩn hóa feature**: standardization bắt buộc (đặc biệt với regularization L2); missing được impute + thêm cột missing-indicator.
- **Regularization**: L2 với $C$ sweep trên lưới $\{0.01, 0.1, 1, 10\}$ bằng time-based CV.

### Ưu điểm

1. **Hệ số giải thích được** — tài sản quan trọng nhất của baseline trong bài toán cảnh báo hỗ trợ. Với $\text{logit} = \sigma^{-1}$, hệ số $\beta_j$ cho biết thay đổi 1 đơn vị chuẩn hóa của feature $j$ làm tăng log-odds rủi ro lên $\beta_j$; odds ratio $e^{\beta_j}$ dùng trực tiếp trong bản trình bày cho giảng viên: "mỗi bài nộp trễ thêm làm odds rủi ro tăng $e^{\beta_{\text{trễ}}}$ lần". Điều này nuôi thẳng luồng giải thích "tuần 5, risk=0.74 vì giảm VLE activity + trệt 2 bài".
2. **Xác suất khá tốt (calibration tự nhiên)** — logistic tối ưu log-loss, hàm loss này khớp trực tiếp với mục tiêu xác suất tốt; baseline thường có Brier score và ECE tốt ngay không cần post-hoc correction. Đây là mốc calibration (mục 6.3) mà boosting phải vượt qua.
3. **Mốc so sánh (reference point)** cho mọi cấu hình sau. Quy tắc của dự án: bất kỳ mô hình nào không vượt baseline trên **cả recall nhóm risk lẫn calibration** thì bị loại, dù metric tổng thể cao hơn. Baseline cũng là mạng an toàn khi hệ thống gặp sự cố (mục 9) và là cơ sở kiểm tra đơn giản nhất cho data drift sau này.

### Giới hạn cần ghi nhận (để biện minh cho mục 5.3)

- Chỉ bắt quan hệ tuyến tính (trên logit) giữa feature và log-odds; không nắm được tương tác bậc cao (ví dụ: "click thấp" chỉ nguy hiểm khi kết hợp "điểm quiz thấp").
- Cần impute + scale thủ công; nhạy với outlier của feature click (một số sinh viên click hàng nghìn lần/tuần → cân nhắc winsorize/log-transform `log1p`).

---

## 5.3 Mô hình 2 — Tree Boosting (XGBoost/LightGBM)

### Lý do chọn

- **Mạnh trên dữ liệu bảng** — học trực tiếp tương tác và phi tuyến theo từng split; không cần transform feature phi tuyến thủ công như logistic.
- **Xử lý missing tự nhiên** (learned default direction mỗi split) — hữu ích với OULAD, nơi feature "điểm assessment gần nhất" missing khi sinh viên chưa làm bài nào (missing mang ý nghĩa dự báo: chưa nộp gì đến tuần 3 là tín hiệu rủi ro mạnh).
- **Thường nhỉnh recall** nhóm risk so với logistic trên các study tương tự — quan trọng vì recall là metric chính của bài toán (mục 6.2).

### Cấu hình khuyến nghị

```python
# XGBoost — điểm khởi đầu
xgb.XGBClassifier(
    objective="binary:logistic",
    scale_pos_weight=N_neg / N_pos,   # ~ 3–4x với tỉ lệ fail+wd ~20–30%
    n_estimators=500, learning_rate=0.05,
    max_depth=4, min_child_weight=20,   # shallow để giảm overfit
    subsample=0.8, colsample_bytree=0.8,
    early_stopping_rounds=50,          # trên time-based validation
)
```

- **Mất cân bằng lớp**: `scale_pos_weight` ≈ $N_{neg}/N_{pos}$; tuyệt đối không dùng threshold 0.5 mặc định — chọn threshold từ Precision-Recall curve theo mục tiêu recall (mục 6.2).
- **Kiểm soát overfitting**: OULAD nhỏ–vừa → giữ cây nông (`max_depth` 3–6), `min_child_weight` cao, early stopping trên fold thời gian *sau* fold huấn luyện (không shuffle ngẫu nhiên).

### Giải thích bằng SHAP

- **SHAP (Shapley values — Vol.2 Ch.16)** là công cụ giải thích chuẩn của dự án cho boosting: dùng `TreeExplainer` (chính xác, nhanh cho tree).
  - **Toàn cục**: mean(|SHAP|) xếp hạng feature cho từng model×week — trả lời "nhóm feature nào quan trọng nhất ở tuần 3 so với tuần 7" (kỳ vọng: dominance dịch từ demographic/điểm quá trình ở tuần 3 sang click-activity/mẫu nộp bài ở tuần 7).
  - **Cục bộ**: cho một cảnh báo cụ thể, top-3 feature SHAP âm/dương đi kèm điểm risk — đây chính là cơ chế sinh câu "tuần 5, risk=0.74 vì giảm VLE activity + trệt 2 bài": $p = 0.74$, và $\phi_{\text{slope\_click}} = +0.35$, $\phi_{\text{late\_submissions}} = +0.28$ là hai đóng góp dương lớn nhất.

### Lưu ý quan trọng: calibration bắt buộc

Boosting **dễ over-confident**: vì loss tối ưu là likelihood từng bước, sigmoid output thường lệch về cực (xác suất dồn về gần 0 hoặc 1), làm hỏng chất lượng xác suất dù AUC tốt. Trong hệ thống mà điểm risk=0.74 được giảng viên đọc như "74% khả năng", sai lệch xác suất là **sai lệch niềm tin**, không phải lỗi kỹ thuật đơn thuần. Vì vậy:

- Bắt buộc áp dụng **isotonic regression hoặc Platt scaling** (CalibratedClassifierCV) fit trên fold validation tách thời gian (mục 6.3);
- Báo cáo ECE/Brier trước và sau calibration;
- Không được báo cáo điểm rủi ro thô của boosting cho người dùng khi chưa calibration.

### Công bằng và trách nhiệm (nối tiếp mục 6.5)

- Kiểm tra SHAP theo nhóm: nếu một feature proxy cho hoàn cảnh nhạy cảm (ví dụ: nhóm vùng/điều kiện khuyết tật trong OULAD) chiếm tỷ trọng SHAP bất thường → cân nhắc loại và đo lại trade-off recall.
- Boosting "học" bất công có sẵn trong dữ liệu lịch sử nhanh hơn logistic — fairness audit (equalized odds, TPR/FPR theo nhóm) phải chạy cho *mỗi* cấu hình model×week, không chỉ một lần.

---

## 5.4 Mô hình 3 — Time-Aware Model

Mô hình time-aware được triển khai theo **hai cấp độ** — cấp (b) chỉ được chọn khi đo lường được lợi ích đáng kể so với cấp (a):

### Cấp (a) — Cumulative weekly features + per-week model (mặc định)

- Với mỗi tuần dự báo $t \in \{3, 5, 7\}$, xây vector feature **cumulative đến hết tuần t**: click VME lũy kế theo nhóm tài nguyên, điểm số lũy kế, số/trị số trễ lũy kế, và các đặc trưng xu hướng (độ dốc hồi quy tuyến tính của click theo tuần — "slope activity", trung bình trượt 2 tuần).
- Huấn luyện **một mô hình riêng cho mỗi tuần** ($M^{(3)}, M^{(5)}, M^{(7)}$): mỗi mô hình nhìn đúng những gì có thể biết tại tuần đó, tự nhiên tránh leakage tương lai.
- Ưu điểm: đơn giản, tái dùng pipeline của 5.2/5.3, giải thích từng tuần độc lập; nhược điểm: không mô hình hóa *trình tự* sự kiện trong tuần.

### Cấp (b) — Sequence model nhẹ (chỉ nếu đủ dữ liệu và có lợi ích)

- Input: chuỗi activity hàng tuần $\mathbf{x}_{i,1}, \ldots, \mathbf{x}_{i,t}$ (mỗi bước là vector đặc trưng tuần đó — mean/std của click theo loại tài nguyên, sự kiện nộp bài). Kiến trúc nhẹ: **GRU 1–2 lớp (hidden 32–64)** hoặc **mini-attention/Transformer encoder** trên chuỗi ngắn $T \le 7$; tổng tham số giữ dưới ~100K.
- Rationale từ Architecture Selection Framework: RNN/attention sinh ra cho *temporal pattern processing* (Vol.1 Ch.6) — chỉ khi trình tự tuần thực sự mang thông tin vượt quá tổng lũy kế thì cấp (b) mới có chỗ đứng.
- Cẩn trọng overfitting: số sinh-viên×module hiệu dụng chỉ hàng chục nghìn → dropout cao (0.3–0.5), weight decay, early stopping trên fold thời gian, so sánh với per-week model cùng điều kiện.

### Tiêu chí thăng cấp (a)→(b)

Chỉ giữ cấp (b) nếu, trên CV theo thời gian, nó cải thiện **đồng thời**: (i) recall@k tại k = năng lực can thiệp thực tế (mục 6.2), và (ii) calibration (sau khi đã post-hoc calibrate), với chênh lệch vượt khoảng tin cậy bootstrap. Nếu chỉ tăng ROC-AUC mà không tăng recall@k hay calibration → **loại**, vì AUC không phản ánh giá trị vận hành của cảnh báo. Đây là biểu hiện cụ thể của nguyên tắc "chỉ thêm độ phức tạp khi đo lường được lợi ích" (mục 5.1) và tránh technical debt không đáng giá.

---

## 5.5 Xử lý mất cân bằng lớp (Class Imbalance)

Tỷ lệ sinh viên `fail`/`withdrawn` trong OULAD khoảng **20–30%** tùy module và cohort — mất cân bằng nhẹ–vừa nhưng có hệ quả lớn vì metric chính là recall của chính nhóm thiểu số này.

### Kỹ thuật áp dụng

| Kỹ thuật | Áp dụng ở đâu | Ghi chú |
|---|---|---|
| `class_weight="balanced"` | Logistic (5.2) | Trọng số $w_c = N/(2N_c)$ trong loss |
| `scale_pos_weight = N_neg/N_pos` | XGBoost/LightGBM (5.3) | Tương đương class weighting |
| Post-hoc threshold từ PR curve | **Tất cả** mô hình | Chọn $\tau$ đạt recall mục tiêu (ví dụ ≥ 0.70) hoặc điểm F2 tối ưu |
| SMOTE/oversampling | **Không dùng mặc định** | Chỉ thí nghiệm có kiểm chứng; dễ tạo mẫu giả lập gần ranh giới, làm hỏng calibration; nếu dùng phải calibrate lại trên fold sạch |

Không dùng undersampling lớp âm: dữ liệu OULAD vốn vừa phải, bỏ mẫu làm mất thông tin hành vi "an toàn" đa dạng.

### Metric theo mất cân bằng

- **PR-AUC (Average Precision) làm metric phụ**, thay cho ROC-AUC: với base rate ~25%, ROC-AUC bị thổi phồng bởi false positive rẻ giá; PR curve phản ánh đúng cái giá của precision khi quét top-k sinh viên.
- **Recall@k — metric chính theo góc độ vận hành**: mỗi tuần, giảng viên/academic advisor chỉ có thể can thiệp cho số lượng sinh viên hữu hạn (ví dụ k = 10–20% lớp hoặc số giờ cố định). Recall@k đo: *trong k sinh viên được cảnh báo cao nhất, bao nhiêu % nhóm rủi ro thực sự được phủ*. Đây là cách nhìn xếp hạng (learning-to-rank) thay vì phân loại nhị phân, khớp ràng buộc "thời gian can thiệp là tài nguyên khan hiếm" của hệ thống thật.

### Liên hệ ethics

Mất cân bằng + nhãn `withdrawn` OULAD không thuần túy học thuật (có thể chứa lý do cá nhân) → sai lệch của mô hình thiểu số chiếm thiệt hại trước tiên cho chính nhóm cần hỗ trợ. Vì vậy mọi thao tác xử lý imbalance phải được đánh giá lại bằng breakdown metric theo nhóm (mục 6.5) — tăng recall tổng thể mà làm giảm recall của nhóm yếu thế là *kết quả xấu*, không phải tốt.

---

## 5.6 Thiết kế thí nghiệm và theo dõi (Experiment Design & Tracking)

### Bố trí thí nghiệm

- **Lưới thí nghiệm đầy đủ (full factorial)**: `{model ∈ LR, XGB, LGBM, (seq)} × {week ∈ 3, 5, 7} × {threshold policy} × {hyperparams}`; seed cố định và lặp 3 seed để ước lượng phương sai.
- **Đánh giá theo thời gian, không ngẫu nhiên**: dùng module/semester khác làm fold validation (ví dụ: train trên 2013J+2013B, validate 2014J, test 2014B nếu đủ), mô phỏng triển khai thực tế trên cohort mới. Kiểm định chênh lệch bằng bootstrap CI trên metric theo sinh-viên.

### Theo dõi thí nghiệm (Experiment tracking)

Mọi cấu hình model × week được track đầy đủ bằng **MLflow** (hoặc tối thiểu file log JSON + git tag nếu hạ tầng hạn chế). Cho mỗi run, ghi:

1. **Tham số**: đầy đủ hyperparameter, seed, phiên bản impute/scale.
2. **Hash dữ liệu**: hash của dataset snapshot (OULAD version) + hash feature matrix — chống "kết quả đến từ dữ liệu khác mà không ai biết".
3. **Version code**: git commit hash của pipeline sinh feature và huấn luyện.
4. **Đầy đủ metric suite (mục 6)**: recall@k cho các k, recall/precision/F2 nhóm risk, PR-AUC, ROC-AUC (tham khảo), Brier score, ECE, reliability curve data, và fairness metrics theo nhóm (TPR/FPR gap, equalized odds deviation).
5. **Nghệ nhân explaining**: top-10 global SHAP, ví dụ local mẫu (như case "tuần 5, risk=0.74").

**Quy tắc vàng**: *thí nghiệm không track được coi như không xảy ra* — kết quả không thể tái lập thì không được đưa vào báo cáo cuối.

### Vì sao đây là kỹ năng hệ thống bắt buộc

Theo **MLOps Maturity Framework** (Vol.1 Ch.14) và nguyên tắc số 1 của Vol.2 ("Measure everything — cannot optimize what you cannot observe"), experiment tracking là bước đầu tiên để dự án leo thang maturity: từ *Ad-hoc* (chạy notebook rải rác) lên *Repeatable* (mọi run được version, log, tái lập được). Tracking là hạ tầng cho: so sánh baseline (5.2) với các cấu hình sau một cách khách quan; debug các kết quả "tự nhiên tốt" (thường là leakage tương lai — phát hiện nhờ hash dữ liệu + thời điểm tạo feature); và sau này là nền cho reproducibility khi hệ thống được cập nhật mô hình theo kỳ (mục 9).

### Checklist trách nhiệm cho mỗi run

Trước khi một cấu hình được coi là "hoàn thành": (i) không feature tương lai (audit danh sách feature theo tuần); (ii) calibration đạt ECE < 0.05 hoặc đã isotonic-corrected; (iii) fairness gap được báo cáo, không che giấu; (iv) giải thích local mẫu tạo được câu cảnh báo dạng hỗ trợ ("risk=0.74 vì A, B — đề xuất giảng viên kiểm tra"), tuyệt đối không có ngôn từ kết luận năng lực cá nhân ("sinh viên yếu", "không đủ năng lực").

---

## 6. Đánh giá Mô hình (Evaluation)

Đánh giá hệ thống cảnh báo sớm sinh viên có nguy cơ học kém không chỉ là vấn đề đo accuracy — mà là thiết kế một *evaluation protocol* đa chiều tôn trọng bối cảnh giáo dục, công bằng, và khả năng diễn giải của con người. Chương này xây dựng bộ metric và quy trình đánh giá tuân theo nguyên tắc: **hệ thống hỗ trợ giảng viên, không thay thế phán đoán con người**.

### 6.1. Metric hiệu năng theo nhóm risk (Risk-Group Recall)

**Metric chính: Recall của nhóm có nguy cơ (Sensitivity)**

Trong bối cảnh cảnh báo sớm, chi phí của False Negative (FN — bỏ sót sinh viên thực sự có nguy cơ) cao hơn nhiều so với False Positive (FP — cảnh báo nhầm). Một sinh viên bị bỏ sót có thể mất cơ hội can thiệp kịp thời; ngược lại, một cảnh báo nhầm chỉ tốn thời gian kiểm tra của giảng viên. Do đó, **recall là metric ưu tiên hàng đầu**:

```
Recall = TP / (TP + FN)
```

Trong đó:
- TP (True Positive): sinh viên có nguy cơ được phát hiện đúng
- FN (False Negative): sinh viên có nguy cơ bị bỏ sót

**Định nghĩa "nhóm có nguy cơ":** Sinh viên có kết quả cuối khóa là *Fail* hoặc *Withdrawn*. Trên OULAD, đây là các hàng có `final_result ∈ {Fail, Withdrawn}`. Recall đo tỉ lệ nhóm này được hệ thống phát hiện ở tuần 3, 5, hoặc 7.

**Metric phụ bắt buộc:**

1. **Precision:** Tỉ lệ cảnh báo chính xác trong tổng số cảnh báo
   ```
   Precision = TP / (TP + FP)
   ```

2. **PR-AUC (Precision-Recall Area Under Curve):** Tổng hợp precision-recall trên mọi ngưỡng; ổn định hơn ROC-AUC khi lớp mất cân bằng

3. **Recall@k:** Recall trong top-k sinh viên có xác suất cao nhất. Ví dụ, Recall@50 đo bao nhiêu sinh viên thực sự có nguy cơ nằm trong 50 cảnh báo hàng đầu mỗi tuần

4. **F2-score:** Trọng số recall gấp đôi precision:
   ```
   F2 = 5 × (Precision × Recall) / (4 × Precision + Recall)
   ```

**Chi phí dự báo (Prediction Budget):**

Để hệ thống khả thi trong thực tế, phải định lượng *alert budget* — số lượng cảnh báo mỗi tuần mỗi giảng viên có thể xử lý. Ví dụ:

- Một giảng viên có 120 sinh viên
- Thời gian kiểm tra một cảnh báo: ~15 phút (xem VLE log, gửi email, sắp xếp gặp)
- Alert budget khả thi: ~8 cảnh báo/tuần (2 giờ/tuần)

Báo cáo metric **Alerts Per Week Per Instructor (APW)** song song với recall/precision để thiết kế ngưỡng cảnh báo hợp lý. Trade-off điển hình:

| Ngưỡng | Recall | Precision | APW (120 SV) |
|--------|--------|-----------|--------------|
| 0.5    | 0.89   | 0.31      | 18.2         |
| 0.7    | 0.82   | 0.48      | 9.7          |
| 0.85   | 0.71   | 0.63      | 5.1          |

**Ví dụ minh họa (tuần 5):**

Sinh viên A có xác suất risk = 0.74 vì:
- Giảm 60% VLE activity so với tuần trước (từ 45 click → 18 click)
- Trễ 2 bài tập (submission delay > 48h so với deadline)
- Không tham gia forum discussion trong 10 ngày

→ Hệ thống đề xuất: *"Giảng viên kiểm tra, liên hệ sinh viên để hiểu tình huống"* — **KHÔNG tự động xử phạt, không gắn nhãn năng lực**.

### 6.2. Đánh giá Calibration (Brier, ECE, Reliability Diagram)

**Tại sao calibration quan trọng?**

Một mô hình đưa ra xác suất risk = 0.74 có nghĩa gì? Nếu mô hình được *calibrated tốt*, trong 100 sinh viên được dự báo 0.74, khoảng 74 người sẽ thực sự có nguy cơ. Calibration đảm bảo xác suất có ý nghĩa thực tế, giúp giảng viên diễn giải đúng và tin tưởng hệ thống.

**Brier Score:**

Đo sai số bình phương trung bình giữa xác suất dự đoán và kết quả thực tế:

```
Brier = (1/N) Σᵢ (pᵢ - yᵢ)²
```

Trong đó:
- pᵢ: xác suất dự đoán sinh viên i có nguy cơ
- yᵢ ∈ {0, 1}: kết quả thực tế
- Brier ∈ [0, 1]; càng thấp càng tốt (Brier = 0 là hoàn hảo)

**Expected Calibration Error (ECE):**

Chia xác suất dự đoán thành M bins (thường M=10), tính chênh lệch giữa xác suất trung bình và tỉ lệ thực tế trong mỗi bin:

```
ECE = Σₘ (nₘ/N) |acc(m) - conf(m)|
```

Trong đó:
- nₘ: số mẫu trong bin m
- acc(m): accuracy thực tế trong bin m
- conf(m): confidence trung bình trong bin m

**Reliability Diagram:**

Biểu đồ trực quan calibration:
- Trục x: xác suất dự đoán (chia thành bins)
- Trục y: tỉ lệ thực tế có nguy cơ
- Đường chéo y=x: calibration hoàn hảo
- Khoảng cách từ đường thực tế đến đường chéo: miscalibration

**Yêu cầu báo cáo:**

Báo cáo Brier, ECE, và reliability diagram cho **TỪNG cấu hình model × week**:

| Model              | Week | Brier  | ECE   | Recall | Precision |
|--------------------|------|--------|-------|--------|-----------|
| Logistic Reg       | 3    | 0.182  | 0.074 | 0.68   | 0.41      |
| Logistic Reg       | 5    | 0.156  | 0.051 | 0.79   | 0.52      |
| XGBoost            | 5    | 0.143  | 0.089 | 0.84   | 0.49      |
| LSTM (time-aware)  | 5    | 0.138  | 0.041 | 0.82   | 0.54      |

**Phương pháp hiệu chỉnh (Calibration Methods):**

Mô hình phức tạp (tree boosting, neural net) thường *overconfident* — dự đoán xác suất cực đoan (gần 0 hoặc 1) nhiều hơn cần thiết. Áp dụng calibration trên validation set:

1. **Platt Scaling:** Học logistic regression ánh xạ logit đầu ra → xác suất calibrated
   ```
   p_calibrated = σ(a × logit + b)
   ```

2. **Isotonic Regression:** Học hàm đơn điệu phi tham số ánh xạ p → p_calibrated

**Quy trình:**
- Chia tập validation riêng cho calibration (không dùng test set)
- Fit calibrator trên validation
- Áp dụng calibrator cho test set
- So sánh Brier/ECE trước và sau calibration

**Tiêu chí chọn model cuối:**

Ưu tiên model có:
1. Recall cao (≥0.75 ở tuần 5)
2. ECE thấp (<0.06) — xác suất đáng tin
3. Alert budget khả thi (≤10 APW)

Calibration tốt là điều kiện BẮT BUỘC để triển khai: điểm 0.74 phải có ý nghĩa xác suất thật, giảng viên mới diễn giải đúng và tin tưởng hệ thống.

### 6.3. Kiểm định Công bằng (Fairness Audit)

**Động lực:**

Hệ thống cảnh báo có thể tạo ra chênh lệch không công bằng giữa các nhóm sinh viên — ví dụ, cảnh báo quá nhiều sinh viên từ vùng IMD thấp hoặc bỏ sót sinh viên khuyết tật. **Fairness audit** là bước bắt buộc trước khi triển khai, nhằm phát hiện và giảm thiểu bias.

**Slicing metrics theo nhóm dân số (Demographic Slices):**

Trên OULAD, phân tích metric theo các nhóm:

1. **Gender:** Male / Female
2. **Region:** Region A-M (13 vùng địa lý UK)
3. **IMD Band:** 0-10%, 10-20%, ..., 90-100% (chỉ số thiệt thòi: Index of Multiple Deprivation)
4. **Disability:** Có / Không khai báo
5. **Age Band:** 0-35, 35-55, ≥55

**Fairness metrics:**

1. **Demographic Parity (Statistical Parity):**
   Tỉ lệ cảnh báo giữa các nhóm phải tương đồng:
   ```
   P(ŷ=1 | gender=Male) ≈ P(ŷ=1 | gender=Female)
   ```
   
   Đo bằng **Selection Rate Difference:**
   ```
   Δ_SR = |SR_groupA - SR_groupB|
   ```
   
   Trong đó SR = (TP + FP) / N_group

2. **Equalized Odds:**
   TPR (recall) và FPR phải bằng nhau giữa các nhóm:
   ```
   TPR_groupA ≈ TPR_groupB  (recall parity)
   FPR_groupA ≈ FPR_groupB  (FP rate parity)
   ```

3. **Recall Gap (Chênh lệch recall giữa các nhóm):**
   ```
   Δ_Recall = max|Recall_i - Recall_j| across all groups
   ```

**Yêu cầu báo cáo:**

Bảng slice metrics cho TỪNG nhóm, TỪNG week:

| Group          | N   | Base Rate | Recall | Precision | FPR  |
|----------------|-----|-----------|--------|-----------|------|
| Male           | 480 | 0.23      | 0.81   | 0.49      | 0.15 |
| Female         | 520 | 0.21      | 0.78   | 0.52      | 0.14 |
| IMD 0-10%      | 95  | 0.34      | 0.72   | 0.47      | 0.18 |
| IMD 90-100%    | 102 | 0.15      | 0.84   | 0.56      | 0.12 |
| Disability Yes | 78  | 0.29      | 0.69   | 0.43      | 0.19 |

**Phân tích chênh lệch:**

Ví dụ phát hiện:
- Recall cho nhóm Disability = 0.69, thấp hơn trung bình 0.79 → bỏ sót nhiều sinh viên khuyết tật hơn
- FPR cho nhóm IMD 0-10% = 0.18, cao hơn trung bình 0.14 → cảnh báo nhầm nhiều hơn ở nhóm thiệt thòi

**Giải thích bias sources:**

1. **Historical bias:** Data phản ánh bất công có sẵn (sinh viên IMD thấp thiếu hỗ trợ → dropout nhiều → model học pattern này)
2. **Measurement bias:** VLE activity không đo tương đương giữa nhóm (sinh viên khuyết tật dùng assistive tech → ít click hơn nhưng vẫn engaged)
3. **Aggregation bias:** Một model cho tất cả nhóm có thể không tối ưu cho từng nhóm

**Chiến lược giảm thiểu (Mitigation Strategies):**

1. **Per-group threshold (Post-processing):**
   Chọn ngưỡng riêng cho từng nhóm để cân bằng recall:
   ```
   τ_disability = 0.65  (thấp hơn để tăng recall)
   τ_other = 0.75
   ```

2. **Reweighting samples:** Gán trọng số cao hơn cho nhóm thiểu số trong loss function

3. **Fairness constraints:** Thêm ràng buộc vào optimization (ví dụ: maximize recall subject to Δ_Recall ≤ 0.05)

**Trade-off recall vs. parity:**

Cân bằng công bằng LUÔN có trade-off:
- Tăng recall cho nhóm A → có thể giảm recall tổng thể
- Enforce demographic parity → có thể giảm precision

**Ghi rõ lựa chọn trade-off:**

Ví dụ policy decision:
> "Chúng tôi chọn per-group threshold để đảm bảo recall ≥0.70 cho mọi nhóm, chấp nhận recall tổng thể giảm từ 0.82 → 0.79. Lý do: bỏ sót sinh viên nhóm thiểu số có chi phí xã hội cao hơn so với giảm một chút độ chính xác tổng thể."

### 6.4. So sánh Mô hình có Kiểm định Thống kê (Model Comparison Protocol)

**Nguyên tắc:**

So sánh 3 họ mô hình (logistic regression, tree boosting, time-aware) phải **rigorous** — dùng cùng data split, cùng metric suite, và kiểm định thống kê để tránh kết luận từ nhiễu random.

**Data splitting protocol:**

```
Train (60%): tuần 1-7, fit model parameters
Validation (20%): tuần 1-7, tune hyperparameters + calibration
Test (20%): tuần 1-7, báo cáo cuối cùng
```

**Quan trọng:** Split theo *student_id*, không shuffle random, để tránh data leakage (một sinh viên chỉ thuộc một split).

**Cross-validation cho ổn định:**

Vì số sinh viên hạn chế (~30k trên OULAD), dùng **5-fold stratified CV** (stratified by final_result) để ước lượng độ biến động metric:

```
For each fold f=1..5:
  Train on 4 folds, test on 1 fold
  Record Recall_f, Precision_f, Brier_f, ECE_f

Report: Mean ± Std
```

**Kiểm định thống kê:**

1. **Wilcoxon signed-rank test (paired, non-parametric):**
   So sánh hai model trên cùng folds:
   ```
   H₀: Recall_modelA = Recall_modelB
   H₁: Recall_modelA ≠ Recall_modelB
   p-value < 0.05 → reject H₀
   ```

2. **Bootstrap confidence interval:**
   Resample test set 1000 lần, tính metric mỗi lần, lấy percentile 2.5% và 97.5% làm 95% CI:
   ```
   Recall_XGBoost = 0.82 [0.79, 0.85] 95% CI
   Recall_Logistic = 0.79 [0.75, 0.82] 95% CI
   → CI không overlap → XGBoost tốt hơn có ý nghĩa thống kê
   ```

**Bảng tổng kết model comparison:**

| Model              | Week | Recall (±std) | Precision | Brier  | ECE   | Wilcoxon p |
|--------------------|------|---------------|-----------|--------|-------|------------|
| Logistic Reg       | 5    | 0.79 (±0.03)  | 0.52      | 0.156  | 0.051 | baseline   |
| XGBoost            | 5    | 0.82 (±0.03)  | 0.49      | 0.143  | 0.089 | p=0.032    |
| LSTM (time-aware)  | 5    | 0.82 (±0.04)  | 0.54      | 0.138  | 0.041 | p=0.041    |

**Giải thích:**
- XGBoost và LSTM đều có recall cao hơn Logistic Reg có ý nghĩa thống kê (p<0.05)
- LSTM có calibration tốt nhất (ECE=0.041), nhưng XGBoost và LSTM không khác biệt recall có ý nghĩa (p=0.18, not shown)

**Chọn model cuối:**

Dựa trên bằng chứng:
- LSTM chiến thắng vì: Recall cao (0.82), Precision cao nhất (0.54), Calibration tốt nhất (ECE=0.041)
- Trade-off: LSTM phức tạp hơn, cần nhiều compute và khó giải thích hơn Logistic Reg

**Quy trình báo cáo:**

1. Đưa ra bảng model × week × metric đầy đủ
2. Chạy kiểm định thống kê cho từng cặp model
3. Báo cáo confidence interval
4. Đưa ra khuyến nghị model cuối + lý do + trade-off

### 6.5. Quyết định Ngưỡng Cảnh báo (Threshold Policy)

**Nguyên tắc cốt lõi:**

Chuyển xác suất thành cảnh báo là **quyết định CHÍNH SÁCH, không phải kỹ thuật**. Không có ngưỡng "đúng" duy nhất — mỗi ngưỡng thể hiện một trade-off giữa recall (bỏ sót bao nhiêu sinh viên) và precision (gây bao nhiêu alert fatigue). Quyết định này phải do stakeholders (giảng viên, quản lý khoa, đội hỗ trợ sinh viên) đưa ra, được data scientist hỗ trợ bởi phân tích trade-off.

**Phương pháp chọn ngưỡng:**

1. **Target Recall Approach:**
   Chọn ngưỡng để đạt recall mục tiêu (ví dụ: recall ≥ 0.75)
   ```python
   threshold = np.percentile(probs[y_true==1], (1 - target_recall) * 100)
   ```

2. **Cost-Based Approach:**
   Định lượng chi phí FN và FP, chọn ngưỡng minimize tổng chi phí:
   ```
   Cost = C_FN × FN + C_FP × FP
   
   Ví dụ:
   C_FN = 100 (chi phí bỏ sót một sinh viên)
   C_FP = 10 (chi phí kiểm tra nhầm một cảnh báo)
   ```

3. **Alert Budget Approach:**
   Chọn ngưỡng để số cảnh báo/tuần khả thi:
   ```
   alerts_per_week = (số sinh viên) × (tỉ lệ cảnh báo)
   target_rate = alert_budget / số_sinh_viên
   threshold = percentile(probs, 100 - target_rate * 100)
   ```

4. **Fairness-Constrained Approach:**
   Chọn per-group threshold để cân bằng recall giữa nhóm (xem 6.3)

**Trade-off curves:**

Vẽ đường cong minh họa trade-off để stakeholders chọn:

```
Precision-Recall Curve:
- Mỗi điểm trên đường = một ngưỡng
- Stakeholder chọn điểm phù hợp với ưu tiên của họ

Recall vs. Alert Budget:
Ngưỡng  Recall  APW (120 SV)  Precision
0.50    0.89    18.2          0.31
0.60    0.86    13.7          0.38
0.70    0.82     9.7          0.48
0.80    0.76     6.4          0.59
0.85    0.71     5.1          0.63
```

**Ví dụ policy decision (documented):**

> **Threshold Policy for Module AAA**  
> - **Chosen threshold:** 0.70  
> - **Expected performance:** Recall=0.82, Precision=0.48, APW=9.7  
> - **Rationale:** Giảng viên module AAA có 120 sinh viên, có thể xử lý ~10 cảnh báo/tuần (2h/tuần). Ngưỡng 0.70 cân bằng giữa phát hiện phần lớn sinh viên có nguy cơ (82%) và alert budget khả thi.  
> - **Trade-off accepted:** Chấp nhận 18% sinh viên có nguy cơ bị bỏ sót để tránh alert fatigue (ở ngưỡng 0.50, recall cao hơn 7% nhưng APW tăng gấp đôi → không bền vững).  
> - **Per-group adjustment:** Nhóm Disability dùng ngưỡng 0.65 để đảm bảo recall ≥0.70.  
> - **Review period:** Đánh giá lại sau 4 tuần, điều chỉnh nếu APW thực tế khác dự kiến.

**Minh bạch với người dùng cuối:**

Giải thích ý nghĩa cảnh báo cho giảng viên:

> "Sinh viên A có xác suất risk 0.74 nghĩa là: trong 100 sinh viên có profile tương tự, khoảng 74 sinh viên sẽ gặp khó khăn. Đây là tín hiệu để bạn chủ động liên hệ, KHÔNG phải kết luận chắc chắn. Xác suất không bao giờ thay thế phán đoán của bạn về tình huống cụ thể của sinh viên."

**Chi phí FP vs. FN (Alert Fatigue vs. Miss Cost):**

| Scenario         | FN Cost                          | FP Cost                     | Policy Implication       |
|------------------|----------------------------------|-----------------------------|--------------------------|
| Module lớn (500 SV) | Cao (bỏ sót = mất cơ hội)        | Trung bình (nhiều cảnh báo) | Ngưỡng thấp hơn (0.65)   |
| Module nhỏ (50 SV)  | Cao                              | Thấp (ít cảnh báo)          | Ngưỡng thấp (0.60)       |
| Giảng viên kinh nghiệm | Trung bình (tự phát hiện một số) | Thấp (xử lý nhanh)          | Ngưỡng thấp (0.65)       |
| Giảng viên mới       | Cao (cần hỗ trợ)                | Cao (dễ overwhelm)          | Ngưỡng cao hơn (0.75)    |

**Quy trình threshold tuning:**

1. **Tuần 0:** Chạy pilot với ngưỡng mặc định 0.70
2. **Tuần 4:** Thu thập feedback giảng viên về APW, tỉ lệ cảnh báo chính xác
3. **Tuần 5:** Điều chỉnh ngưỡng dựa trên feedback (tăng nếu quá nhiều FP, giảm nếu bỏ sót)
4. **Tuần 8:** Đánh giá lại trên data thực tế, cập nhật policy document

**Tài liệu dự án bắt buộc:**

Mọi quyết định ngưỡng phải ghi thành văn bản:
- Ngưỡng cụ thể cho từng module/cohort
- Lý do chọn ngưỡng đó
- Trade-off đã cân nhắc (recall vs. precision vs. APW)
- Per-group adjustment (nếu có)
- Quy trình review và điều chỉnh

→ Minh bạch hóa quyết định chính sách, tách biệt rõ ràng với mô hình kỹ thuật.

---

## 7. Giải thích được (Explainability)

Trong hệ thống cảnh báo sớm sinh viên có nguy cơ học kém, khả năng giải thích không chỉ là yêu cầu kỹ thuật mà còn là yếu tố quyết định độ tin cậy và khả năng áp dụng thực tế. Một cảnh báo "đen hộp" không giải thích được sẽ khiến giảng viên không thể phân biệt giữa dữ liệu lỗi (Veracity issue) và nguy cơ thực sự, dẫn đến mất niềm tin vào hệ thống hoặc hành động không phù hợp.

### 7.1. Giải thích từng cảnh báo bằng SHAP (Per-Alert Explanations)

**Mục tiêu:** Với mỗi sinh viên được cảnh báo, hệ thống cần tự động sinh ra câu giải thích dạng tự nhiên, ví dụ: *"tuần 5, risk=0.74 vì giảm VLE activity + trễ 2 bài"*.

**Phương pháp SHAP (SHapley Additive exPlanations):**

SHAP dựa trên lý thuyết trò chơi hợp tác (Shapley values), phân bổ đóng góp của mỗi feature vào prediction theo nguyên tắc công bằng:

$$\phi_j = \sum_{S \subseteq F \setminus \{j\}} \frac{|S|!(|F|-|S|-1)!}{|F|!} [f_{S \cup \{j\}}(x_{S \cup \{j\}}) - f_S(x_S)]$$

Trong đó:
- $\phi_j$: giá trị SHAP của feature $j$
- $F$: tập tất cả features
- $S$: các tập con features không chứa $j$
- $f_S(x_S)$: prediction khi chỉ dùng features trong $S$

**Pipeline sinh giải thích:**

1. **Tính SHAP values cho mỗi sinh viên:** Sử dụng TreeExplainer (cho tree boosting) hoặc KernelExplainer (cho các mô hình khác). TreeExplainer có độ phức tạp $O(TLD^2)$ với $T$ là số cây, $L$ là số lá trung bình, $D$ là độ sâu.

2. **Xác định top contributing features:** Lấy 2-3 features có $|\phi_j|$ lớn nhất, cả positive (tăng risk) và negative (giảm risk).

3. **Template-based generation với rule-based mapping:**
   - `vle_activity_decrease` > 0.15 → "giảm VLE activity"
   - `late_submissions` ≥ 2 → "trễ {n} bài"
   - `assessment_score_drop` > 0.20 → "điểm giảm mạnh"
   - `forum_participation` < -0.10 → "giảm tương tác diễn đàn"

4. **Sinh câu tự nhiên:**
```python
def generate_explanation(student_id, week, risk_score, shap_values, features):
    """
    Sinh giải thích tự nhiên từ SHAP values
    """
    top_features = sorted(zip(features, shap_values), 
                         key=lambda x: abs(x[1]), reverse=True)[:3]
    
    reasons = []
    for feat_name, shap_val in top_features:
        if shap_val > 0.05:  # Ngưỡng đóng góp có ý nghĩa
            reasons.append(feature_to_vietnamese[feat_name](feat_name, shap_val))
    
    return f"tuần {week}, risk={risk_score:.2f} vì {' + '.join(reasons)}"
```

**Ví dụ cụ thể với OULAD:**
- Sinh viên SV_12345 ở tuần 5:
  - SHAP(`vle_activity_week5`) = +0.28 → "giảm 45% VLE clicks so với tuần 3-4"
  - SHAP(`late_submissions`) = +0.22 → "trễ 2/3 bài TMA"
  - SHAP(`assessment_score`) = +0.15 → "điểm TMA01 = 42/100"
  - **Output:** *"tuần 5, risk=0.74 vì giảm 45% VLE clicks + trễ 2 bài TMA + điểm TMA01 thấp (42)"*

**Lý do quan trọng ngang accuracy:**

Trong bối cảnh giáo dục, giải thích phục vụ ba mục đích:

1. **Trust calibration:** Giảng viên cần biết *tại sao* hệ thống cảnh báo để quyết định có nên hành động. Không có giải thích → không có hành động.

2. **Veracity validation:** Câu giải thích cho phép kiểm tra ngay: "trễ 2 bài" → giảng viên check database → nếu sai thì đây là lỗi dữ liệu, không phải risk thật.

3. **Actionable guidance:** Giải thích cụ thể (trễ bài, giảm VLE) gợi ý hành động cụ thể (nhắc nộp, kiểm tra tình trạng học tập), khác với cảnh báo mơ hồ "sinh viên có nguy cơ".

### 7.2. Giải thích toàn cục (Global Explainability)

**Mục tiêu:** Hiểu pattern chung của mô hình về features quan trọng, so sánh giữa các mô hình để phát hiện inconsistency hoặc leakage.

**So sánh Logistic Regression vs. Tree Boosting:**

**7.2.1. Logistic Regression - Coefficients:**

Logistic regression cung cấp giải thích global trực tiếp qua coefficients $\beta_j$:

$$P(y=1|x) = \sigma(\beta_0 + \sum_{j=1}^p \beta_j x_j)$$

Ví dụ với OULAD data sau standardization:
```
Feature                          Coefficient    Odds Ratio
vle_activity_ratio_week5         -1.45         0.23  (giảm 77% odds với mỗi SD tăng)
cumulative_late_submissions      +0.89         2.44  (tăng 144% odds với mỗi SD tăng)
assessment_score_avg             -1.12         0.33  (giảm 67% odds với mỗi SD tăng)
forum_posts_count                -0.34         0.71  (giảm 29% odds với mỗi SD tăng)
```

**Ưu điểm:** Đơn giản, interpretable, stable across samples.

**7.2.2. Tree Boosting - SHAP Summary:**

Với XGBoost/LightGBM, sử dụng SHAP summary plot và mean absolute SHAP values:

```python
import shap

# Tính SHAP values cho toàn bộ validation set
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_val)

# Global feature importance
feature_importance = np.abs(shap_values).mean(axis=0)
```

**7.2.3. Cross-Model Consistency Check:**

**Câu hỏi quan trọng:** Hai mô hình có kể cùng một câu chuyện về features quan trọng không?

**Phương pháp kiểm tra:**

1. **Rank correlation:** Tính Spearman correlation giữa ranking của logistic coefficients (absolute) và mean |SHAP| của boosting:
   $$\rho = 1 - \frac{6\sum d_i^2}{n(n^2-1)}$$
   Mong đợi $\rho > 0.7$ cho consistency mạnh.

2. **Top-k agreement:** Kiểm tra overlap trong top-5 features quan trọng nhất.

3. **Sign consistency:** Features quan trọng có cùng chiều tác động (positive/negative) không?

**Kịch bản phân tích:**

- **Consistent (Good):** Cả hai đều rank `late_submissions`, `vle_activity`, `assessment_score` trong top-3, cùng sign → models học signal thực.

- **Inconsistent (Red flag):** 
  - Boosting rank cao `student_id_hash` hoặc `registration_timestamp` → **data leakage nghi ngờ**
  - Logistic rank cao feature A, boosting rank cao feature B hoàn toàn khác → kiểm tra:
    - **Collinearity:** A và B có correlation cao không?
    - **Non-linearity:** Boosting bắt được interaction/non-linear pattern mà logistic bỏ lỡ?
    - **Noise fitting:** Boosting overfit features nhiễu?

**Ví dụ phát hiện leakage:**

```python
# Logistic top features
logistic_top = ['vle_activity', 'late_submissions', 'assessment_score']

# Boosting SHAP top features
boosting_top = ['final_exam_date_proximity', 'withdrawal_flag', 'assessment_score']

# 'withdrawal_flag' là future information → LEAKAGE!
# 'final_exam_date_proximity' không nên có mặt ở tuần 5 → temporal leak
```

→ **Hành động:** Loại bỏ features leak, retrain, recheck consistency.

### 7.3. Kiểm tra tính trung thực của giải thích (Explanation Faithfulness Check)

**Vấn đề:** SHAP có thể sinh giải thích mathematically correct nhưng không faithful với dữ liệu thực tế (do bug pipeline, data staleness, hoặc approximation error).

**Nguyên tắc Veracity tự động:** Lý do SHAP phải khớp với feature values thực tế của sinh viên trong database.

**Pipeline kiểm tra tự động:**

**7.3.1. Faithfulness Validation Rules:**

Định nghĩa rules để validate:

```python
def validate_explanation_faithfulness(student_id, week, explanation_dict, db_conn):
    """
    Kiểm tra giải thích có khớp với dữ liệu thực tế không
    
    Returns:
        - valid: bool
        - mismatches: List[dict] of discrepancies
    """
    mismatches = []
    
    # Rule 1: Late submissions count
    if 'late_submissions' in explanation_dict:
        stated_count = explanation_dict['late_submissions']['count']
        actual_count = db_conn.query(
            f"SELECT COUNT(*) FROM submissions WHERE student_id={student_id} "
            f"AND week <= {week} AND date_submitted > deadline"
        )
        if stated_count != actual_count:
            mismatches.append({
                'feature': 'late_submissions',
                'stated': stated_count,
                'actual': actual_count,
                'severity': 'high'
            })
    
    # Rule 2: VLE activity percentage
    if 'vle_activity_decrease' in explanation_dict:
        stated_pct = explanation_dict['vle_activity_decrease']['percentage']
        actual_pct = compute_vle_decrease(student_id, week, db_conn)
        if abs(stated_pct - actual_pct) > 5:  # Tolerance 5%
            mismatches.append({
                'feature': 'vle_activity_decrease',
                'stated': stated_pct,
                'actual': actual_pct,
                'severity': 'medium'
            })
    
    # Rule 3: Assessment score range check
    if 'assessment_score' in explanation_dict:
        stated_score = explanation_dict['assessment_score']['value']
        actual_score = db_conn.query(
            f"SELECT score FROM assessments WHERE student_id={student_id} "
            f"AND assessment_id='{explanation_dict['assessment_score']['id']}'"
        )
        if actual_score is None or abs(stated_score - actual_score) > 1:
            mismatches.append({
                'feature': 'assessment_score',
                'stated': stated_score,
                'actual': actual_score,
                'severity': 'high'
            })
    
    return len(mismatches) == 0, mismatches
```

**7.3.2. Automated Flagging System:**

Tích hợp vào pipeline cảnh báo:

```python
def generate_alert_with_validation(student_id, week, model, X, db_conn):
    """
    Sinh cảnh báo với kiểm tra faithfulness tự động
    """
    # Prediction
    risk_score = model.predict_proba(X)[0, 1]
    
    if risk_score > RISK_THRESHOLD:
        # Generate explanation
        shap_values = explainer.shap_values(X)
        explanation = parse_shap_to_explanation(shap_values, X)
        
        # Validate faithfulness
        is_valid, mismatches = validate_explanation_faithfulness(
            student_id, week, explanation, db_conn
        )
        
        alert = {
            'student_id': student_id,
            'week': week,
            'risk_score': risk_score,
            'explanation': explanation,
            'faithfulness_check': {
                'passed': is_valid,
                'mismatches': mismatches,
                'requires_review': not is_valid
            }
        }
        
        # Flag for manual review if faithfulness fails
        if not is_valid:
            alert['status'] = 'FLAGGED_FOR_REVIEW'
            alert['review_reason'] = 'Explanation-data mismatch detected'
            log_to_review_queue(alert)
        else:
            alert['status'] = 'VALIDATED'
        
        return alert
    
    return None
```

**7.3.3. Review Dashboard cho Data Quality:**

Cảnh báo bị flag được hiển thị trong dashboard để data engineer review:

```
┌─────────────────────────────────────────────────────────────┐
│ Flagged Alerts - Explanation Faithfulness Issues           │
├─────────────────────────────────────────────────────────────┤
│ SV_12345 | Week 5 | Risk 0.74                              │
│ ❌ Mismatch: Late submissions                               │
│    Explanation: "trễ 2 bài"                                 │
│    Database:    1 bài trễ thực tế                           │
│    → Possible cause: Submission data not updated           │
│                                                             │
│ SV_67890 | Week 7 | Risk 0.81                              │
│ ❌ Mismatch: Assessment score                               │
│    Explanation: "điểm TMA02 = 38"                           │
│    Database:    Score NULL (not recorded)                   │
│    → Possible cause: Assessment grading delayed            │
└─────────────────────────────────────────────────────────────┘
```

**7.3.4. Veracity as System Invariant:**

Coi faithfulness check như một **system invariant** trong ML Systems engineering:

- **Pre-deployment:** Unit tests kiểm tra explanation generator với known test cases
- **Runtime:** Automated validation trong production pipeline
- **Monitoring:** Track faithfulness pass rate như metric (target >95%)

**Metric definition:**
$$\text{Faithfulness Rate} = \frac{\text{# alerts với explanation khớp dữ liệu}}{\text{# alerts tổng}} \times 100\%$$

Nếu faithfulness rate giảm đột ngột → signal về data pipeline issue (data staleness, ETL bug, schema change).

**Tích hợp với Responsible AI:**

Faithfulness checking không chỉ là technical validation mà còn là **ethical requirement:**

- **Transparency:** Giảng viên có quyền biết cảnh báo dựa trên dữ liệu chính xác
- **Accountability:** Hệ thống phải tự kiểm tra và flag những trường hợp không chắc chắn
- **Non-maleficence:** Tránh hành động sai (ví dụ phạt sinh viên) dựa trên dữ liệu lỗi

**Ví dụ case study:**

Một trường đại học triển khai hệ thống cảnh báo không có faithfulness check. Cảnh báo một sinh viên "trễ 5 bài" nhưng thực tế sinh viên đã nộp đúng hạn, lỗi do bug trong ETL pipeline không sync dữ liệu submission. Giảng viên liên hệ sinh viên dựa trên thông tin sai → mất niềm tin → hệ thống bị abandon.

**Với faithfulness check:** Alert bị flag tự động, không gửi đến giảng viên, data team sửa bug, sinh viên không bị impact.

---

**Tóm tắt Section 7:**

Giải thích được trong hệ thống cảnh báo sinh viên nguy cơ không phải là "nice-to-have" mà là **core requirement** cho cả technical correctness và ethical deployment:

1. **Per-alert SHAP explanations** biến cảnh báo đen hộp thành hành động cụ thể ("trễ 2 bài" → nhắc nộp)
2. **Global explainability comparison** giữa models phát hiện leakage và inconsistency
3. **Faithfulness checking** đảm bảo Veracity, tự động flag data issues trước khi impact người dùng

Pipeline đầy đủ: Prediction → SHAP → Explanation generation → Faithfulness validation → Alert (hoặc flag for review). Metric theo dõi: faithfulness rate, explanation-action correlation, user trust score.

---

# 8. Triển khai Hệ thống (Deployment & Integration)

Phần này mô tả cách đưa mô hình cảnh báo sớm từ môi trường thí nghiệm (notebook, offline evaluation) sang một quy trình vận hành lặp lại hằng tuần trên dữ liệu OULAD. Nguyên tắc xuyên suốt: **hệ thống cảnh báo chỉ có giá trị nếu giảng viên kịp hành động** — mọi quyết định kiến trúc đều phục vụ vòng "dữ liệu → cảnh báo → can thiệp → phản hồi" này, chứ không phục vụ tối ưu kỹ thuật thuần túy.

---

## 8.1. Hình thái triển khai: Batch inference hàng tuần

### 8.1.1. Vì sao batch là lựa chọn đúng

Sử dụng **Deployment Paradigm Framework** (Machine Learning Systems, Vol.1, Ch.2): lựa chọn hình thái triển khai phải xuất phát từ ràng buộc vật lý và đặc tính nhu cầu (latency, throughput, băng thông, điện năng), không phải từ xu hướng công nghệ. Áp vào bài toán của chúng ta:

- **Nhịp tương tác của "người dùng" là tuần, không phải mili-giây.** Sinh viên tương tác với VLE theo tuần (`studentVle.csv` của OULAD tổng hợp số lần click theo ngày-sinh viên-môn học); điểm quá trình và thời điểm nộp bài cũng chốt theo deadline hàng tuần. Giá trị dự đoán chỉ thay đổi khi có dữ liệu tuần mới — không có yêu cầu real-time nào tồn tại trong hệ thống này.
- **"Người tiêu thụ" đầu ra là con người.** Giảng viên đọc danh sách cảnh báo và quyết định can thiệp (kiểm tra, nhắn tin, mời trao đổi). Một con người không xử lý 500 cảnh báo trong 50ms; họ đọc đầu tuần và hành động trong tuần. Việc rút ngắn latency inference từ 1 giờ xuống 1ms không cải thiện **thời gian tới can thiệp (time-to-intervention)** — chỉ thay đổi thời gian tới cảnh báo, mà cả hai đều đã nằm trong cùng một chu kỳ tuần.
- **Bài toán dự đoán tuần 3/5/7 vốn dĩ là chu kỳ** (periodic), không phải phản ứng sự kiện (event-driven).

Do đó, theo phân loại serving paradigm (Vol.1, Ch.13 — Online / Batch / Streaming inference), **batch inference cuối tuần** là hình thái đúng. Đây là một quyết định "công nghệ từ chối" (deliberate simplicity): từ chối xây dựng REST API, message queue, online feature store — những thành phần sẽ tăng entropy hệ thống (Vol.1, Ch.2: deployment không phải điểm kết thúc, mọi thành phần thêm vào đều cần bảo trì) mà không tăng giá trị cho người dùng.

### 8.1.2. Kiến trúc pipeline tuần

Quy trình gồm 4 bước, chạy tự động (cron / task scheduler) vào cuối tuần:

```
Bước 1 — CHỐT SNAPSHOT (Tối Chủ nhật, tuần w)
  ├── Trích xuất từ OULAD-format tables: studentInfo, studentVle (lọc date <= cuối tuần w),
  │   studentAssessment, assessments (deadline <= tuần w)
  ├── Sinh feature snapshot: điểm quá trình tích lũy, số lần nộp trễ,
  │   VLE activity tích lũy + trend (trung bình trượt 2 tuần), số tài nguyên truy cập...
  │   CHỈ dùng dữ liệu <= tuần w (không feature tương lai — nguyên tắc "không nhìn trộm")
  └── Ghi snapshot ra data store, hash SHA-256, đánh phiên bản (mục 3.6)

Bước 2 — INFERENCE (Tự động sau khi snapshot hợp lệ)
  ├── Nạp model card version khớp với feature schema (mục 8.3)
  ├── Chấm rủi ro: p(risk | x_w) cho mọi sinh viên đang học
  ├── Áp dụng calibration đã học trên hold-out (Platt / isotonic — mục 6.x)
  ├── Tính SHAP top-k lý do cho từng sinh viên
  └── Đo đạc + ghi log: phân phối điểm, tỷ lệ cảnh báo, PSI/feature drift

Bước 3 — SINH DANH SÁCH CẢNH BÁO (Sáng Thứ Hai)
  ├── Lọc theo ngưỡng theta đã chọn từ phase evaluation (tối ưu recall nhóm risk)
  ├── Gắn lý do SHAP + đề xuất hành động (mục 8.2)
  └── Xuất báo cáo (CSV / trang dashboard tĩnh) cho giảng viên

Bước 4 — CON NGƯỜI QUYẾT ĐỊNH (Thứ Hai → cuối tuần)
  └── Giảng viên đọc, xác minh, chọn hành động hỗ trợ.
      Toàn bộ quyết định "làm gì với sinh viên" thuộc về giảng viên.
```

Một chi tiết kỹ thuật quan trọng của Bước 2: **mô hình cần nhận diện chính xác "tuần thứ mấy của môn học"** đang chạy. OULAD ghi `module_presentation_length` khác nhau giữa các presentation (BBB-2013J dài 238 ngày, GGG-2014B dài 260 ngày, v.v.). Pipeline phải chuẩn hóa "tuần tuyệt đối" (từ `date` trong OULAD, tính từ `module_presentation_start`) sang "tuần tương đối" mà mô hình được huấn luyện (tuần 3/5/7 tính từ ngày bắt đầu presentation). Nếu bỏ qua bước này, feature `cumulative_vle_clicks_week5` của presentation dài sẽ bị so với phân phối của presentation ngắn — lỗi leakage-thời gian ngược.

### 8.1.3. Dung lượng và thời gian chạy (thực tế với OULAD)

OULAD có ~32.593 sinh viên-môn (studentInfo) trên 22 module-presentation; một presentation lớn như CCC-2014J có ~2.200 sinh viên. Toàn bộ feature engineering + inference cho một presentation một tuần: **vài trăm nghìn dòng dữ liệu, dưới 1 phút trên laptop thông thường**. Kết luận định lượng: không cần hạ tầng cloud, không cần GPU serving, không cần kỹ thuật batching/caching của Ch.13. Ràng buộc tính toán (constraint scorecard, Vol.1 Ch.2) cho phép hoá đơn phần cứng ≈ 0 — một lợi thế đáng ghi vào báo cáo vì nó làm hệ thống có thể được các trường/host sử dụng lại mà không cần ngân sách hạ tầng.

Lưu ý về tương lai: nếu mở rộng sang nhiều trường với hàng triệu sinh viên, batch vẫn đúng paradigm; chỉ cần tăng tính song song của Bước 2 (mỗi module-presentation là một phân vùng độc lập — embarrassingly parallel).

---

## 8.2. Thiết kế cảnh báo cho giảng viên (Alert Design)

### 8.2.1. Nguyên tắc thiết kế: cảnh báo hỗ trợ, không phán xét

Đây là ranh giới đạo đức cốt lõi của dự án, không phải chi tiết UI. Hệ thống xuất **trạng thái tình huống có thể can thiệp** ("sinh viên này có dấu hiệu cần hỗ trợ sớm"), **không** xuất **phán đoán năng lực cố hữu** ("sinh viên này yếu"). Sự khác biệt này rơi vào ba lớp cụ thể:

1. **Ngôn ngữ:** mô tả hành vi quan sát được + khả năng thống kê ("rủi ro không hoàn thành ở tuần 5 ước tính 0.74"), không dùng danh từ xếp loại con người ("học sinh yếu", "kém năng lực").
2. **Điểm rủi ro được trình bày là xác suất hiệu chỉnh (calibrated probability)**, kèm khoảng tin cậy/độ không chắc chắn — không phải "điểm số" kiểu thi đua. Với calibration tốt, 0.74 nghĩa là "trong 100 sinh viên có hồ sơ tương tự, ~74 người gặp khó khăn" — một thông tin hành động được, không phải bản án.
3. **Luôn có lý do kèm đề xuất hành động.** Một con số không lý do buộc giảng viên phải tự diễn giải — và khi con người diễn giải score thiếu ngữ cảnh, thiên kiến của họ (bao gồm bias về nhóm yếu thế) sẽ tự điền vào chỗ trống. SHAP top-k lý do chính là cơ chế "điền thông tin đúng vào chỗ trống đó."

### 8.2.2. Cấu trúc một bản cảnh báo

Mỗi dòng trong danh sách tuần gồm:

| Trường | Nội dung | Ví dụ |
|---|---|---|
| `student_pseudonym` | ID đã mã hóa (pseudonymized, mục 2.x) | `STU-7F3A2` |
| `presentation`, `week` | Ngữ cảnh | `BBB-2013J, tuần 5` |
| `risk_prob` | Xác suất hiệu chỉnh + băng không chắc chắn | `0.74 [0.62–0.83]` |
| `top_reasons_shap` | 3–5 feature đóng góp lớn nhất, **dịch sang ngôn ngữ quan sát** | `VLE activity giảm 63% trong 2 tuần (SHAP +0.21)`; `2 bài nộp trễ deadline (SHAP +0.18)`; `điểm quiz 2 thấp hơn quiz 1 (SHAP +0.11)` |
| `trend` | So sánh với tuần trước | `rủi ro tăng từ 0.41 → 0.74` |
| `suggested_actions` | Hành động đề xuất, giảng viên chọn | `Nhắn tin kiểm tra; mời trao đổi trong giờ; gợi ý phòng tự học` |
| `model_version`, `snapshot_hash` | Truy vết được (mục 8.4) | `rf-calib@v1.3` |

Ràng buộc cụ thể cho phần `top_reasons_shap`:

- **SHAP đọc theo hướng lớp "risk"**, giá trị dương = đẩy về rủi ro. Hiển thị giá trị SHAP thô cho người soát mã, và bản dịch ngôn ngữ tự nhiên cho giảng viên — hai bản cùng tồn tại trong report để kiểm chứng chéo.
- **Chỉ trình bày feature kiểu hành vi**, không trình bày feature kiểu đặc điểm cá nhân/dân tộc/khu vực. Nếu feature nhóm yếu thế (IMD band, region) nằm trong top lý do cho một sinh viên — đây là tín hiệu cần hệ thống xem lại, không phải thông tin gửi cho giảng viên (xử lý ở mục fairness, mục 7.x; liên kết Vol.1 Ch.15 Responsible Engineering: trách nhiệm là quyết định hệ thống, không phải mặc định).
- **Trend tuần trước** giúp phân biệt "rủi ro bền" và "rủi ro tăng vọt do một biến cố" — hai tình huống cần can thiệp khác nhau.

### 8.2.3. Ví dụ cảnh báo hoàn chỉnh (tuần 5)

```
[STU-7F3A2] · BBB-2013J · Tuần 5 · rủi ro không hoàn thành: 0.74 (khoảng 62–83%)
So với tuần 3: rủi ro đã tăng từ 0.41.

Dấu hiệu chính:
  • Hoạt động VLE giảm 63% trong 2 tuần gần nhất  (+0.21)
  • 2 bài tập nộp sau deadline (trễ 3 và 5 ngày)    (+0.18)
  • Điểm quiz 2 thấp hơn quiz 1 đáng kể              (+0.11)

Hành động đề xuất (giảng viên quyết định):
  → Nhắn tin ngắn hỏi thăm tình hình, không nêu "rủi ro rớt môn"
  → Đề xuất giờ trao đổi 1-1 trong tuần này
  → Cung cấp danh mục tài liệu ôn tập tự học

Ghi chú hệ thống: đây là cảnh báo hỗ trợ sớm dựa trên mô hình thống kê,
không phải kết luận về năng lực. Lịch sử mô hình: precision@top-10% = 0.68,
recall nhóm risk = 0.81, brier = 0.09 (tầng validation 2025J).
```

Chú ý: đề xuất hành động **không bao giờ tự động hóa hình phạt** — không trừ điểm, không khóa tài nguyên, không gửi thư "cảnh báo sa thải" tự động. Cũng không gửi thẳng cho sinh viên: nội dung cảnh báo đến từ giảng viên, người có thể đã biết lý do thực (ốm, gia đình có chuyện) và chọn cách tiếp cận phù hợp.

### 8.2.4. Kiểm soát khối lượng cảnh báo (alert fatigue)

Số lượng cảnh báo mỗi tuần cần được giới hạn để giảng viên thực sự đọc. Ba cơ chế:

- **Ngưỡng theta đã chọn theo trade-off precision-recall** từ phase evaluation (mục 6.x): theta sao cho tổng cảnh báo ≈ 10–15% số sinh viên của presentation — đủ phủ phần lớn nhóm risk (recall mục tiêu ≥ 0.8) mà không tràn ngập.
- **Cảnh báo tăng mới được ưu tiên** (sinh viên lần đầu vượt ngưỡng hoặc nhảy vọt ≥ 0.15) hơn cảnh báo lặp lại từ tuần trước, có gắn nhãn "đã cảnh báo ở tuần 3, chưa ghi nhận hành động".
- **Feedback loop để đo chất lượng cảnh báo** (mục 8.3): giảng viên đánh dấu từng dòng (hành động đã làm / sinh viên vẫn ổn / lý do không thuyết phục). Đây vừa là dữ liệu đánh giá precision thực tế trong vận hành, vừa là cơ sở tinh chỉnh ngưỡng — nhưng phải xử lý như dữ liệu đánh giá, **không** đưa thẳng vào nhãn huấn luyện (xem feedback loop bias, mục 8.3.2).

---

## 8.3. Thiết kế cho tình huống thất bại (Design for Failure)

Nguyên tắc tổng (Vol.1, Ch.3, ML Lifecycle): **mô hình đúng khi dữ liệu giống dữ liệu huấn luyện; ngoài vùng đó, nhiệm vụ của hệ thống là từ chối lịch sự và báo rõ, không phải dự đoán mù.** Trong serving thời gian thực, mỗi bước trên đều có thể chuyển thành giá trị mặc định `NaN`, được feature engine xử lý như missing, và mô hình cho ra một xác suất mà người dùng vẫn coi là kết luận.

Chủ động thiết kế trước bốn kịch bản:

### 8.3.1. Kịch bản A: sinh viên không tương tác VLE — phải phân biệt "missing thật" và "impute không có thông tin"

Với OULAD: một sinh viên mới đăng ký môn, chưa từng click vào VLE tới tuần 3. Có khả năng: (1) sinh viên thật sự không tương tác, (2) sinh viên truy cập qua kênh khác (đã download tài liệu lần đầu rồi học offline) — OULAD không ghi nhận, hoặc (3) lỗi trích xuất. Trong mọi trường hợp, số click = 0.

Pipeline xử lý như sau:

- Sinh viên có `sum_click = 0` từ đầu môn → gắn flag `no_interaction = true`, **không** coi như dữ liệu hỏng để impute bằng trung vị cohort (0 click không giống 50 click về mặt thông tin — impute về trung vị chính là bóp méo phân phối).
- Mô hình sinh ra xác suất rủi ro rất cao từ feature này (vốn đúng về mặt dữ liệu lịch sử: không tương tác ở tuần 3 là dự báo mạnh nhất của withdrawal trong OULAD). Cảnh báo cho sinh viên này mang nhãn riêng: **"chưa có dữ liệu hoạt động"** — hành động đề xuất là kiểm tra trực tiếp có thật sự "vắng mặt" không (đăng ký sai? có trở ngại kỹ thuật? đã học ngoài VLE?), không phải xử lý như sinh viên đã xác nhận là "bỏ học".
- Feature `cumulative_*` chỉ được coi là "missing thật" khi không thể tính được do thiếu bản ghi cha (không có bản ghi đăng ký), và khi đó pipeline **thả sinh viên đó khỏi batch với lý do ghi rõ**, không impute 0.

Nguyên tắc engineering: mỗi trường hợp missing cần được phân loại *nguyên nhân* (chưa có dữ liệu / dữ liệu thật bằng 0 / lỗi trích xuất), và mỗi nguyên nhân đi một đường xử lý riêng. Trung bình mọi thứ qua một `fillna` là "silent failure" — sai sót không bao giờ báo động cho tới khi giảng viên mất niềm tin với hệ thống.

### 8.3.2. Kịch bản B: cohort/presentation mới, không có lịch sử

Mô hình huấn luyện trên 2013J, giờ chạy trên presentation 2014B (mới, chưa có nhãn). Không sao — đây chính là cơ chế hoạt động bình thường của bài toán. Nhưng cần phân biệt hai trường hợp:

- **Presentation của module đã từng học (`code_module` từng xuất hiện trong train):** OK, nhưng Bước 2 phải chạy kiểm tra phân phối đầu vào (PSI — Population Stability Index — trên từng feature chính, so với phân phối hold-out):

  ```
  PSI = Σ_i (p_new,i − p_ref,i) · ln(p_new,i / p_ref,i)
  PSI < 0.1   → phân phối ổn định, chấm điểm bình thường
  0.1 ≤ PSI < 0.25 → cảnh báo nội bộ (ghi log), vẫn chấm, gắn nhãn "cần kiểm tra"
  PSI ≥ 0.25  → từ chối chấm điểm tự động cho feature nghiêm trọng đó,
                gửi báo cáo kỹ thuật, chờ con người duyệt
  ```

  Cùng cơ chế đo **drift điểm số đầu ra**: phân phối risk_prob của tuần này lệch mạnh so với tuần trước (ví dụ tỷ lệ trên ngưỡng tăng vọt từ 12% → 45%) cũng là tín hiệu dừng pipeline để soi (dữ liệu có thể đã sai — ví dụ một bản ghi VLE bị nhân đôi).

- **Module hoàn toàn mới (`code_module` chưa từng có trong train):** **từ chối chấm điểm.** Feature của module mới (mật độ assessment, cấu trúc VLE, mật độ click điển hình) nằm ngoài vùng huấn luyện; cho ra score sẽ là suy đoán trống rỗng được trình bày với độ tin cậy giả. Hệ thống xuất thông điệp: *"Module XYZ chưa nằm trong phạm vi mô hình. Cần thu thập ít nhất một presentation lịch sử trước khi đưa vào phạm vi."* Đây là ranh giới chống suy diễn sai (đặc biệt nguy hiểm vì ngữ cảnh giáo dục và hậu quả xã hội của cảnh báo sai — Vol.1 Ch.15). Thêm nữa: đã có tín hiệu trong OULAD là các module có nền tảng khác nhau (SSS chủ yếu tài liệu đọc vs BBB có video + hội thảo), feature `sum_click` không chuyển đổi trực tiếp giữa các module.

### 8.3.3. Kịch bản C: feature schema thay đổi

Model cũ được huấn luyện với feature `vle_clicks_cum` — một lần refactor tên thành `cumulative_clicks` — inference sẽ không báo lỗi, chỉ nhận feature khác và cho kết quả sai. Cơ chế phòng: mọi snapshot có **feature schema hash**; Bước 2 so khớp hash với model card trước khi inference. Khớp → chạy; không khớp → dừng, báo cáo. Đây là minh họa cụ thể cho "pipeline debt" (Vol.1, Ch.14, MLOps): lỗi ML thường không nằm ở thuật toán mà ở hệ thống dây chuyền quanh thuật toán.

### 8.3.4. Kịch bản D: feedback loop và "self-fulfilling prophecy"

Cảnh báo → giảng viên can thiệp → sinh viên cải thiện → nhãn "không rớt" — khiến mô hình sau học rằng nhóm đó an toàn và giảm độ nhạy của chính nó. Đây không phải lỗi kỹ thuật mà là đặc tính của hệ thống can thiệp. Hai biện pháp giảm tác động:

1. **Không đưa dữ liệu post-cảnh báo vào huấn luyện lại** mà không xử lý bias can thiệp. Với OULAD nguyên gốc (dữ liệu quá khứ, không có can thiệp từ hệ thống) không gặp vấn đề; nhưng khi mở rộng sang dữ liệu thật của trường thì bắt buộc phải mô tả rõ.
2. **Đo lường hiệu quả can thiệp bằng so sánh được kiểm soát** (một nhóm sinh viên tương đồng được hỗ trợ qua cảnh báo, so với nhóm không), không chỉ đo "tỷ lệ rớt giảm" (mà có thể giảm do yếu tố ngoài hệ thống).

### 8.3.5. Bảng tổng hợp hành vi khi thất bại

| Tình huống | Phát hiện bằng | Hành động pipeline | Thông điệp cho giảng viên |
|---|---|---|---|
| Sinh viên 0 VLE | `sum_click = 0` từ đầu | Chấm, gắn flag `no_interaction` | "Chưa có dữ liệu hoạt động — kiểm tra trực tiếp" |
| Presentation mới (module cũ) | PSI từng feature | Chấm kèm nhãn drift | "Cảnh báo có độ tin cậy thấp hơn bình thường" |
| Module mới | `code_module` ngoài train | **Dừng chấm** | "Module chưa thuộc phạm vi mô hình" |
| Schema lệch | Feature schema hash | **Dừng pipeline** | (Thông báo kỹ thuật, không ảnh hưởng người dùng) |
| Drift score đầu ra | Phân phối risk_prob tuần này vs trước | Chấm, gửi cảnh báo nội bộ, đánh dấu "pending review" | "Tuần này có dấu hiệu bất thường về dữ liệu, khuyến nghị kiểm tra trước khi hành động" |

Nguyên tắc xuyên suốt: mọi trạng thái "không chắc" đều được **hiện rõ trên đầu ra** — không bao giờ để giảng viên tưởng đó là kết quả bình thường.

---

## 8.4. Pipeline mini-MLOps và tái lập kết quả (Reproducibility)

Mục tiêu: ai cũng có thể, từ một lệnh, tái tạo được toàn bộ kết quả từ dữ liệu thô OULAD tới bảng đánh giá và danh sách cảnh báo tuần — trên máy của họ, cho ra **cùng con số**. Đây là điểm cộng nổi bật của dự án nếu so với các đồ án chỉ giao một notebook: nó chứng minh người làm hiểu rằng ML hệ thống là một **dây chuyền**, không phải một mô hình (Vol.1, Ch.3 systems thinking; Ch.14 MLOps: version control, experiment tracking, reproducibility là hạ tầng phát triển cốt lõi).

### 8.4.1. Cấu trúc mã nguồn đề xuất

```
early-warning/
├── data/
│   ├── raw/                  # OULAD gốc (anonymized.csv), không sửa tay bao giờ
│   ├── snapshots/            # Snapshot tuần, đánh version, hash SHA-256
│   └── registry/             # Data version metadata (mục 3.6)
├── src/
│   ├── features/             # Feature builder: week 3/5/7, cumulative, trend
│   ├── models/               # Logistic / gradient boosting / time-aware
│   ├── calibrate/            # Platt / isotonic trên hold-out
│   ├── fairness/             # Phân tích theo nhóm (mục 7.x)
│   ├── explain/              # SHAP per-student
│   └── pipeline/             # Đóng gói: weekly_batch.py, run_experiments.py
├── configs/                  # YAML: hyperparams, ngưỡng theta, tuần dự đoán
├── tests/                    # Kiểm thử tính toàn vẹn của feature snapshot
├── reports/                  # Bảng đánh giá, danh sách cảnh báo sinh tự động
└── Makefile / justfile       # Mặt tiền lệnh: `make all`, `make report`, ...
```

### 8.4.2. Kiểm thử pipeline (pipeline test cho feature snapshot)

Kiểm thử tự động chạy trước Bước 2 mỗi tuần, dựa trên **bất biến về dữ liệu** (invariants) — các tính chất bắt buộc đúng của OULAD:

1. **Không leakage:** với mọi feature ở tuần w, `max(nguồn_dữ_liệu.date) <= cuối_tuần_w`. Kiểm thử chọn ngẫu nhiên N sinh viên, truy ngược feature về nguồn, xác nhận.
2. **Khóa tham gia (join keys) không nhân bản:** số sinh viên sau join các bảng bằng số sinh viên đăng ký (không trùng lặp bản ghi). Join OULAD sai (studentVle có thể nhiều dòng mỗi sinh viên-ngày) là lỗi phổ biến làm feature tích lũy bị nhân đôi.
3. **Phạm vi hợp lệ:** `0 <= điểm <= 100`, `date` nằm trong khoảng presentation, `week_w ∈ {3, 5, 7}`.
4. **Phân phối:** feature tích lũy không có giá trị bất khả thi (ví dụ `vle_clicks_cum` tăng vọt > 1000 click/tuần — khả năng lỗi trích xuất).
5. **Tỷ lệ missing** từng feature dưới ngưỡng cấu hình (nếu vượt: dừng, báo cáo).

Cùng một bộ kiểm thử được chạy trong CI (GitHub Actions hoặc tương đương) khi phát triển và trong production trước mỗi batch — một bộ test, hai ngữ cảnh. Tham chiếu Vol.1 Ch.14 (development infrastructure): hạ tầng kiểm thử là cấu phần cơ bản của MLOps, không phải phần trang trí cuối dự án.

### 8.4.3. Experiment tracking (liên kết mục 5.6)

Mỗi lần huấn luyện ghi lại một bản ghi (dùng MLflow hoặc cấu trúc thư mục log đơn giản có thứ tự — bản chất giống nhau, mức phức tạp tùy quy mô):

```yaml
run_id: 2026-10-02_1531
git_commit: a1b2c3d
data_version: snapshot_w5_2025J_sha256:9f8e...
model_type: gradient_boosting
hyperparams: {n_estimators: 400, max_depth: 5, learning_rate: 0.05}
feature_set: v3 (thêm trend_2week)
calibration: isotonic (fit trên hold-out 2025J)
metrics:
  recall_risk_group: 0.83
  precision_at_top10pct: 0.68
  brier: 0.088
  fair_odds_ratio_max: 1.22   # tỷ lệ odds cao nhất giữa các nhóm (mục 7.x)
notes: "thêm feature trend 2 tuần; recall +2 điểm, briel giảm nhẹ"
```

Ràng buộc bắt buộc: **mọi con số trong báo cáo cuối phải truy vết được về một `run_id`** — nếu một bảng trong báo cáo không khớp run nào, bảng đó bị coi là chưa được kiểm chứng. `git_commit` + `data_version` + `configs/` là ba thành phần đủ để tái tạo một run (với seed cố định).

### 8.4.4. Tái tạo từ đầu bằng một lệnh

Mặt tiền duy nhất:

```
make all
```

Chuỗi thực hiện:

1. **`data verify`** — kiểm tra file OULAD gốc có hash khớp bản đăng ký.
2. **`features build`** — sinh snapshot tuần 3/5/7 từ dữ liệu thô, chạy kiểm thử bất biến, lưu hash.
3. **`train all`** — huấn luyện lần lượt logistic / boosting / time-aware trên train, học calibration trên hold-out.
4. **`evaluate`** — bảng so sánh: recall nhóm risk, precision@k, Brier, ECE, các chỉ số fairness theo nhóm; xuất report tự động.
5. **`demo weekly-batch`** — chạy batch inference tuần 5 trên presentation hold-out, sinh danh sách cảnh báo (như ví dụ mục 8.2.3) kèm SHAP.

Mọi bước dùng seed cố định (config `random_seed: 42`), môi trường khóa phiên bản (`requirements.lock` / `environment.lock.yml`), và dữ liệu tham chiếu qua hash. Kết quả kỳ vọng: hai sinh viên chạy `make all` trên hai máy khác nhau có cùng `recall_risk_group` đến chữ số thập phân thứ ba.

Ba mức tái lập cần phân biệt rõ trong báo cáo (thang chuẩn của reproducibility):

- **Mức 1 — tái lập kết quả báo cáo:** cùng dữ liệu, cùng mã, cùng môi trường → cùng con số. `make all` đảm bảo mức này. Mức tối thiểu bắt buộc.
- **Mức 2 — tái lập thí nghiệm:** đổi seed, đổi split, kết quả dao động trong khoảng tin cậy đã báo cáo. Chạy k-fold lặp (repeated k-fold) để đo và báo cáo độ dao động này — chống ảo tưởng về chênh lệch 1–2 điểm giữa các mô hình.
- **Mức 3 — tái lập trên dữ liệu mới (presentation chưa thấy):** kết quả nằm trong khoảng dự báo của PSI/đánh giá out-of-cohort. Đây là mức khó nhất và chính là bằng chứng cho khẳng định "hệ thống có thể triển khai thật".

### 8.4.5. Vị trí của MLOps mini trong dự án

Dự án này không cần nền tảng MLOps công nghiệp (Kubeflow, Airflow cluster, feature store tập trung) — sức nặng vận hành không tương xứng với bài toán. Nhưng phiên bản mini ở trên bao hàm đủ ba trụ cột khái niệm của Ch.14 Vol.1: **version control (git + data hash), experiment tracking (log run có cấu trúc), reproducibility (make all + seed + lock)**. Cách trình bày hiệu quả nhất trong báo cáo: chọn một tình huống cụ thể — "tuần 5, presentation BBB-2014J, từ dữ liệu thô tới danh sách 14 cảnh báo, trong 1 lệnh, tái lập được trên máy khác" — và chứng minh bằng demo 5 phút, thay vì liệt kê công cụ đã cài. Trong báo cáo viết, kèm bảng traceability: mỗi hình/bảng đánh số trỏ về `run_id` tương ứng.

---

## Tóm tắt Phần 8

- **Hình thái:** batch inference hàng tuần, đúng theo Deployment Paradigm Framework và đặc tính nhu cầu của bài toán; không xây online serving.
- **Cảnh báo:** xác suất hiệu chỉnh + lý do SHAP + đề xuất hành động; ngôn ngữ hỗ trợ, không phán đoán năng lực; giới hạn khối lượng chống alert fatigue; có feedback loop từ giảng viên.
- **Thất bại:** phân loại nguyên nhân missing (0 click ≠ impute về trung vị), từ chối chấm module ngoài phạm vi thay vì dự đoán mù, kiểm tra PSI/schema hash mỗi tuần, và nhận thức rõ feedback loop can thiệp.
- **Tái lập:** một lệnh `make all` tái tạo từ OULAD thô tới báo cáo; kiểm thử bất biến chống leakage; mọi con số truy vết về run_id. Đây là điểm cộng hệ thống của dự án.

Ở giao diện giữa mô hình thống kê và con người, mọi thiết kế trên đều phục vụ một mục tiêu duy nhất: giảng viên nhận được thông tin đúng, đúng lúc, đúng ngôn ngữ — và quyết định cuối cùng, mang tính giáo dục và đạo đức, vẫn nằm trong tay con người.

---

# 9. Giám sát và Bảo trì (Monitoring & Maintenance)

Triết lý nền tảng của mục này xuất phát từ nguyên lý **system entropy** (Vol. 1, Ch. 2): triển khai không phải là điểm kết thúc mà là điểm bắt đầu của quá trình suy giảm. Một mô hình dự đoán rủi ro học tập đạt recall cao trên dữ liệu OULAD hôm nay sẽ **chắc chắn** giảm chất lượng theo thời gian, vì thế giới mà mô hình quan sát — hành vi sinh viên, cấu trúc môn học, nền tảng VLE — liên tục thay đổi trong khi trọng số mô hình đứng yên. Giám sát và bảo trì vì vậy không phải "công việc phụ sau khi ship" mà là một giai đoạn chính thức của vòng đời ML (Vol. 1, Ch. 3: Monitoring/Maintenance là bước 6 của ML Lifecycle), với ngân sách kỹ thuật, con người và quy trình riêng.

Điểm đặc thù của bài toán early-warning sinh viên, khiến nó khác biệt với các hệ thống ML thông thường:

1. **Nhãn trễ 3–4 tháng** (kết quả cuối kỳ của presentation OULAD chỉ chốt sau khi module kết thúc) — không thể đo AUC/recall thật ngay khi đang chạy.
2. **Hệ thống tự thay đổi thế giới mà nó đo lường** — cảnh báo dẫn đến can thiệp, can thiệp thay đổi kết quả, kết quả thay đổi dữ liệu retrain. Đây là feedback loop đặc trưng được Vol. 1 (Ch. 14) liệt kê là một dạng technical debt riêng của ML: *feedback loops*.
3. **Rủi ro khi vận hành sai là rủi ro con người** — một hệ thống cảnh báo trượt recall cao nhưng calibration kém sẽ khiến giảng viên bỏ qua cảnh báo (alarm fatigue) hoặc can thiệp sai đối tượng. Nguyên tắc xuyên suốt: output là **cảnh báo hỗ trợ, không gắn nhãn năng lực cá nhân**.

---

## 9.1. Giám sát drift (Monitoring & Drift Detection)

### 9.1.1. Tính chất entropy: tại sao chất lượng giảm dần

Phân phối dữ liệu và quan hệ đầu vào–đầu ra của hệ thống early-warning thay đổi qua từng cohort vì ba nguồn entropy riêng biệt, cần được tách bạch vì mỗi nguồn đòi hỏi phản ứng khác nhau:

| Nguồn entropy | Biểu hiện cụ thể trong ngữ cảnh OULAD/VLE | Loại drift (Vol. 2, Ch. 14) |
|---|---|---|
| **Hành vi sinh viên thay đổi** | Thói quen học online dịch chuyển (ví dụ sau đại dịch, tương tác VLE tập trung nhiều hơn vào video; sinh viên dùng điện thoại thay desktop làm thay đổi chuỗi click) | Covariate shift: P(x) thay đổi |
| **Cấu trúc môn học thay đổi** | Giảng viên đổi số lượng TMA/EMA, đổi deadline, module BBB đổi số tín chỉ → hệ số phạt "trễ nộp" mang ý nghĩa khác | Concept drift: P(y\|x) thay đổi |
| **Nền tảng VLE thay đổi** | VLE nâng cấp làm thay đổi cách ghi log (event name đổi, click-stream bị gộp/bẻ), làm feature `num_clicks` hoặc `sum_duration` dịch phân phối **giả** — model không tệ đi, dữ liệu vào đã đổi đơn vị | Drift đo lường (measurement drift) — nguy hiểm nhất vì ngụy trang thành concept drift |

Điểm mấu chốt của Robust AI (Vol. 2, Ch. 14): cần phân biệt **covariate shift** (P(x) đổi), **prior shift** (P(y) đổi — ví dụ học kỳ có tỷ lệ rớt môn tăng vì đổi chính sách đầu vào) và **concept drift** (P(y|x) đổi — cùng hành vi nhưng ý nghĩa dự báo khác). Với nhãn trễ, ta không đo được trực tiếp P(y|x); chiến lược thực dụng là giám sát P(x) và P(score) như **proxy** cho P(y|x).

### 9.1.2. Giám sát phân phối feature theo tuần bằng KS-test và KL divergence

Vì hệ thống dự đoán tại tuần 3/5/7, pipeline giám sát phải chạy **theo nhịp tuần và theo checkpoint-week** (giám sát cohort hiện tại tại tuần 3 so với cohort train tại tuần 3 — không được gộp các mốc tuần với nhau, vì phân phối `avg_clicks_week` tự nhiên khác nhau giữa tuần 3 và tuần 7).

**Thiết lập chuẩn:** chọn cohort tham chiếu (reference) = các presentation trong tập train (ví dụ các module-presentation 2013B, 2013J nếu train trên đó, hoặc một window trượt 4 presentation gần nhất sau này). Cohort hiện tại (current) = presentation đang diễn ra. Với mỗi feature x_j và mỗi checkpoint-week w ∈ {3, 5, 7}:

**1. Kolmogorov–Smirnov two-sample test** — cho feature số (clicks, duration, điểm quá trình, số ngày trễ):

D_KS = sup_x | F_ref(x; w) − F_cur(x; w) |

- Thuộc tính hữu ích: D_KS ∈ [0, 1] dễ đọc thành dashboard, không giả định dạng phân phối, nhạy với dịch chuyển median và thay đổi shape.
- Ngưỡng đề xuất cụ thể: cảnh báo (warning) khi D_KS > 0.1, nghiêm trọng (critical) khi D_KS > 0.2 hoặc khi p-value < 0.001 trên n > 500 sinh viên (với cohort lớn, p-value gần như luôn nhỏ — nên **quyết định theo độ lớn D_KS, không theo p-value**).

**2. KL divergence / Jensen–Shannon divergence** — cho feature rời rạc hoặc phân vị hóa (loại resource được truy cập, bucket số bài nộp trễ, histogram của risk score):

D_KL(P_ref ‖ P_cur) = Σ_k P_ref(k) · log( P_ref(k) / P_cur(k) )

- KL bất đối xứng và bùng nổ khi P_cur(k) → 0 với P_ref(k) > 0; khuyến nghị dùng **JS divergence** (có giới hạn trên ln 2, đối xứng) cho alerting, còn KL cho báo cáo phân tích.
- Phân phối rời rạc phải được xây trên **cùng buckets với thời điểm train** và xử lý zero-count bằng smoothing (Laplace +ε).

**3. PSI (Population Stability Index)** cho điểm số feature: PSI = Σ (a_cur − a_ref) · ln(a_cur / a_ref) trên decile; cảnh báo khi PSI > 0.1 (shift vừa), PSI > 0.25 (shift mạnh) — quy ước ngành.

**Kiến trúc monitoring thực tế (actionable):**

```
hằng tuần (cron tuần, sau ETL VLE):
  cho mỗi module_presentation đang mở:
    cho mỗi checkpoint-week w mà presentation đã đi qua:
      tính [D_KS, JS, PSI] của mỗi feature giữa cohort hiện tại@w và reference@w
      tính PSI của phân phối risk score@w
      ghi vào bảng monitoring_log(feature, w, statistic, value, cohort_size)
  roll-up: trung vị D_KS trên toàn feature, số feature vượt ngưỡng
  alert → Slack/email cho nhóm vận hành + owner model
```

**Phân loại nguyên nhân trước khi hành động (runbook):** khi cảnh báo drift kích hoạt, làm việc theo checklist: (a) kiểm tra pipeline ETL/ský schema VLE trước — loại trừ measurement drift giả; (b) đối chiếu với thay đổi cấu trúc module (deadline, số assignment) — nếu khớp, đây là concept drift "hợp lệ" cần retrain có kiểm soát; (c) nếu chỉ hành vi đổi — coi là covariate shift, đánh giá model trên backtest (mục 9.2).

### 9.1.3. Theo dõi phân phối risk score — detector sớm nhất có sẵn

Nhãn chưa có nhưng **risk score có ngay mỗi tuần**. Phân phối score là tín hiệu giám sát nhanh và nhạy nhất:

- **Monitoring calibration gián tiếp:** nếu model calibrated tốt (đã fit isotonic/Platt trên holdout), thì E[score] ≈ tỷ lệ rủi ro thực. Nếu cohort tuần 5 có trung vị score = 0.45 trong khi các presentation lịch sử ở 0.30, một trong hai điều xảy ra: cohort này rủi ro thật sự cao hơn (prior shift), hoặc model đang phóng đại (đánh mất calibration). Không phân biệt được ngay — nhưng đây chính là "silent failure detection" của Vol. 2, Ch. 14: thống kê giám sát cho sự suy giảm thoát khỏi testing tiêu chuẩn.
- **Chỉ số cụ thể cần dashboard:** (i) trung vị và IQR của score theo checkpoint-week; (ii) tỷ lệ sinh viên vượt threshold cảnh báo (ví dụ score ≥ 0.5) so với tỷ lệ lịch sử — nếu tỷ lệ cảnh báo nhảy từ 18% lên 35% ở cùng tuần, cần review trước khi tiếp tục gửi cảnh báo; (iii) PSI của histogram score (10 bins); (iv) tỷ lệ cảnh báo theo từng nhóm fairness (khu vực, nhóm trình độ vào học IMD band, disability status, gender như các cột OULAD có) — **fairness monitoring theo thời gian thực**: nếu recall-parity hay phân phối score lệch dần giữa nhóm, đó là dạng drift có hệ thống (systematic bias drift) cần đánh giá lại bằng các metric fairness ở mục 6.

**Nguyên tắc vận hành:** mọi cảnh báo drift là **điều kiện review**, không tự động khóa model. Việc khóa model đột ngột khiến hệ thống mất giá trị cảnh báo trong lúc chờ điều tra; thay vào đó, kèm ghi chú "confidence giảm" vào UI cho giảng viên và đẩy ưu tiên điều tra.

---

## 9.2. Nhãn trễ và recall proxy (Delayed Labels)

### 9.2.1. Bản chất vấn đề

Kết quả cuối kỳ (rớt môn/hoàn thành của module-presentation) chỉ được chốt khi presentation kết thúc — trong OULAD là 3–4 tháng (một presentation ~9 tháng với module dài). Trong khoảng đó, mọi chỉ số chất lượng "thật" (recall, precision, calibration trên nhãn final) đều **không khả dụng**. Nếu chỉ đợi nhãn thật, hệ thống vận hành "mù" 1/3 đến 1/2 thời gian mỗi học kỳ. Đây là dạng bài toán **delayed labels** kinh điển trong ML Systems (Vol. 1, Ch. 14 coi monitoring trên nhãn trễ là bài toán đặc trưng của production ML), và cách xử lý quyết định độ tin cậy vận hành.

### 9.2.2. Recall proxy — proxy metrics trước khi có nhãn

Mục tiêu chính của đề tài là **recall cao cho nhóm rủi ro**; cần proxy đo được ngay. Ba lớp proxy, xếp theo độ tin cậy giảm dần:

**Proxy 1 — Proxy hành vi sau cảnh báo (post-alert behavioral proxy).** So sánh nhóm được cảnh báo (score ≥ τ) và nhóm không được cảnh báo tại cùng checkpoint-week, đo ở tuần sau (w+2) các tín hiệu khắc phục: tỷ lệ nộp bài đúng hạn ở assignment kế tiếp, thay đổi số click VLE, tỷ lệ rút môn. Logic: nếu model cảnh báo đúng người, nhóm được cảnh báo có **cơ hội** can thiệp và hành vi phải khác biệt; nếu hai nhóm hành vi giống hệt nhau sau cảnh báo, hoặc model chọn sai người, hoặc cảnh báo không có tác dụng — cả hai đều là tín hiệu vận hành quan trọng.

Công thức giám sát tuần (ví dụ, "proxy recovery rate"):

Recovery_proxy(w → w+2) = P( sinh viên cảnh báo@w nộp đúng hạn@w+2 ) − P( sinh viên không cảnh báo@w nộp đúng hạn@w+2 )

Chú ý phương pháp luận: khoảng cách này **không phải phép đo mô hình thuần túy** — nó bị nhiễm bởi hiệu ứng can thiệp (mục 9.4). Dùng nó làm tín hiệu "sức sống của hệ thống", không dùng để so sánh hai model với nhau khi một model đã được can thiệp mạnh hơn.

**Proxy 2 — Proxy trên nhãn sơ kỳ chắc chắn.** Rút môn (module withdrawal) trong OULAD có nhãn ngày diễn ra (`date_unregistration`) — một phần "nhãn" tồn tại trước cuối kỳ. Rút môn sau tuần w là positive label biết sớm (mặc dù chỉ là một loại failure). Tính recall tạm thời trên nhóm đã biết kết quả: trong số sinh viên đã rút đến tuần w+2, bao nhiêu % đã được cảnh báo ở tuần w? Đây là **lower bound thô cho recall cuối kỳ** và theo dõi chuỗi tuần này cho thấy xu hướng.

**Proxy 3 — Proxy từ model chính nó (self-consistency).** Dự đoán tuần 3 và dự đoán tuần 5 cho cùng sinh viên phải tương quan theo cách dự đoán được (vì đặc trưng tuần 5 chứa tuần 3). Theo dõi ma trận chuyển trạng thái: P(score_5 ≥ τ | score_3 ∈ bin b). Drift bất thường ở chuyển tiếp này (ví dụ score_3 = 0.7 nhưng 60% rơi xuống < 0.3 ở tuần 5 trong khi lịch sử chỉ 15%) gợi hoặc drift dữ liệu hoặc model hành xử khác với cohort train.

**Bảng điều khiển proxy đề xuất (hàng tuần):** recall-proxy rút môn; tỷ lệ cảnh báo ổn định theo tuần; phân phối score; recovery proxy theo nhóm; tỷ lệ cảnh báo theo nhóm fairness. Mỗi chỉ số kèm dải chấp nhận được (control band) ước lượng từ presentation lịch sử.

### 9.2.3. Đánh giá hồi cứu — backtest trên presentation holdout

Backtest là cách duy nhất có nhãn thật để đánh giá model trong lúc chờ: **presentation holdout theo thời gian** (train trên 2013B + 2013J, test trên 2014B của cùng module, đúng chuẩn OULAD đã khuyến nghị). Điều này tạo "máy thời gian": mô phỏng chạy model tuần 3/5/7 trên presentation chưa từng thấy, có nhãn cuối kỳ.

Quy trình backtest chuẩn cần ghi thành tài liệu lặp lại được:

1. **Cố định snapshot feature:** với mỗi checkpoint-week w và mỗi sinh viên, chỉ dùng dữ liệu từ ngày mở module đến cuối tuần w (đúng ràng buộc "không dùng feature tương lai" của đề tài). Quan trọng: phải rebuild toàn bộ feature từ raw VLE log, không dùng feature đã tính trọn kỳ.
2. **Áp model hiện đang production** lên holdout, tính bộ chỉ số đầy đủ: recall nhóm rủi ro (kèm khoảng tin cậy Wilson 95%), precision, calibration (ECE trên 10 bins, Brier score), fairness (recall chênh lệch giữa nhóm IMD band, vùng, disability — khác biệt vượt ngưỡng Materiality ví dụ > 5 điểm phần trăm thì đánh dấu).
3. **So sánh version:** mọi candidate model (logistic / gradient boosting / time-aware) chạy cùng pipeline, kết quả lưu experiment tracking (Vol. 1, Ch. 14: versioning + experiment tracking là hạ tầng bắt buộc).
4. **Khớp calibration trên holdout theo thời gian** trước khi so precision các model — model boosting thường over-confident nếu chưa recalibrate.

**Ứng dụng backtest hằng kỳ:** sau khi nhãn thật của presentation vừa kết thúc được ghi nhận, một job backtest tự động chạy lại toàn bộ chỉ số trên cohort vừa qua (với model đang production) và cập nhật dashboard "hiệu năng thật". Chuỗi giá trị này qua các presentation tạo đường chất lượng theo thời gian — khi hiệu năng thật tụt dưới ngưỡng cam kết (ví dụ recall nhóm rủi ro < 0.7 so với baseline 0.80), kích hoạt quy trình retrain mục 9.3.

**Lưu ý phân tích đặc thù OULAD:** module ngắn (BBB, DDD) và module dài (AAA ~9 tháng) có độ trễ nhãn khác nhau — hệ số thời gian không đồng nhất; nhóm backtest theo module thay vì gộp chung để tránh so recall giữa các module có tỷ lệ fail nền khác nhau.

---

## 9.3. Kế hoạch retrain theo học kỳ (Scheduled Retraining)

### 9.3.1. Nhịp retrain đề xuất

OULAD có 2 presentation mỗi năm cho mỗi module (tháng 2 và tháng 10). Nhịp tự nhiên của dữ liệu học kỳ vì vậy là **2 lần/năm**:

- **Lịch đề xuất:** retrain đầy đủ ngay sau khi nhãn cuối kỳ của presentation N được chốt và backtest N hoàn tất — thường rơi vào đầu tháng 1 (cho presentation mùa thu) và đầu tháng 9 (cho presentation mùa xuân). Mục tiêu: model mới sẵn sàng trước khi presentation N+1 mở (trước tuần 3 — mốc cảnh báo đầu tiên).
- **Retrain "định kỳ + sự kiện":** retrain định kỳ mỗi học kỳ là nền; ngoài ra hai sự kiện kích hoạt retrain sớm: (a) drift critical không thể giải thích bằng measurement artifact (mục 9.1); (b) hiệu năng thật trên presentation vừa kết thúc tụt dưới cam kết recall/calibration.

Vì hệ thống chỉ 2 lần/năm và quy mô nhỏ (hàng nghìn sinh viên/presentation, feature dạng bảng — batch inference hàng tuần), retrain toàn bộ là rẻ; **không nên dùng fine-tune tăng lượng** (online learning) — vừa phức tạp hóa MLOps vừa gây mất ổn định score giữa các tuần, làm giảng viên hoang mang. Ổn định score theo tuần là tính năng vận hành quan trọng của hệ cảnh báo (score nhảy loạn giữa tuần 5 và tuần 7 làm mất uy tín với giảng viên hơn là vài điểm AUC).

### 9.3.2. Quy trình review trước khi triển khai — shadow deployment làm trung tâm

Không model nào vào production trực tiếp. Pipeline chuẩn, theo shadow deployment của Vol. 2, Ch. 12 (route production traffic tới model mới mà **không ảnh hưởng người dùng** để xác thực chất lượng):

**Bước 1 — Đào tạo và gating offline.** Train candidate trên dữ liệu retrain (đã áp nguyên tắc loại trừ/ghi nhận can thiệp — mục 9.4), evaluate trên presentation holdout thời gian mới nhất. Cổng kiểm duyệt (gate) tối thiểu: recall nhóm rủi ro không tệ hơn baseline − 2 điểm phần trăm; calibration ECE ≤ 0.05 sau recalibration; chênh lệch recall giữa các nhóm fairness không xấu hơn baseline; mô hình vẫn dùng feature cùng checkpoint-week (không feature leakage tương lai — kiểm tra bằng kiểm thử tự động danh sách feature@w).

**Bước 2 — Shadow deployment 2–4 tuần (nếu trình tự thời gian cho phép) hoặc backtest mô phỏng.** Chạy song song model production (A) và candidate (B) trên cùng feature stream tuần của presentation đang mở: cả hai ghi score, chỉ score của A được hiển thị/đưa vào luồng cảnh báo. So sánh:

- **Phân phối cảnh báo:** tỷ lệ sinh viên vượt threshold, độ chồng lấn danh sách (Jaccard của tập cảnh báo A vs B). Nếu Jaccard ≥ ~0.85: thay thế an toàn về mặt vận hành. Nếu Jaccard thấp (~0.5): hai model bất đồng lớn — cần điều tra feature nào thay đổi đóng góp (so SHAP top-feature của các sinh viên bất đồng) trước khi quyết định, vì sự bất đồng này không hẳn là model B tốt hơn.
- **Điểm bất đồng được ưu tiên phân tích kỹ:** sinh viên được B cảnh báo nhưng A bỏ qua — đây là những ca "recall mới" mà cần xác minh bằng proxy (mục 9.2) hoặc ý chuyên môn cố vấn học tập.
- **Fairness theo shadow:** phân phối score của B theo nhóm phải qua cùng cổng fairness như offline.

**Bước 3 — Canary rollout.** Nếu hệ thống ảnh hưởng đến hành động con người, thay vì swap 100%: bật model B cho một tập module (không ngẫu nhiên theo sinh viên — chọn module có giám sát tốt), giữ A ở phần còn lại, theo dõi 2 tuần đầu các chỉ số vận hành (tỷ lệ cảnh báo, phản hồi giảng viên, chỉ số proxy) trước khi mở rộng. Chuẩn bị rollback một lệnh (model registry phiên bản + pin version — Vol. 1, Ch. 13 về Model Lifecycle Management).

**Bước 4 — Ghi hồ sơ.** Mỗi lần thay model lưu: dataset version (presentation nào), mã code (git SHA), hyperparameter, kết quả gate + shadow, người phê duyệt. Đây là yêu cầu tái lập (reproducibility) của Vol. 1, Ch. 14 và là điều kiện để audit trách nhiệm (Vol. 2, Ch. 16).

**Lưu ý quản trị đặc thù hệ cảnh báo giáo dục:** mọi thay đổi ngưỡng threshold τ cũng phải qua quy trình giống thay model — vì τ quyết định ai được cảnh báo, ngưỡng là một tham số hành chính có hệ quả công bằng, không chỉ là tham số kỹ thuật.

---

## 9.4. Vòng lặp phản hồi có hại (Harmful Feedback Loop)

### 9.4.1. Cơ chế

Đây là rủi ro nhận thức luận sâu nhất của hệ thống early-warning. Chuỗi nhân quả:

1. Tuần 5: sinh viên A nhận risk = 0.74 (giảm VLE activity + trễ 2 bài) → giảng viên liên hệ, trao đổi, gợi ý kế hoạch học.
2. Sinh viên A lấy lại nhịp → nộp bài đúng hạn → **không rớt môn**.
3. Học kỳ sau retrain: bản ghi của A ("hành vi tuần 5 giống nhóm rủi ro" + "kết quả cuối kỳ: pass") đi vào dữ liệu huấn luyện.
4. Mô hình mới học: pattern "giảm activity + trễ bài" giờ **ít dự báo rớt hơn** — chính xác hơn là "dự báo rớt conditional on việc được cảnh báo".
5. Hệ thống tự suy giảm độ nhạy chính với nhóm nó tồn tại để phục vụ.

Hai hiện tượng cần gọi tên: (a) **hấp thụ hiệu ứng can thiệp vào mô hình** — mô hình học "cảnh báo → kết quả tốt", tự củng cố niềm tin rằng tình trạng rủi ro đã nhẹ đi; (b) **lời tiên tri tự ứng nghiệm** (self-fulfilling prophecy) theo chiều ngược: sinh viên bị cảnh báo có thể bị efek Pygmalion tiêu cực (mang nhãn "nguy cơ" → giảm động lực → rớt thật), hoặc giảng viên ưu việt hóa kỳ vọng — output "cảnh báo hỗ trợ" tự biến thành "nhãn năng lực", phá vỡ ràng buộc thiết kế của đề tài. Vol. 1, Ch. 14 xếp feedback loop là dạng technical debt đặc thù của ML; ở đây nó không chỉ là nợ kỹ thuật mà là nợ đạo đức.

Vấn đề đo lường đi kèm: **P(y|x) mà ta quan sát đã bị can thiệp làm méo**. Ta không bao giờ biết kết quả phản thực (counterfactual) "điều gì xảy ra nếu không cảnh báo" cho sinh viên A — nhưng toàn bộ label training là kết quả trong thế giới có hệ thống cảnh báo. Đây là dạng selection/treatment bias không thể "dọn sạch" bằng feature engineering; cần thiết kế dữ liệu, không chỉ thuật toán.

### 9.4.2. Giải pháp kỹ thuật và quy trình

**Giải pháp 1 — Cô lập nhóm được can thiệp khỏi dữ liệu retrain (default an toàn nhất).**
Quy tắc: mọi sinh viên từng nhận cảnh báo (score ≥ τ tại bất kỳ checkpoint-week nào) và ghi nhận đã nhận can thiệp → **loại khỏi tập train** của chu kỳ retrain kế tiếp. Nhãn của họ bị nhiễm can thiệp; giữ họ lại sẽ nạp bias vào model. Đây là conservative: mất một phần dữ liệu positive (nhóm rủi ro được cứu không còn đóng góp "hình dạng xấu → rớt"), nhưng dữ liệu còn lại phản ánh quan hệ x→y không nhiễu can thiệp. Với OULAD quy mô ~30k sinh viên, mất 10–20% bản ghi mỗi chu kỳ vẫn chấp nhận được.

**Giải pháp 2 — Ghi nhận intervention làm biến kiểm soát (data-enrichment approach).**
Khi cô lập tốn quá nhiều dữ liệu (hoặc module nhỏ, AAA chỉ ~700 sinh viên/presentation), giữ bản ghi nhưng thêm biến I ∈ {0, 1} (đã nhận can thiệp) và các biến cường độ (số lần liên hệ, loại hỗ trợ). Hai cách dùng:

- **Gating/stratification:** stratify mọi đánh giá model theo I — chỉ đo recall/calibration trên nhóm I=0; nhóm I=1 được đánh giá bằng proxy recovery, không pha vào chỉ số model.
- **Như feature với cảnh giác:** đưa I vào mô hình *chỉ khi* mục tiêu là "dự báo kết quả conditional on can thiệp hiện hành" — và chấp nhận rằng khi I=0 cho mọi sinh viên mới, model suy diễn về thế giới không can thiệp. Khuyến nghị cho hệ thống này: **không** dùng I như feature dự báo, chỉ như biến kiểm soát/phân tầng.

**Giải pháp 3 — Backtest trên "vùng không can thiệp" + quy trình đối chiếu đạo đức.**
Mỗi học kỳ, cố tình giữ một tập module (hoặc một tỷ lệ ngẫu nhiên trong module có cố vấn độc lập) **không kích hoạt cảnh báo** — làm vùng dữ liệu sạch (negative control cohort). Vùng này cho phép: (a) đo P(y|x) không nhiễm can thiệp để đối chiếu model; (b) về lâu dài, ước lượng **tác động can thiệp thật** (so sánh kết quả vùng can thiệp vs không — thiết kế gần với stepped-wedge/cluster randomized trial trong giáo dục). Lưu ý riêng về đạo đức: giữ vùng không cảnh báo phải có giới hạn thời gian và cỡ mẫu tối thiểu để không tước hỗ trợ khỏi ai đó lâu dài; cần duyệt bởi hội đồng đạo đức/ phụ trách chương trình, và chỉ justified trong giai đoạn validation ban đầu.

**Giải pháp 4 — Rào chắn vận hành chống "nhãn năng lực".**
Feedback loop xã hội chặn ở tầng giao tiếp, không chỉ tầng dữ liệu: (i) ngôn ngữ cảnh báo cố định theo mẫu đề tài — "tuần 5, rủi ro 0.74 vì giảm tương tác VLE 3 tuần liên tiếp và 2 bài nộp trễ; đề nghị giảng viên kiểm tra và trao đổi" — không phán đoán năng lực ("yếu kém", "không đủ năng lực"); (ii) UI hiển thị **hành vi, không phải bản sắc** (feature đóng góp cụ thể + đường trend của sinh viên đó), theo nguyên tắc explainability (SHAP/LIME, Vol. 2, Ch. 16); (iii) cảnh báo hết hiệu lực tự động hết hạn theo checkpoint-week kế tiếp — một sinh viên không bị "đeo dấu" cả kỳ; (iv) không dùng score cho mục đích xếp loại, học bổng, xử phạt — ghi rõ trong policy vận hành và audit định kỳ.

**Chỉ số giám sát feedback loop (dashboard riêng):**
- Tỷ lệ positive-label (fail) trong nhóm từng được cảnh báo vs. chưa từng — nếu nhóm cảnh báo fail giảm liên tục qua các học kỳ trong khi hành vi đầu vào không đổi → dấu hiệu model đang học hiệu ứng can thiệp (hoặc can thiệp thật hiệu quả — cần vùng negative control để phân biệt).
- Drift của **threshold-marginal features**: so phân phối hành vi của "nhóm được cảnh báo nhưng pass" qua các presentation — nếu ngày càng giống "nhóm không rủi ro", model đang bị nạp label lẫn.
- Jaccard danh sách cảnh báo giữa hai presentation liên tiếp của cùng module (nếu hành vi cohort ổn định) — sự bất đồng tăng dần không giải thích được là tín hiệu tự củng cố.

### 9.4.3. Tổng hợp: trách nhiệm vận hành dài hạn

Mục 9 chốt lại bằng nguyên tắc "govern continuously" của Vol. 2, Ch. 17: hệ thống cảnh báo sinh viên chỉ giữ đúng cam kết "hỗ trợ, không gắn nhãn" nếu được **quản trị liên tục** — có chủ sở hữu model rõ ràng, lịch review chất lượng mỗi học kỳ với đầy đủ recall/calibration/fairness trên nhãn thật, hồ sơ quyết định retrain, và một kênh khiếu nại/phúc tra cho sinh viên cảm thấy bị đối xử sai bởi hệ thống. Entropy của thế giới (sinh viên, môn học, VLE) không thể dừng — hệ thống được thiết kế đúng là hệ thống **biết mình đang suy giảm và có quy trình phục hồi có kỷ luật**.

---

**Bảng tóm tắt vận hành (runbook hàng tuần/học kỳ):**

| Nhịp | Việc | Công cụ | Ngưỡng hành động |
|---|---|---|---|
| Hằng tuần | KS/JS/PSI trên feature theo checkpoint-week | cron ETL + monitoring_log | D_KS > 0.2 → review; PSI > 0.25 → review gấp |
| Hằng tuần | PSI phân phối risk score, tỷ lệ cảnh báo theo nhóm fairness | dashboard | lệch nhóm > 5pp → đánh giá fairness |
| Hằng tuần | Recall proxy (rút môn), recovery proxy, self-consistency | job phân tích | ngoài control band lịch sử → điều tra |
| Cuối presentation | Backtest trên nhãn thật, cập nhật đường chất lượng | presentation holdout | recall < 0.7 hoặc ECE > 0.08 → kích hoạt retrain |
| Đầu mỗi học kỳ | Retrain + gating offline | pipeline train + registry | recall ≥ baseline−2pp, ECE ≤ 0.05, fairness pass |
| Trước swap model | Shadow 2–4 tuần so sánh phân phối cảnh báo | shadow serving | Jaccard ≥ 0.85 → swap; thấp → điều tra |
| Mỗi retrain | Loại/ghi nhận nhóm can thiệp; giữ vùng negative control | data pipeline +đạo đức review | bắt buộc, không tùy chọn |

---

## 10. Trách nhiệm và Quản trị (Responsible AI & Governance)

Hệ thống early-warning không chỉ là bài toán kỹ thuật thuần túy — nó can thiệp vào quỹ đạo học tập của sinh viên, do đó yêu cầu khung quản trị nghiêm ngặt. Như Volume 1 Chapter 15 của *Machine Learning Systems* chỉ ra: **Engineering Responsibility Gap** là khoảng cách giữa những gì hệ thống ML có thể làm và trách nhiệm đạo đức/xã hội mà kỹ sư phải gánh vác. Trong bối cảnh giáo dục, khoảng cách này trở nên nghiêm trọng hơn vì đối tượng tác động là sinh viên — những người chưa có quyền tự quyết hoàn toàn trong môi trường học thuật.

### 10.1. Cảnh báo hỗ trợ, không dán nhãn năng lực (Support, Not Labeling)

**Nguyên tắc nền tảng:** Đầu ra của hệ thống PHẢI được thiết kế và diễn giải như một **công cụ hỗ trợ** (support tool), không phải một **phán xét năng lực** (capability judgment). Vi phạm nguyên tắc này biến hệ thống thành công cụ định kiến học thuật có hại.

**Cấu trúc đầu ra bắt buộc:**

```python
# Đúng: Support-oriented output
{
  "student_id": "SV_12345",
  "week": 5,
  "risk_score": 0.74,
  "confidence_interval": [0.68, 0.79],  # Calibrated uncertainty
  "contributing_factors": [
    {"factor": "VLE activity giảm 65% so với baseline tuần 1-3", "weight": 0.42},
    {"factor": "Trễ 2 bài (TMA02, TMA03), tổng 4 ngày", "weight": 0.32}
  ],
  "recommended_action": "Đề xuất giảng viên kiểm tra tình trạng cá nhân sinh viên",
  "intervention_type": "check-in",  # Không phải "penalty" hay "probation"
  "explainability": "Mô hình dự đoán dựa trên sự thay đổi hành vi học tập, không đánh giá năng lực"
}
```

```python
# SAI: Labeling-oriented output (KHÔNG BAO GIỜ LÀM NHƯ NÀY)
{
  "student_id": "SV_12345",
  "classification": "low_performer",  # ❌ Gắn nhãn năng lực
  "expected_outcome": "likely_fail",  # ❌ Phán xét tương lai
  "recommendation": "consider_academic_probation"  # ❌ Hành động tiêu cực
}
```

**Checklist thực thi:**

1. **Ngôn ngữ (Language):**
   - ✅ Sử dụng: "risk score", "support needed", "intervention opportunity"
   - ❌ Tránh: "predicted grade", "ability level", "performance category"
   - Kiểm tra: Grep toàn bộ codebase và UI strings với regex `(ability|smart|weak|strong|good|bad|fail)_?(student|performer)`

2. **Thiết kế giao diện (UI Design):**
   - Không hiển thị risk score dưới dạng "màu đỏ = kém, xanh = tốt" (color-coded judgment)
   - Thay vào đó: "Mức độ cần hỗ trợ" với thang đo hành động ("check-in needed", "proactive support", "routine monitoring")
   - Đặt explainability lên đầu: hiển thị SHAP values hoặc feature contributions trước khi hiển thị score

3. **Quy trình phê duyệt (Approval Workflow):**
   - Mỗi thay đổi message/UI phải qua review bởi 2 stakeholders: 1 ML engineer + 1 educator/student advisor
   - Mỗi kỳ học, khảo sát ngẫu nhiên 30 sinh viên nhận cảnh báo về cách họ diễn giải thông điệp
   - Red flag: nếu >10% sinh viên diễn giải là "hệ thống nghĩ tôi không đủ thông minh" → thiết kế lại ngay lập tức

**Ví dụ thực tế:** Tuần 5, sinh viên A có risk=0.74 vì giảm VLE activity + trễ 2 bài. Hệ thống tạo ticket cho giảng viên: "Sinh viên A có dấu hiệu thay đổi hành vi học tập đột ngột — đề xuất check-in để xác định có khó khăn nào cần hỗ trợ không." Không tự động gửi email cảnh cáo cho sinh viên, không tự động xử phạt.

---

### 10.2. Human-in-the-loop bắt buộc (Mandatory Human Oversight)

**Nguyên tắc:** Con người (giảng viên/cố vấn học tập) LUÔN ra quyết định cuối cùng về hành động can thiệp. Hệ thống chỉ gợi ý, không bao giờ tự động thực thi hành động tiêu cực.

**Phân công trách nhiệm rõ ràng:**

| Vai trò | Trách nhiệm | Không được làm |
|---------|-------------|----------------|
| **Hệ thống ML** | - Tính toán risk score dựa trên dữ liệu lịch sử<br>- Cung cấp explainability (SHAP, feature contributions)<br>- Cảnh báo khi risk vượt ngưỡng | - Gửi email trực tiếp cho sinh viên<br>- Tự động xử phạt hoặc đưa vào probation<br>- Ra quyết định cuối cùng |
| **Giảng viên** | - Xem xét cảnh báo trong context lớp học<br>- Quyết định có can thiệp hay không<br>- Chọn hình thức hỗ trợ phù hợp | - Bỏ qua cảnh báo mà không ghi chú lý do (để audit trail) |
| **Cố vấn học tập** | - Hỗ trợ sinh viên khi giảng viên yêu cầu<br>- Theo dõi hiệu quả can thiệp | - Truy cập raw model predictions mà không có training về diễn giải |
| **Sinh viên** | - Được giải thích rõ cách hệ thống hoạt động<br>- Có quyền challenge predictions | - |

**Kiến trúc kỹ thuật thực thi:**

```python
class InterventionPipeline:
    """
    Pipeline với human-in-the-loop bắt buộc.
    Không có hàm nào tự động trigger hành động tiêu cực.
    """
    
    def generate_alert(self, student_id: str, week: int) -> Alert:
        """Tạo cảnh báo — chỉ ghi vào hàng đợi, không gửi."""
        risk_score = self.model.predict(student_id, week)
        explanation = self.explainer.explain(student_id, week)  # SHAP
        
        alert = Alert(
            student_id=student_id,
            risk_score=risk_score,
            explanation=explanation,
            status="pending_review",  # Chờ giảng viên review
            created_at=datetime.now()
        )
        
        # Ghi vào queue, KHÔNG gửi email tự động
        self.alert_queue.add(alert)
        return alert
    
    def instructor_review(self, alert_id: str, instructor_id: str, 
                          decision: str, notes: str) -> None:
        """Giảng viên xem xét và quyết định — audit trail bắt buộc."""
        alert = self.alert_queue.get(alert_id)
        
        # Ghi lại quyết định để audit
        decision_record = {
            "alert_id": alert_id,
            "instructor_id": instructor_id,
            "decision": decision,  # "intervene", "monitor", "dismiss"
            "notes": notes,  # Bắt buộc nếu dismiss
            "timestamp": datetime.now()
        }
        self.audit_log.write(decision_record)
        
        if decision == "intervene":
            # Giảng viên tự gửi email/đặt lịch gặp — hệ thống chỉ log
            self.log_intervention(alert_id, instructor_id)
```

**Đo lường compliance:**

- **Metric 1: Human review rate** — 100% alerts phải có decision record từ giảng viên trong vòng 7 ngày
- **Metric 2: Automation abuse detection** — Alert nếu >80% decisions là "auto-approve" mà không có notes (dấu hiệu giảng viên không review thực sự)
- **Metric 3: Intervention diversity** — Số lượng loại can thiệp khác nhau (nếu chỉ có 1 loại → thiếu personalization)

---

### 10.3. Fairness liên tục theo nhóm yếu thế (Continuous Fairness)

**Nguyên tắc:** Mô hình có thể học định kiến gián tiếp từ dữ liệu (ví dụ: IMD band thấp, khu vực nông thôn, giới tính); việc thiếu feature tương lai có thể chấm phạt nhóm truy cập internet yếu. Fairness không phải việc làm một lần lúc train — phải **đánh giá lại mỗi kỳ, mỗi lần retrain** (Volume 2 Chapter 17: "Govern continuously").

**Ba loại bias cần kiểm tra:**

1. **Pre-existing bias (Định kiến có sẵn):**
   - OULAD có IMD band (Index of Multiple Deprivation) — khu vực nghèo có baseline VLE activity thấp hơn do hạ tầng internet kém
   - Feature "num_prev_attempts" (số lần học lại) có thể proxy cho background kinh tế (sinh viên phải làm thêm → học chậm hơn)

2. **Technical bias (Định kiến kỹ thuật):**
   - Không dùng feature tương lai → mô hình dựa vào VLE interactions tuần đầu → chấm phạt sinh viên truy cập internet yếu (họ download tài liệu offline, không log VLE activity)
   - Imbalanced data: nếu nhóm thiểu số chiếm <5% dataset → model underfit trên nhóm này

3. **Emergent bias (Định kiến nổi lên):**
   - Sau khi deploy, giảng viên có thể ưu tiên can thiệp nhóm có VLE activity cao hơn (vì dễ tiếp cận) → tạo feedback loop chấm phạt nhóm yếu thế

**Fairness metrics theo nhóm yếu thế:**

Định nghĩa protected groups: IMD band (Q1 = nghèo nhất), disability status, age_band (≥35 tuổi), gender.

```python
def evaluate_fairness(y_true, y_pred_proba, protected_attr):
    """
    Đánh giá fairness theo 3 metrics chính.
    Chạy mỗi epoch/retrain để phát hiện sớm drift.
    """
    metrics = {}
    
    # 1. Demographic Parity (DP): P(pred=1 | group=A) ≈ P(pred=1 | group=B)
    for group in protected_attr.unique():
        group_mask = (protected_attr == group)
        metrics[f"positive_rate_{group}"] = (y_pred_proba[group_mask] > 0.5).mean()
    
    # Kiểm tra: max difference không được >15%
    dp_diff = max(metrics.values()) - min(metrics.values())
    metrics["demographic_parity_diff"] = dp_diff
    assert dp_diff < 0.15, f"DP violation: {dp_diff:.3f} > 0.15"
    
    # 2. Equalized Odds (EO): TPR và FPR phải gần bằng nhau giữa các nhóm
    for group in protected_attr.unique():
        group_mask = (protected_attr == group)
        
        # TPR = recall của nhóm at-risk
        true_positives = ((y_true[group_mask] == 1) & (y_pred_proba[group_mask] > 0.5)).sum()
        actual_positives = (y_true[group_mask] == 1).sum()
        metrics[f"TPR_{group}"] = true_positives / actual_positives if actual_positives > 0 else 0
        
        # FPR
        false_positives = ((y_true[group_mask] == 0) & (y_pred_proba[group_mask] > 0.5)).sum()
        actual_negatives = (y_true[group_mask] == 0).sum()
        metrics[f"FPR_{group}"] = false_positives / actual_negatives if actual_negatives > 0 else 0
    
    # Kiểm tra: TPR difference giữa các nhóm <10%
    tpr_values = [v for k, v in metrics.items() if k.startswith("TPR_")]
    eo_tpr_diff = max(tpr_values) - min(tpr_values)
    metrics["equalized_odds_tpr_diff"] = eo_tpr_diff
    assert eo_tpr_diff < 0.10, f"EO (TPR) violation: {eo_tpr_diff:.3f} > 0.10"
    
    # 3. Calibration by group: P(y=1 | pred=p, group=A) ≈ p cho mọi group
    for group in protected_attr.unique():
        group_mask = (protected_attr == group)
        # Chia thành 10 bins theo predicted probability
        calib = calibration_curve(y_true[group_mask], y_pred_proba[group_mask], n_bins=10)
        metrics[f"calibration_error_{group}"] = np.abs(calib[0] - calib[1]).mean()
    
    return metrics
```

**Quy trình kiểm tra liên tục:**

| Khi nào | Làm gì | Ngưỡng cảnh báo |
|---------|--------|-----------------|
| **Mỗi epoch training** | Tính DP diff, EO diff trên validation set | DP > 0.15 hoặc EO > 0.10 → dừng train, điều chỉnh |
| **Trước mỗi lần deploy** | Full fairness audit trên test set + các protected groups | Bất kỳ metric nào fail → KHÔNG deploy |
| **Mỗi 2 tuần sau deploy** | Monitor alert rate theo nhóm trong production | Alert rate của nhóm yếu thế tăng >20% so với baseline → investigate |
| **Cuối mỗi kỳ** | Phân tích outcomes: sau can thiệp, pass rate của các nhóm có cải thiện đều không? | Pass rate improvement gap >15% → bias trong intervention process |

**Mitigation strategies khi phát hiện bias:**

1. **Pre-processing:**
   - Reweighting: tăng trọng số samples của nhóm thiểu số khi train
   - Resampling: SMOTE cho nhóm thiểu số (nhưng cẩn thận không tạo synthetic samples quá xa thực tế)

2. **In-processing:**
   - Fairness constraints: thêm regularization term vào loss function
   - Adversarial debiasing: train thêm discriminator để model không thể predict protected attribute từ embeddings

3. **Post-processing:**
   - Threshold adjustment: dùng threshold khác nhau cho mỗi nhóm để đạt Equalized Odds (nhưng phải giải thích rõ với stakeholders)

**Quan trọng:** Ghi lại mọi fairness violation và mitigation action vào audit log. Nếu không thể giải quyết bias → phải công bố rõ limitation khi deploy.

---

### 10.4. Giới hạn tổng quát hóa (Generalization Limits)

**Nguyên tắc:** Kết quả trên OULAD KHÔNG tự động transfer sang dữ liệu anonymized của trường khác. Phải re-validate calibration và fairness khi deploy sang context mới.

**OULAD-specific limitations:**

| Thuộc tính | Giá trị OULAD | Hạn chế tổng quát hóa |
|------------|---------------|----------------------|
| **Thời gian** | 2013-2014 (7 module presentations) | Hành vi học tập sinh viên đã thay đổi (pandemic 2020, rise of ChatGPT 2023) → feature distributions khác |
| **Môn học** | Chủ yếu STEM + social sciences | Các môn thực hành/nghệ thuật có pattern hoàn toàn khác |
| **Chuẩn hóa VLE** | Moodle 2.x với cấu trúc cố định | Trường khác dùng Canvas/Blackboard → feature definitions khác (e.g., "resource view" vs. "content interaction") |
| **Đối tượng** | Open University UK — adult learners, distance learning | Traditional universities với full-time students ≤22 tuổi → motivation/behavior patterns khác |
| **Assessment structure** | TMA (Tutor Marked Assignments) cố định | Trường khác có midterm/project thay vì TMAs → temporal patterns khác |

**Domain shift scenarios và rủi ro:**

1. **Covariate shift (P(x) changes):**
   - **Ví dụ:** VLE activity distribution của OULAD: mean=50 clicks/week, std=30. Trường mới: mean=120 clicks/week (VLE bắt buộc) → model trained trên OULAD sẽ overpredict risk (vì nó học "low activity = risk").
   - **Kiểm tra:** KL divergence giữa feature distributions: `KL(P_OULAD || P_new) > 0.5` → cảnh báo

2. **Prior shift (P(y) changes):**
   - **Ví dụ:** OULAD fail rate ~ 30-40% (adult learners, part-time). Trường mới fail rate ~ 10% (full-time, younger) → calibration sai hoàn toàn.
   - **Kiểm tra:** So sánh predicted vs. actual fail rate trong 2-3 tuần đầu pilot

3. **Concept drift (P(y|x) changes):**
   - **Ví dụ:** Trong OULAD, "trễ TMA 1 tuần = risk cao". Trường mới có grace period 2 tuần → same input khác outcome.
   - **Kiểm tra:** Retrain trên subset dữ liệu trường mới (≥500 students, 1 kỳ), so sánh feature importances

**Validation protocol khi transfer:**

```python
class TransferValidationPipeline:
    """
    Bắt buộc chạy trước khi deploy model trained trên OULAD 
    sang dữ liệu trường khác.
    """
    
    def validate_transfer(self, source_data, target_data, model):
        """
        Source: OULAD, Target: dữ liệu trường mới.
        Fail nếu bất kỳ check nào không pass.
        """
        checks = {}
        
        # Check 1: Feature distribution shift
        for feature in model.feature_names:
            kl_div = self.compute_kl_divergence(
                source_data[feature], target_data[feature]
            )
            checks[f"kl_{feature}"] = kl_div
            
            if kl_div > 0.5:
                logging.warning(
                    f"Feature {feature} có domain shift lớn: KL={kl_div:.3f}. "
                    "Cân nhắc feature engineering hoặc retrain."
                )
        
        # Check 2: Calibration on target domain
        # Cần ít nhất 200 samples có ground truth từ target domain
        if len(target_data) < 200:
            raise ValueError("Cần ít nhất 200 samples có label từ trường mới để validate.")
        
        y_true = target_data["final_result"]  # Pass/Fail
        y_pred_proba = model.predict_proba(target_data)[:, 1]
        
        # Expected Calibration Error (ECE)
        ece = self.compute_ece(y_true, y_pred_proba, n_bins=10)
        checks["calibration_error"] = ece
        
        if ece > 0.15:
            raise ValueError(
                f"Model không calibrated trên dữ liệu mới: ECE={ece:.3f} > 0.15. "
                "KHÔNG deploy. Phải retrain hoặc recalibrate."
            )
        
        # Check 3: Fairness on target domain
        fairness_metrics = evaluate_fairness(
            y_true, y_pred_proba, target_data["protected_group"]
        )
        checks.update(fairness_metrics)
        
        # Check 4: Feature importance shift
        # Nếu top-3 features thay đổi hoàn toàn → model logic không còn đúng
        source_importances = model.feature_importances_  # From OULAD
        
        # Retrain shallow model trên target data để xem feature importances
        temp_model = LightGBM().fit(target_data[model.feature_names], y_true)
        target_importances = temp_model.feature_importances_
        
        rank_correlation = spearmanr(source_importances, target_importances)[0]
        checks["feature_importance_correlation"] = rank_correlation
        
        if rank_correlation < 0.5:
            logging.warning(
                f"Feature importances thay đổi lớn: rho={rank_correlation:.3f}. "
                "Model logic có thể không còn valid trên domain mới."
            )
        
        return checks
```

**Khi nào PHẢI retrain thay vì transfer:**

- KL divergence >0.5 cho ≥3 core features (VLE activity, submission patterns, assessment scores)
- ECE >0.15 sau khi thử recalibration (Platt scaling, isotonic regression)
- Feature importance rank correlation <0.3
- Fail rate target domain khác biệt >2x so với OULAD (e.g., 10% vs 35%)

**Documentation bắt buộc:**

Mỗi lần deploy phải có **Model Card** ghi rõ:

1. **Training data:** OULAD 2013-2014, 7 module presentations, 32,593 students
2. **Intended use:** Early-warning trong các module STEM/social-science với VLE Moodle-based, assessment structure tương tự OULAD (TMAs theo tuần)
3. **Out-of-scope use:** 
   - Môn thực hành không dùng VLE nhiều (e.g., physical education, studio art)
   - Các trường không có điểm quá trình tuần đầu
   - Assessment structure hoàn toàn khác (e.g., 100% final exam)
4. **Known limitations:**
   - Model chưa thấy pandemic/post-pandemic behavior
   - Thiếu feature về tương tác đồng đẳng (peer discussion) nếu trường mới có forum/Slack
   - Có thể underestimate risk của sinh viên học offline (download tài liệu, không log VLE)
5. **Fairness evaluation results:** Ghi rõ DP diff, EO diff cho từng protected group trên validation set
6. **Re-validation schedule:** Mỗi kỳ học, sau khi có ground truth, chạy lại calibration + fairness checks

**Nguyên tắc cuối:** Khi nghi ngờ generalization — don't deploy. Chạy pilot study trên 1-2 lớp nhỏ, thu thập feedback từ giảng viên và sinh viên, rồi mới mở rộng.

---

## 11. Kế hoạch Thực hiện và Nghiệm thu (Implementation Plan)

Phần này chuyển hoá toàn bộ thiết kế kỹ thuật của tài liệu thành một kế hoạch thực thi có thể theo dõi, nghiệm thu và tái lập được. Kế hoạch được tổ chức theo lifecycle 6 giai đoạn của ML systems (Vol. 1, Ch. 3): Problem Definition → Data → Model Development → Evaluation → Deployment/Integration → Monitoring/Maintenance, và phản chiếu nguyên tắc "engineering rigor — not just algorithmic innovation — determines whether ML systems succeed" (Vol. 1, Conclusion).

---

### 11.1 Lộ trình thực hiện theo giai đoạn (Project Roadmap)

Tổng thời lượng: **10–12 tuần**, chia thành 10 mốc tuần. Mỗi mốc kết thúc bằng một **milestone review** (30 phút) với đầu ra cụ thể, nhằm kiểm soát rủi ro sớm theo tư duy systems thinking — quyết định ở một giai đoạn sẽ cascades qua toàn bộ pipeline (Vol. 1, Ch. 3).

**Tuần 1–2: Problem Definition + EDA OULAD**
- Định nghĩa bài toán dưới dạng phân loại nhị phân theo từng snapshot tuần: P(fail | D_t) với D_t chỉ chứa dữ liệu từ tuần 1..t (t ∈ {3, 5, 7}), nhãn y = fail môn (final_result ∈ {Fail, Withdrawn} hoặc điểm cuối < 40).
- Phân tích EDA trên OULAD (~32.593 sinh viên, 22 module, 7.500+ sinh viên/module trung bình, ~10 triệu dòng VLE interaction): phân phối nhãn theo module-presentation, tỷ lệ Withdrawn theo vùng (region), disability, IMD band; khoảng trống dữ liệu (giá trị thiếu trong studentInfo, studentRegistration).
- Xác định population: chỉ giữ module-presentation đủ dữ liệu điểm quá trình + VLE clickstream.
- Đầu ra: tài liệu problem definition, quyết định positive class, prototype hazard: kiểm tra tỷ lệ base rate từng module (class imbalance).

**Tuần 3–4: Data pipeline snapshot + Veracity audit**
- Xây dựng pipeline sinh snapshot: join studentInfo, studentRegistration, studentVle, studentAssessment, assessments theo khóa (id_student, code_module, code_presentation) và cắt ở tuần t, tạo bảng feature theo sinh viên-tuần.
- **Kiểm soát leakage bằng thiết kế pipeline**: mọi truy vấn được điều kiện `date <= t*7` (date là số tuần tương đối trong OULAD); code review chéo bắt buộc.
- Veracity audit theo Four Pillars (Vol. 1, Ch. 4): phân phối điểm bất thường, trùng lặp bản ghi, sinh viên đăng ký trễ, module bị unregistration. Vẽ data health dashboard.
- Đầu ra: pipeline tái lập (seeded, deterministic), audit log.

**Tuần 5: Feature engineering + leakage test**
- Feature: điểm quá trình tới tuần t, tỷ lệ nộp đúng hạn/trễ (số assignment trễ), số deadline đã trôi qua, tương tác LMS theo tuần (clicks, số resource truy cập), slope activity (tương tác tuần t so với trung bình tuần 1..t-1), khoảng cách tới nhóm trung vị.
- **Leakage test (bắt buộc)**: (a) kiểm tra thủ công từng feature có dùng thông tin sau tuần t không; (b) chạy trained-model probe — huấn luyện mô hình đơn giản, nếu AUC bất thường cao (≥0.95 ở tuần 3) thì nghi leakage; (c) feature permutation check để phát hiện feature "quá tốt".
- Đầu ra: feature store phiên bản hoá, bảng định nghĩa feature.

**Tuần 6–7: Huấn luyện 3 họ mô hình × 3 tuần snapshot (9 cấu hình)**
- 3 họ mô hình: (1) Logistic Regression (L2, standardized); (2) Gradient Boosting (XGBoost/LightGBM, tuning qua cross-validation theo presentation); (3) Time-aware model — ví dụ LSTM theo chuỗi tuần hoặc logistic với feature tương tác động.
- 9 cấu hình = 3 mô hình × 3 tuần (3, 5, 7), kèm class imbalance handling (class weights hoặc resampling) và hyperparameter search có log đầy đủ.
- Đầu ra: experiment log theo template (git commit, seed, config, metrics).

**Tuần 8: Đánh giá đầy đủ + chọn ngưỡng**
- Metric: recall nhóm risk, precision, F2 (ưu tiên recall), calibration (Brier score, ECE), fairness theo nhóm (equalized odds: ΔTPR, ΔFPR giữa nhóm vùng IMD/disability/không).
- Ngưỡng: chọn theo precision floor (ví dụ precision ≥ 0.5 để không làm giảng viên quá tải alert) trên validation set, sau đó **khoá cứng ngưỡng trước khi nhìn test set**.
- Reliability diagram trước/sau calibration (Platt/isotonic).

**Tuần 9: Explainability + giao diện cảnh báo**
- SHAP (tree SHAP cho boosting, kernel SHAP cho logistic) cho từng cảnh báo, hiển thị top-k factor: "tuần 5 risk=0.74 vì giảm VLE activity 42% + trễ 2 bài; đề xuất giảng viên kiểm tra, không tự động xử phạt".
- Giao diện: dashboard đơn giản (Streamlit/HTML static) liệt kê sinh viên theo nhóm risk, kèm giải thích từng cảnh báo và disclaimer "hỗ trợ, không gắn nhãn năng lực".

**Tuần 10: Monitoring plan + tài liệu**
- Kịch bản drift (covariate/concept drift) và plan retrain theo kỳ; tài liệu runbook vận hành.

**Tuần 11–12 (buffer):** xử lý rủi ro trễ, nghiệm thu, chuẩn hoá báo cáo.

---

### 11.2 Sản phẩm bàn giao (Deliverables)

1. **Báo cáo dự án** — theo đúng cấu trúc tài liệu này: problem definition, EDA, pipeline, feature, mô hình, đánh giá recall/calibration/fairness, explainability, ethics.
2. **Code pipeline tái lập được** — repository có README, seed cố định, requirements.txt/environment.yaml, một lệnh chạy lại toàn bộ từ raw OULAD → metrics.
3. **Experiment log đầy đủ** — mỗi run ghi: git commit hash, config JSON, seed, danh sách feature dùng, metric đầy đủ trên validation/test.
4. **Bảng so sánh model × week × metric** — 9 hàng (3 mô hình × 3 tuần) × các cột: AUC, recall@ngưỡng, precision, F2, ECE, ΔTPR, ΔFPR.
5. **Dashboard cảnh báo mẫu** — giao diện danh sách cảnh báo tuần 3/5/7, mỗi cảnh báo gồm: risk score, top-k SHAP factor, nhãn hành động đề xuất (kiểm tra, liên hệ cố vấn), không nhãn năng lực.
6. **Tài liệu vận hành (runbook)** — cách chạy pipeline, cách sinh snapshot mới, cách cập nhật ngưỡng, quy trình khi drift.
7. **Kế hoạch monitoring** — chỉ số theo dõi, tần suất, điều kiện kích hoạt retrain.

---

### 11.3 Tiêu chí nghiệm thu (Acceptance Criteria)

Dự án được nghiệm thu khi hội đủ các điều kiện sau:

1. **Recall nhóm risk đạt ngưỡng đã công bố trước** ở cả 3 tuần snapshot. Ngưỡng được công bố trong problem definition (ví dụ: recall ≥ 0.70 ở tuần 5 và ≥ 0.80 ở tuần 7) và đo trên held-out test set, không điều chỉnh sau khi nhìn kết quả test.
2. **ECE < ngưỡng sau calibration** (ví dụ ECE < 0.05 trên test set), kèm reliability diagram trước/sau calibration và mô tả phương pháp (Platt scaling hoặc isotonic regression).
3. **Chênh lệch equalized odds giữa các nhóm được báo cáo kèm biện pháp giảm** — ΔTPR và ΔFPR so sánh giữa các nhóm nhạy cảm (ví dụ theo IMD band hoặc disability) được đo lường, báo cáo minh bạch kèm biện pháp giảm (reweighting, threshold điều chỉnh theo nhóm nếu biện minh được).
4. **Mọi cảnh báo kèm giải thích SHAP khớp dữ liệu** — với mọi sinh viên trong danh sách cảnh báo, top-k SHAP factors hiển thị phải khớp giá trị feature thực tế của sinh viên đó (kiểm tra bằng spot-check 10 sinh viên ngẫu nhiên).
5. **Không feature tương lai (đã audit)** — leakage audit được thực hiện và có bằng chứng: code pipeline điều kiện `date <= t*7`, trained-model probe không phát hiện AUC bất thường.
6. **Tài liệu ngưỡng và trade-off đầy đủ** — báo cáo phân tích precision-recall trade-off, lý do chọn ngưỡng, tác động của false positive (giảng viên quá tải) vs false negative (sinh viên không được hỗ trợ).

---

### 11.4 Tự đánh giá theo nguyên tắc hệ thống (Self-Assessment)

Phản chiếu Six Principles + Thirteen Quantitative Principles (Vol. 2, Ch. 17) vào bài học dự án:

**1. Measure everything (Đo lường tất cả):** Không thể tối ưu điều không đo được. Trong dự án này, ta đo recall/calibration/fairness **trước** khi chọn model cuối cùng — quyết định chọn model dựa trên phép đo đầy đủ, không dựa vào "model nào AUC cao hơn". Cũng đo data quality (Veracity audit tuần 3–4) trước khi đầu tư vào mô hình.

**2. Optimize the bottleneck (Tối ưu điểm nghẽn):** Theo Iron Law (T = Data_movement + Compute + Overhead), cần xác định đâu là nghẽn thực sự. Trong dự án nhỏ này, compute không phải nghẽn — data quality và feature design mới là nghẽn. Nếu recall thấp, cần kiểm tra data trước khi đổi thuật toán.

**3. Design for failure (Thiết kế cho thất bại):** Dự án phải hoạt động khi gặp cohort mới (module-presentation chưa từng thấy), dữ liệu thiếu (sinh viên không có điểm quá trình ở tuần 3), hoặc phân phối mới. Thiết kế fallback: nếu pipeline gặp sinh viên thiếu feature → dùng mô hình tuần sớm hơn hoặc gán missing indicator thay vì crash.

**4. Failure as the default (Thất bại là mặc định):** Hiệu năng mô hình sẽ degrade theo kỳ — sinh viên thay đổi, cấu trúc môn thay đổi. Giả định drift là chắc chắn xảy ra, không phải ngoại lệ. Monitoring plan (tuần 10) và lịch retrain theo kỳ chính là cách institutionalize giả định này.

**5. Data-centric (Dữ liệu là trung tâm):** Feature tốt > đổi thuật toán. Kinh nghiệm từ chuỗi 9 cấu hình: cải thiện feature (slope activity, số assignment trễ) thường tăng recall nhiều hơn so với chuyển từ logistic sang boosting.

**6. Govern continuously (Quản trị liên tục):** Fairness không phải kiểm tra một lần cuối kỳ — cần đo mỗi kỳ, mỗi lần retrain. Equalized odds gap có thể thay đổi sau retrain; quy trình monitoring phải bao gồm fairness check định kỳ, không chỉ accuracy check.

**Bài học rút ra cho sinh viên:** Thành công của hệ thống cảnh báo sớm không nằm ở AUC cao nhất, mà ở việc hệ thống có đáng tin để giảng viên hành động — calibrated, fair, explainable, và không làm hại sinh viên bằng nhãn sai.

---

# 12. Phụ lục (Appendices)

Phần phụ lục cung cấp tài liệu tra cứu nhanh, mẫu code chuẩn cho các bước rủi ro cao nhất trong pipeline, và bản đồ tham chiếu tới tài liệu gốc. Các phụ lục được thiết kế để kỹ sư triển khai (deployment engineer) và giảng viên/điều phối viên có thể tra cứu mà không cần đọc lại toàn bộ tài liệu chính.

---

## 12.1. Phụ lục A — Sổ tay dữ liệu và metric

### A.1. OULAD: tổng quan và 7 bảng dữ liệu

**Open University Learning Analytics Dataset (OULAD)** là bộ dữ liệu mở của Open University (Anh), gồm ~32.592 sinh viên, 22 mód học (module-presentation), ~10 triệu dòng log tương tác VLE. Dữ liệu đã anonymized — sinh viên được mã hóa định danh `id_student`, không chứa thông tin nhận diện cá nhân, phù hợp cho nghiên cứu và phát triển hệ thống cảnh báo sớm.

OULAD gồm **7 bảng quan hệ**:

| # | Bảng | Khóa chính | Vai trò trong hệ thống cảnh báo |
|---|------|-----------|----------------------------------|
| 1 | `courses` | `code_module`, `code_presentation` | Danh sách 22 module-presentation; xác định phạm vi cohort |
| 2 | `students` (studentInfo) | `id_student`, `code_module`, `code_presentation` | Thông tin nhân khẩu học anonymized: `gender`, `region`, `highest_education`, `imd_band` (chỉ số thiếu hụt kinh tế-xã hội), `age_band`, `disability`; **`final_result`** là nhãn gốc (Pass/Fail/Withdrawn/Distinction) |
| 3 | `studentRegistration` | `id_student`, `code_module`, `code_presentation` | `date_registration`, `date_unregistration` — thời điểm đăng ký/rút tên; dùng để lọc cohort hợp lệ |
| 4 | `assessments` | `id_assessment` | Mỗi bài kiểm tra có `assessment_type` (TMA/CMA/Exam), `date` (mốc trong khóa, đơn vị: số ngày tính từ ngày bắt đầu module), `weight` |
| 5 | `studentAssessment` | `id_assessment`, `id_student` | Điểm `score` (0–100) và `date_submitted` — nguồn của feature "điểm quá trình" và "thời điểm nộp bài" |
| 6 | `vle` | `id_site` | Phân loại tài liệu VLE: `activity_type` (resource/oucontent/url/quiz/forum…), `week_from`, `week_to` |
| 7 | `studentVle` | `id_student`, `id_site`, `date` | Số lần click `sum_click` mỗi ngày trên mỗi site — nguồn của feature "tương tác LMS theo tuần" |

**Nguyên tắc đọc mốc thời gian:** mọi cột `date` trong OULAD là số ngày tương đối so với ngày bắt đầu module (ngày 0). Do đó "tuần 3" của module = các sự kiện có `date` thuộc [0, 21]. Đây là nền tảng để xây snapshot theo tuần (xem Phụ lục B.1).

**Chuyển nhãn:** nhãn huấn luyện cho dự đoán sớm: `y = 1` nếu `final_result ∈ {Fail, Withdrawn}`, `y = 0` nếu `{Pass, Distinction}`. Lưu ý: sinh viên rút tên trước tuần dự đoán (ví dụ `date_unregistration < 21` khi dự đoán tuần 3) phải được **loại khỏi cohort** — việc giữ lại sẽ tạo leakage và đánh giá sai lệch (số liệu Withdrawn trội).

**Khuyến nghị Veracity (Four Pillars, V1 Ch.4):** kiểm tra chất lượng dữ liệu trước khi xây feature: (i) ~2–3% dòng `studentAssessment` thiếu `score` (Withdrawn chưa nộp bài) — phải mã hóa thiếu hụt một cách tường minh (missing indicator), không điền ngầm; (ii) `imd_band` và `disability` có một số giá trị thiếu — chỉ dùng làm thuộc tính fairness subgroup, không phải feature dự đoán, để tránh phân biệt gián tiếp (proxy discrimination); (iii) một số bài assessment có `date` = NaN (không công bố) — xử lý bằng logic riêng, không được điền giá trị giả.

### A.2. Phương trình metric

**(1) Expected Calibration Error (ECE)** — đo sai lệch giữa độ tin cậy và độ chính xác của xác suất dự đoán. Chia tập kiểm thử thành $B$ bucket theo xác suất dự đoán:

$$\text{ECE} = \sum_{b=1}^{B} \frac{n_b}{N} \left| \text{acc}(b) - \text{conf}(b) \right|$$

trong đó $n_b$ là số mẫu trong bucket $b$, $\text{acc}(b)$ là tỷ lệ nhãn dương thực tế trong bucket, $\text{conf}(b)$ là xác suất dự đoán trung bình trong bucket. ECE = 0 nghĩa là mô hình hoàn toàn được hiệu chuẩn. Với hệ cảnh báo, dùng **B = 10 bucket đều nhau** [0.0–0.1, …, 0.9–1.0]. Đề xuất ngưỡng chấp nhận: **ECE ≤ 0.05** ở tầng cảnh báo, vì giảng viên cần tin con số "risk = 0.74" là xác suất thật, không phải điểm số tùy ý. Ngoài ECE, báo cáo thêm **MCE** (maximum calibration error) — sai lệch lớn nhất trên một bucket — vì một bucket lệch mạnh có thể gây quyết định sai ở đúng vùng ngưỡng.

**(2) Brier Score** — hàm mất mát proper scoring đo chất lượng xác suất toàn phần:

$$\text{BS} = \frac{1}{N} \sum_{i=1}^{N} (p_i - y_i)^2$$

trong đó $p_i$ là xác suất dự đoán, $y_i \in \{0, 1\}$ là nhãn thực. BS ∈ [0, 1]; càng nhỏ càng tốt (BS = 0.25 tương đương dự đoán ngẫu nhiên p = 0.5). **Brier Skill Score** so với baseline:

$$\text{BSS} = 1 - \frac{\text{BS}_{\text{model}}}{\text{BS}_{\text{baseline}}}$$

Baseline nên dùng tần suất cơ sở của nhóm rủi ro trong cohort (base rate). Luôn báo cáo BSS cùng BS để biết mô hình hơn bao nhiêu so với việc chỉ dùng prior. Ưu điểm của Brier/ECE so với AUC ở ngữ cảnh này: chúng đánh giá *xác suất* — thứ mà quyết định hỗ trợ của giảng viên dựa trên — chứ không chỉ thứ tự xếp hạng.

**(3) Demographic Parity (Parity of Positive Predictions)** — tỷ lệ dự đoán dương (cảnh báo) bằng nhau giữa các nhóm:

$$\text{DP gap} = \max_{g} \, \mathbb{E}[\hat{Y} \mid A = g] \; - \; \min_{g} \, \mathbb{E}[\hat{Y} \mid A = g]$$

với $\hat{Y} = \mathbb{1}[f(x) > \tau]$ và $A$ là thuộc tính nhóm (ví dụ `imd_band`, `highest_education`, `disability`). DP gap = 0 nghĩa là tỷ lệ cảnh báo bằng nhau. **Lưu ý quan trọng:** parity tuyệt đối không phải mục tiêu mặc định — nếu tỷ lệ rủi ro thực khác nhau giữa nhóm, ép parity tuyệt đối sẽ làm sai lệch recall. Dùng DP gap như *chỉ số chẩn đoán cần giải thích*, kèm đánh giá xem khác biệt bắt nguồn từ thực trạng hay từ mô hình (xem 8.x về fairness). Tương tự, báo cáo ** selection rate** từng nhóm để diễn giải DP theo cách giảng viên hiểu được.

**(4) Equalized Odds** — đòi hỏi TPR và FPR bằng nhau giữa các nhóm:

$$\text{TPR}_g = \mathbb{E}[\hat{Y} \mid A = g, Y = 1], \qquad \text{FPR}_g = \mathbb{E}[\hat{Y} \mid A = g, Y = 0]$$

$$\text{EO gap} = \max\Big( \max_g \text{TPR}_g - \min_g \text{TPR}_g, \; \; \max_g \text{FPR}_g - \min_g \text{FPR}_g \Big)$$

trong hệ cảnh báo, **TPR theo nhóm chính là recall của nhóm risk** — metric ưu tiên cao nhất theo yêu cầu đề tài — còn FPR theo nhóm đo gánh nặng cảnh báo sai trên sinh viên không rủi ro. EO gap gần 0 nghĩa là hệ thống "cảnh báo đúng người" với chất lượng đồng đều giữa các nhóm. Đề xuất ngưỡng báo động: |TPR chênh lệch| > 5 điểm phần trăm giữa bất kỳ hai nhóm `imd_band` cần điều tra và ghi vào fairness register.

**(5) Các công thức hỗ trợ cần báo cáo kèm:**

- **Recall nhóm rủi ro (sensitivity):** $\text{Recall}_g = \frac{TP_g}{TP_g + FN_g}$ — sinh viên thực sự rủi ro mà hệ thống bỏ sót là tổn thất lớn nhất (FN = mất cơ hội can thiệp sớm).
- **Precision @ k:** dùng khi giảng viên chỉ xử lý được tối đa k cảnh báo mỗi tuần — sắp xếp theo xác suất giảm dần và đo precision trong top-k.
- **Precision–Recall AUC:** phù hợp hơn ROC-AUC vì nhãn không cân bằng (Fail+Withdrawn thường chiếm ~40–50% trong OULAD nhưng tỷ lệ này thay đổi theo module).

### A.3. Cách đọc reliability diagram

Reliability diagram (biểu đồ độ tin cậy) là hình ảnh hóa của ECE:

1. **Trục hoành:** xác suất dự đoán trung bình trong mỗi bucket (conf).
2. **Trục tung:** tần suất nhãn dương thực tế trong bucket (empirical frequency).
3. **Đường chéo y = x:** đường hiệu chuẩn hoàn hảo. Điểm nằm trên đường chéo nghĩa là xác suất "trung thực"; điểm nằm trên đường chdiagonal phía dưới nghĩa là **overconfident** (mô hình nói 0.9 nhưng thực tế chỉ 0.6 dương); phía trên nghĩa là underconfident.
4. **Histogram phụ (thường vẽ dưới hoặc cạnh):** phân phối xác suất dự đoán — cho biết mật độ mẫu ở mỗi bucket, quan trọng vì một bucket có 3 mẫu dù lệch mạnh cũng không đáng lo bằng bucket dày đặc.

**Quy trình đánh giá 5 bước khi đọc diagram:**
- Bước 1: kiểm tra dải quan tâm quanh ngưỡng cảnh báo (ví dụ 0.5–0.8). Sai lệch ở dải này tác động trực tiếp quyết định của giảng viên, sai lệch ở 0.0–0.2 ít hậu quả.
- Bước 2: so sánh diagram giữa ba mô hình (logistic / tree boosting / time-aware). Logistic thường tốt calibration sẵn; boosting thường overconfident và cần Platt scaling hoặc isotonic regression.
- Bước 3: vẽ diagram **riêng cho từng nhóm fairness** (`imd_band`, `highest_education`). Calibration chênh lệch theo nhóm là hình thức thiên vị tinh vi: cùng con số 0.7 có thể mang ý nghĩa khác nhau giữa các nhóm.
- Bước 4: sau khi áp dụng hiệu chuẩn, vẽ lại diagram trên tập hiệu chuẩn **riêng** (không dùng lại tập fit isotonic) để tránh đánh giá lạc quan giả.
- Bước 5: đối chiếu ECE/MCE số với hình — số ECE 0.03 nhưng diagram lệch hẳn vùng ngưỡng là dấu hiệu chọn bucket chưa phù hợp.

**Tương ứng với OULAD:** sau hiệu chỉnh, kỳ vọng ví dụ minh họa "tuần 5 risk = 0.74" nghĩa là trong các ca lịch sử có xác suất ~0.74, khoảng 74% thực sự rơi vào Fail/Withdrawn — thông tin này cần được trình bày kèm mỗi cảnh báo để giảng viên hiểu đúng ngữ nghĩa xác suất, tránh diễn giải 0.74 như "74% chăng năng lực".

### A.4. Hướng dẫn dùng SHAP cho logistic và tree boosting

SHAP (SHapley Additive exPlanations) tính đóng góp của từng feature vào chênh lệch giữa dự đoán của một ca và giá trị kỳ vọng cơ sở:

$$\phi_i = \sum_{S \subseteq F \setminus \{i\}} \frac{|S|!\,(|F|-|S|-1)!}{|F|!} \Big[ f(S \cup \{i\}) - f(S) \Big]$$

với ràng buộc cộng thêm $\sum_i \phi_i = f(x) - \mathbb{E}[f(X)]$. Trong ngữ cảnh hệ cảnh báo: $\phi_i > 0$ đẩy xác suất rủi ro lên, $\phi_i < 0$ kéo xuống.

**Với logistic regression:**
- Logistic gần tuyến tính nên dùng **LinearExplainer** hoặc tự tính: với coefficient $\beta_i$ và giá trị chuẩn hóa $z_i$, đóng góp xấp xỉ $\beta_i z_i$ cho logit. SHAP của linear model có giải tích chính xác và chạy gần như tức thời.
- Diễn giải thẳng: "hệ số của `late_submissions_w1_5` = +0.8 (logit) → mỗi lần nộp trễ thêm làm tăng log-odds rủi ro 0.8, tương đương odds × e^0.8 ≈ 2.2".
- Ưu điểm minh bạch cấu trúc: logistic + SHAP là cặp baseline giải thích được từ đầu tới cuối, phù hợp làm chuẩn đối chiếu (reference) cho boosting.

**Với tree boosting (XGBoost/LightGBM/CatBoost):**
- Dùng **TreeExplainer** — tính SHAP chính xác trên cấu trúc cây trong thời gian đa thức, không cần xấp xỉ sampling. Đây là lựa chọn mặc định.
- Kiểm tra `model_output` = "probability" (không phải raw margin) để giá trị SHAP có cùng thang với xác suất cảnh báo mà giảng viên thấy.
- Với feature tuần (sum_click tuần 1–3), TreeExplainer tự phát hiện tương tác phi tuyến (ví dụ: click thấp chỉ nguy hiểm khi điểm TMA cũng thấp) — điểm mà logistic không thể hiện.

**Quy trình dùng SHAP đúng cách trong pipeline cảnh báo:**
1. **Tính SHAP cho từng ca cảnh báo** (local explanation) — không chỉ aggregate toàn cục. Mỗi cảnh báo gửi đi kèm top-5 đóng góp dương lớn nhất, ví dụ: "giảm VLE activity tuần 4 (−60% so với trung bình cohort, φ = +0.21), trễ 2 bài TMA (φ = +0.18)".
2. **Diễn giải theo hướng hành động (actionable), không gắn nhãn năng lực:** mô tả *hành vi quan sát được* (số click, ngày nộp, điểm) — không phải suy đoán về đặc điểm cá nhân. Cấm sử dụng SHAP để tạo câu kiểu "sinh viên này thiếu tự kỷ luật"; chỉ dùng dữ kiện hành vi: "hoạt động VLE giảm", "nộp sau hạn 5 và 7 ngày".
3. **Kiểm tra tính nhất quán giải thích giữa các nhóm:** so sánh phân phối SHAP theo `imd_band`. Nếu feature `region` hoặc feature proxy (số click thấp do thiếu hạ tầng mạng ở một region) chiếm đóng góp chính cho một nhóm, đó là tín hiệu cần đưa vào fairness register và xem xét loại feature proxy.
4. **Ràng buộc kỹ thuật:** tính SHAP đúng trên **cùng snapshot point-in-time đã dùng khi huấn luyện** — giải thích trên feature hiện tại của một mô hình cũ tạo ra diễn giải sai (serving-skew của chính phần giải thích).
5. **Giới hạn về mặt trách nhiệm:** SHAP giải thích *cơ chế của mô hình*, không chứng minh *quan hệ nhân quả*. Câu cảnh báo phải dùng ngôn ngữ tương quan hỗ trợ quyết định ("hệ thống ghi nhận các tín hiệu thường đi kèm kết quả kém, đề xuất giảng viên kiểm tra"), tuyệt đối không dùng SHAP như "bằng chứng" năng lực sinh viên.

---

## 12.2. Phụ lục B — Mẫu code và template

Các template dưới đây tương ứng với **các bước rủi ro cao nhất** trong pipeline (leakage, chia dữ liệu sai, ngưỡng thiên vị) — nơi lỗi thường không báo lỗi runtime nhưng làm hỏng toàn bộ kết quả. Mỗi template có comment đánh dấu kiểm chứng (assertion) bắt buộc giữ lại khi sản phẩm hóa.

### B.1. Point-in-time snapshot builder (ngăn leakage đặc trưng tương lai)

**Bài toán:** tại tuần dự đoán $w \in \{3, 5, 7\}$, chỉ được dùng dữ liệu tồn tại *tại thời điểm đó*. Feature nào cần thông tin sau tuần $w$ (điểm bài nộp chưa chấm, tổng click toàn khóa) là leakage. Đây là hiện thân trực tiếp của yêu cầu "không dùng feature tương lai" của đề tài, và là kiểm chứng quan trọng nhất toàn dự án.

```python
import pandas as pd

def build_point_in_time_snapshot(student_vle, assessments, student_assessment,
                                 student_info, week: int) -> pd.DataFrame:
    """
    Xây ma trận feature W_KW (w недели * 7 ngày) — chỉ dùng dữ liệu
    có ngày <= week * 7 kể từ ngày bắt đầu module (date 0 của OULAD).
    Áp cho mọi mốc dự đoán: week ∈ {3, 5, 7}.
    """
    cutoff_day = week * 7

    # 1) Tương tác VLE: chỉ giữ log trước cutoff
    sv = student_vle[student_vle["date"] <= cutoff_day].copy()
    sv["week_bin"] = sv["date"] // 7                     # gom theo tuần
    vle_feats = sv.groupby(
        ["id_student", "code_module", "code_presentation", "week_bin"]
    )["sum_click"].sum().unstack(fill_value=0)
    # chuẩn tên cột tường minh: clicks_w0 ... clicks_w{week-1}
    vle_feats.columns = [f"clicks_w{int(c)}" for c in vle_feats.columns]

    # 2) Điểm quá trình: chỉ bài assessment có ngày scheduled <= cutoff
    #    VÀ đã nộp (date_submitted <= cutoff). Bài chưa nộp/ chưa chấm
    #    -> missing indicator, KHÔNG điền ngầm.
    valid_asmts = assessments[
        (assessments["date"] <= cutoff_day)
    ][["id_assessment", "weight"]]
    sa = (student_assessment.merge(valid_asmts, on="id_assessment", how="inner"))
    sa = sa[sa["date_submitted"] <= cutoff_day]
    sa["late_days"] = (sa["date_submitted"]
                       - sa["date"].map(dict(zip(assessments["id_assessment"],
                                                assessments["date"]))))
    sa["late"] = (sa["late_days"] > 0).astype(int)
    grade_feats = sa.groupby(
        ["id_student", "code_module", "code_presentation"]
    ).agg(grade_mean=("score", "mean"),
          late_count=("late", "sum"),
          late_mean_days=("late_days", "mean")).reset_index()

    # Bài hợp lệ nhưng sinh viên chưa nộp -> đếm thành n_missing
    ...
    snapshot = vle_feats.join(grade_feats, how="outer")
    # 3) Lọc cohort hợp lệ: đã đăng ký và CHƯA rút tên trước cutoff
    reg = student_registration[
        (student_registration["date_registration"].fillna(-999) <= cutoff_day)
        & (student_registration["date_unregistration"]
             .isna() | (student_registration["date_unregistration"] > cutoff_day))
    ]
    snapshot = snapshot.merge(reg[["id_student", "code_module",
                                   "code_presentation"]], how="inner")
    # Kiểm chứng bắt buộc: không tồn tại feature chứa dữ liệu sau cutoff
    assert (sv["date"] <= cutoff_day).all()
    return snapshot.reset_index()
```

**Kiểm chứng leakage bổ sung (thủ công, mỗi lần đổi feature):** hỏi từng feature "giá trị này có biết được vào cuối tuần $w$ không?" — nếu trả lời "chỉ biết sau khi khóa học kết thúc" thì loại. Ví dụ kinh điển trong OULAD: `final_result`-derived features, tổng click cả module, số bài đã nộp của *cả khóa*.

### B.2. Leakage audit — kiểm tra tự động trước mỗi lần huấn luyện

```python
from sklearn.feature_selection import mutual_info_classif

def leakage_audit(X_train, feature_cols, y_train, week: int,
                  future_suffixes=("_full", "_final", "_outcome")):
    """
    3 lớp kiểm tra:
    (1) tên feature chứa dấu hiệu dùng toàn khóa học;
    (2) MI(feature, label) bất thường cao — đặc trưng leakage thường
        cho thông tin gần hoàn hảo về nhãn;
    (3) kiểm tra schema point-in-time (cột phải sinh từ cutoff duy nhất).
    """
    flagged = []
    # (1) audit theo tên
    flagged += [c for c in feature_cols
                if any(s in c for s in future_suffixes)]

    # (2) audit theo thông tin tương hỗ
    mi = mutual_info_classif(X_train[feature_cols].fillna(-1), y_train,
                             discrete_features="auto", random_state=0)
    for c, m in zip(feature_cols, mi):
        if m > 0.5:                       # ngưỡng cảnh báo — cần xác minh tay
            flagged.append((c, round(m, 3)))

    # (3) audit schema: snapshot tuần w không được có cột tuần >= w
    bad_week_cols = [c for c in feature_cols
                     if c.startswith("clicks_w")
                     and int(c.split("_w")[1]) >= week]
    assert not bad_week_cols, f"Feature tương lai phát hiện: {bad_week_cols}"
    return flagged
```

Nguyên tắc (ML Workflow, V1 Ch.3): **mọi thí nghiệm đều chạy leakage audit trước** — một ca leakage duy nhất đủ để làm mất hiệu lực toàn bộ báo cáo so sánh mô hình.

### B.3. Group-aware temporal split (chia dữ liệu theo thời gian, có ý thức nhóm)

Chia ngẫu nhiên theo sinh viên là **lỗi phương pháp** ở đây: (i) các presentation khác nhau là các "lần triển khai" khác nhau về thời gian — đánh giá phải mô phỏng việc dự báo module tương lai từ module quá khứ; (ii) cần kiểm soát phân bổ nhóm `imd_band`/`highest_education` để chênh lệch metric không bắt nguồn từ sự không cân bằng mẫu.

```python
def group_temporal_split(students_df, test_presentations=("2014J",),
                         val_presentations=("2014B",)):
    """
    Chuẩn OULAD: train trên các presentation 2013B/2013J,
    validate trên 2014B, test trên 2014J (module sau theo thời gian).
    Đồng thời kiểm tra phân phối nhóm giữa các split.
    """
    pres = students_df["code_presentation"]
    splits = {"train": students_df[pres < "2014B"],      # 2013B, 2013J
              "val":   students_df[pres.isin(val_presentations)],
              "test":  students_df[pres.isin(test_presentations)]}

    # Kiểm chứng phân phối nhóm: chênh lệch tỷ lệ nhóm quá lớn
    # -> metric group không so sánh được trực tiếp
    for attr in ("imd_band", "highest_education", "disability"):
        base = splits["train"][attr].value_counts(normalize=True)
        for name in ("val", "test"):
            other = splits[name][attr].value_counts(normalize=True)
            delta = (base.subtract(other, fill_value=0)).abs().max()
            assert delta < 0.10, (
                f"Phân phối {attr} lệch {delta:.2f} giữa train/{name} — "
                f"báo cáo kèm caveat khi diễn giải fairness.")
    return splits
```

Lý do bắt buộc chia theo thời gian: hệ thống thật sẽ được huấn luyện trên dữ liệu quá khứ và dự đoán khóa *sắp tới*; chia ngẫu nhiên cho kết quả lạc quan giả do cùng một phân phối cohort lẫn vào cả train và test (khái niệm concept drift giữa các presentation, xem V2 Ch.14). Nếu số lượng presentation hạn chế, dùng **leave-one-presentation-out** và báo cáo khoảng dao động (min–max) thay vì một số duy nhất.

### B.4. Chọn ngưỡng theo parity (threshold selection)

```python
import numpy as np

def select_threshold_by_parity(y_true, p_pred, group, target_recall=0.75,
                               max_tpr_gap=0.05, grid=np.arange(0.20, 0.81, 0.01)):
    """
    Quét ngưỡng toàn cục, tại mỗi ngưỡng tính:
      - recall tổng và recall từng nhóm;
      - TPR gap (max - min giữa các nhóm).
    Chọn ngưỡng có recall tổng >= target_recall
    và TPR gap <= max_tpr_gap; ưu tiên recall cao nhất.
    Trả về: ngưỡng, recall nhóm, TPR gap (đưa vào báo cáo fairness).
    """
    best = None
    for tau in grid:
        yhat = (p_pred >= tau).astype(int)
        rec_groups, tpr_vals = {}, {}
        for g in np.unique(group):
            m = group == g
            tp = ((yhat[m] == 1) & (y_true[m] == 1)).sum()
            rec_groups[g] = tp / max(1, (y_true[m] == 1)).sum()
            tpr_vals[g] = rec_groups[g]
        tpr_gap = max(tpr_vals.values()) - min(tpr_vals.values())
        recall_total = (yhat[y_true == 1] == 1).mean()
        if recall_total >= target_recall and tpr_gap <= max_tpr_gap:
            if best is None or recall_total > best["recall_total"]:
                best = {"tau": float(tau), "recall_total": recall_total,
                        "recall_by_group": rec_groups, "tpr_gap": tpr_gap}
    assert best is not None, (
        "Không có ngưỡng thỏa ràng buộc parity — nới target_recall "
        "hoặc dùng per-group threshold (B.5) sau khi đã ghi nhận rủi ro.")
    return best
```

### B.5. Per-group threshold post-processing (hậu xử theo từng nhóm)

Khi không có ngưỡng toàn cục nào thỏa cả recall và parity, có thể dùng ngưỡng riêng cho từng nhóm để cân bằng TPR (tương tự kỹ thuật post-processing trong V2 Ch.16). **Điều kiện ràng buộc trách nhiệm trước khi dùng:**
1. Ghi rõ trong fairness register và tài liệu hệ thống rằng hệ thống dùng ngưỡng khác nhau theo nhóm — minh bạch với giảng viên người dùng, không ẩn.
2. Chỉ áp trên các nhóm có đủ dữ liệu hiệu chỉnh (mỗi nhóm ≥ 100 mẫu trong tập val); nhóm nhỏ dùng ngưỡng toàn cục kèm khoảng tin cậy rộng hơn.
3. Cập nhật định kỳ khi dữ liệu mới vào (drift), vì ngưỡng per-group dễ lỗi thời hơn ngưỡng toàn cục.

```python
def per_group_thresholds(y_val, p_val, group_val, target_tpr=0.75,
                         min_samples=100, fallback_tau=0.5):
    """
    Tìm ngưỡng từng nhóm để cùng đạt target_tpr (cân bằng TPR).
    Nhóm thiếu dữ liệu -> dùng fallback_tau (ngưỡng toàn cục).
    """
    thresholds, notes = {}, {}
    for g in np.unique(group_val):
        m = group_val == g
        if m.sum() < min_samples:
            thresholds[g] = fallback_tau
            notes[g] = f"fallback (n={int(m.sum())} < {min_samples})"
            continue
        y, p = y_val[m], p_val[m]
        taus = np.quantile(p, np.arange(0.05, 1.0, 0.01))
        best = fallback_tau
        for tau in sorted(taus, reverse=True):   # ưu tiên ngưỡng cao
            tpr = ((p >= tau) & (y == 1)).sum() / max(1, (y == 1)).sum()
            if tpr >= target_tpr:
                best = float(tau); break
        thresholds[g] = best
        notes[g] = "fit"
    return thresholds, notes
```

Kiểm chứng sau hậu xử: đo lại **FPR từng nhóm** trên tập test — per-group TPR cân bằng có thể làm FPR lệch; nếu FPR gap > 10 điểm phần trăm, ghi nhận ràng buộc và cân nhắc lại (trade-off giữa các định nghĩa fairness là bất khả kháng tổng quát — không thể thỏa mãn đồng thời mọi định nghĩa, cần lựa chọn có ghi lý do).

### B.6. SHAP explanation renderer (trình kết xuất giải thích cho cảnh báo)

```python
import shap

def render_alert_explanation(model, X_row, feature_names, snapshot_week,
                             cohort_stats, top_k=5):
    """
    Sinh nội dung giải thích cho MỘT cảnh báo, dùng đúng bộ
    point-in-time snapshot đã huấn luyện model.
    - cohort_stats: trung bình cohort tuần snapshot_week
      (để mô tả mức chênh lệch tương đối, không phán đoán cá nhân).
    - output dưới dạng JSON chuẩn gửi cho frontend cảnh báo.
    """
    explainer = shap.TreeExplainer(model, model_output="probability") \
        if hasattr(model, "get_booster") else shap.LinearExplainer(model, X_row)
    sv = explainer.shap_values(X_row)
    phi = sv[1] if isinstance(sv, list) else sv          # lớp dương
    order = phi.argsort()[::-1]
    reasons = []
    for i in order[:top_k]:
        fn, val, contrib = feature_names[i], X_row.iloc[0, i], float(phi[i])
        if contrib <= 0:    # chỉ trình bày lý do TĂNG rủi ro
            continue
        delta = ""          # so sánh tương đối với cohort khi có thống kê
        if fn in cohort_stats:
            mu = cohort_stats[fn]["mean"]
            if mu:
                pct = 100 * (val - mu) / abs(mu)
                delta = f" (so với trung bình cohort: {pct:+.0f}%)"
        reasons.append({
            "feature": fn, "value": float(val),
            "shap": round(contrib, 4), "context": delta})
    return {
        "snapshot_week": snapshot_week,
        "explanation": reasons,
        "disclaimer": (
            "Cảnh báo mang tính hỗ trợ, dựa trên tín hiệu hành vi "
            "quan sát được (hoạt động VLE, thời điểm nộp bài, điểm quá trình). "
            "Đây KHÔNG phải đánh giá năng lực cá nhân. Đề xuất giảng viên "
            "kiểm tra và trao đổi với sinh viên — không dùng để xử phạt.")}
```

**Ví dụ kết quả render (đối chiếu đề tài):**

```json
{
  "snapshot_week": 5,
  "student": "id_student=xxxxx (anonymized)",
  "risk_probability": 0.74,
  "explanation": [
    {"feature": "clicks_w4", "value": 6, "shap": 0.21,
     "context": " (so với trung bình cohort: -62%)"},
    {"feature": "late_count", "value": 2, "shap": 0.18,
     "context": " (so với trung bình cohort: +2 bài)"},
    {"feature": "grade_mean", "value": 48.5, "shap": 0.12,
     "context": " (so với trung bình cohort: -14%)"}
  ],
  "disclaimer": "Cảnh báo hỗ trợ, không gắn nhãn năng lực. Đề xuất giảng viên kiểm tra, không tự động xử phạt."
}
```

Câu trình bày tự nhiên tương ứng: *"Tuần 5, sinh viên có mức rủi ro 0.74 vì hoạt động VLE giảm ~62% so với trung bình cohort và đã nộp trễ 2 bài; đề nghị giảng viên chủ động kiểm tra và hỗ trợ, không dùng cảnh báo để xử phạt."*

**Template checklist triển khai (tóm tắt):**
- [ ] Snapshot builder chạy độc lập cho tuần 3, 5, 7 với assertion cutoff.
- [ ] Leakage audit trong CI: mỗi commit chạm feature đều chạy.
- [ ] Split theo presentation, kèm kiểm chứng phân phối nhóm.
- [ ] Ngưỡng chọn trên tập val theo parity; báo cáo recall từng nhóm trên test.
- [ ] Per-group threshold (nếu dùng) ghi rõ trong fairness register, kèm FPR re-audit.
- [ ] SHAP render kèm disclaimer đúng văn phong "hỗ trợ, không nhãn năng lực".
- [ ] Log toàn bộ: dữ liệu đầu vào (hash dataset), tham số, ngưỡng, kết quả nhóm — phục vụ tái lập và audit sau này (MLOps, V1 Ch.14).

---

## 12.3. Phụ lục C — Tài liệu tham chiếu

### C.1. Bản đồ chương sách tham chiếu theo phần của tài liệu

Tài liệu gốc: **Vijay Janapa Reddi, *Machine Learning Systems*, 2 tập, MIT Press (2027), giấy phép CC-BY-NC-ND.** Bản đồ dưới đây cho phép người đọc đi từ từng phần của tài liệu hướng dẫn này đến chương tương ứng trong sách gốc để đào sâu.

| Phần trong tài liệu này | Chương tham chiếu | Nội dung chính tra cứu |
|---|---|---|
| Phần dữ liệu OULAD, chất lượng và pipeline dữ liệu | **V1, Ch.4 — Data Engineering (pp. 107–168)** | **Four Pillars (Volume, Variety, Veracity, Velocity)**; data acquisition; pipeline architecture; data health monitoring — nền tảng cho mọi quyết định về xử lý OULAD (điền khuyết, audit Veracity, cohort filtering) |
| Quy trình tổng thể từ định nghĩa vấn đề đến giám sát | **V1, Ch.3 — ML Workflow (pp. 79–106)** | **ML Lifecycle 6 giai đoạn**; systems thinking — lý do mọi thay đổi feature phải được audit và tái đánh giá đầu-cuối |
| Lựa chọn kiến trúc/logistic/boosting/time-aware | **V1, Ch.6 — Network Architectures (pp. 225–286)** | **Architecture Selection Framework**; bảng so sánh pattern processing — cơ sở lý luận khi chọn mô hình tabular tuần so với mô hình chuỗi thời gian |
| Triển khai phục vụ cảnh báo (batch hằng tuần) | **V1, Ch.13 — Model Serving (pp. 685–738)** | Serving paradigm online/batch/streaming — hệ cảnh báo tuần thuộc dạng batch inference; load, latency, model versioning, rollback |
| CI/CD, giám sát, tracking thí nghiệm | **V1, Ch.14 — ML Operations (pp. 739–802)** và **V2, Ch.12 — ML Operations at Scale** | Technical debt ML; experiment tracking; monitoring/alerting; **MLOps Maturity Framework**; shadow deployment và canary khi đổi mô hình cảnh báo |
| Trách nhiệm kỹ sư, governance dữ liệu sinh viên | **V1, Ch.15 — Responsible Engineering (pp. 803–840)** | **Engineering Responsibility Gap**; responsible engineering checklist; data governance và compliance — trực tiếp áp dụng cho dữ liệu sinh viên anonymized |
| Drift giữa các presentation, tái huấn luyện | **V2, Ch.14 — Robust AI (Drift)** | Phân loại **covariate/prior/concept drift**; domain adaptation; **silent failure detection** — cơ sở cho giám sát chất lượng mô hình theo từng module-presentation mới |
| Fairness, calibration, giải thích SHAP | **V2, Ch.16 — Responsible AI** | **Demographic parity, equalized odds**, individual fairness; bias mitigation pre/in/post-processing (nguồn của per-group threshold trong B.5); **SHAP/LIME**; unlearning và privacy |
| Nguyên tắc vận hành tổng quát kết luận | **V2, Ch.17 — Conclusion (Six Principles)** | **Six Principles of Distributed ML Systems**: measure everything, optimize the bottleneck, design for failure, hide latency, coordinate explicitly, **govern continuously** — nguyên tắc "govern continuously" là tinh thần của fairness register và audit định kỳ trong tài liệu này |

### C.2. Nguồn dữ liệu

- **OULAD (Open University Learning Analytics Dataset):** https://research.stem.open.ac.uk/ouanalyse/dataset/
  - Nội dung: 7 bảng quan hệ như mô tả tại Phụ lục A.1; ~32.592 sinh viên, 22 module-presentation, log VLE chi tiết theo ngày.
  - Giấy phép và điều khoản sử dụng: kiểm tra tại trang dataset trước khi triển khai ngoài nghiên cứu nội bộ.
  - Tài liệu mô tả gốc: Kuzilek, Hlosta, Zdrahal — *Open University Learning Analytics dataset*, Scientific Data (2017), minh họa cách dựng feature điểm/nộp bài/VLE từ các bảng.

### C.3. Quy ước trích dẫn trong tài liệu

- Viết tắt: **V1** = *Machine Learning Systems: Introduction to Machine Learning Systems* (tập 1); **V2** = *Machine Learning Systems at Scale* (tập 2).
- Khi trích chương: `V1 Ch.4`, `V2 Ch.16` kèm số trang khi cần chính xác (ví dụ `V1 Ch.4, pp. 107–168`).
- Các framework thuộc sở hữu trí tuệ học thuật của sách gốc (Four Pillars, D-A-M, Five-Pillar, Six Principles…) khi dùng trong báo cáo dự án cần trích nguồn sách, không trình bày như sản phẩm của dự án.
- Mọi kết quả số trên OULAD cần ghi rõ: module-presentation dùng cho train/val/test, mốc tuần dự đoán (3/5/7), ngưỡng cảnh báo, và phiên bản snapshot builder — bảo đảm tính tái lập (reproducibility) theo thông lệ MLOps (V1 Ch.14).

---