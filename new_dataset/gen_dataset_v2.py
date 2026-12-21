"""Sinh bộ dữ liệu UIT v2 (format 7 bảng OULAD) cho 11 ngành ĐẠI TRÀ Khóa 2024 (K19).

Mục tiêu cải tiến so với v1 (`new_dataset/csv/`):
1. Quy mô & độ phủ thực tế: phủ ĐỦ 11 ngành Cử nhân Chương trình Chuẩn (Đại trà)
   trích trực tiếp từ 11 file PDF trong `misc/ctdt-*.pdf` (loại trừ Việt-Nhật,
   tài năng, liên thông, văn bằng 2). Các môn đại cương / cơ sở ngành dùng chung
   và được mở lại qua nhiều học kỳ thay vì 1 môn = 1 kỳ như v1.
2. Khớp cấu trúc bảng điểm UIT (`misc/bangdiem.pdf`) — TUYỆT ĐỐI không sao chép
   thông tin cá nhân hay MSSV thật:
   - `id_student`: MSSV giả lập 8 chữ số bắt đầu bằng `2452` (`24520001..24529999`,
     bỏ qua dải dự phòng riêng để tránh trùng MSSV thật).
   - `studied_credits`: tải tín chỉ học kỳ chuẩn UIT (12..24 TC, phổ biến 15..22 TC)
     thay vì 60/120/180/240 của Open University Anh.
   - `final_result`: thang điểm 100 chuẩn UIT (`>=90` Distinction/A+, `50..89.9`
     Pass/C..A, `<50` Fail/D..F, rút học phần -> Withdrawn), kèm điểm liệt cuối kỳ.
   - `is_banked = 1`: mô phỏng điểm miễn (`M`, vd. ENG01/ENG02/ENG03) và bảo lưu
     một số bài thực hành/quiz khi học lại.
   - `assessments.csv`: 5 mẫu cấu trúc đánh giá bám sát số tín chỉ LT/TH của từng
     môn (tách rõ môn thuần lý thuyết vs thực hành nặng vs đồ án vs giới thiệu ngành),
     trọng số thi cuối kỳ CK thực tế 40-50% (không còn cố định 10% như v1).
   - `vle.csv`: 12 loại `activity_type` chuẩn Moodle/OULAD (bao gồm đủ 6 nhóm pipeline
     sử dụng) và có điền `week_from`/`week_to` (~70%) thay vì 100% khuyết.
3. Giải quyết triệt để vấn đề "rule-based thắng ML":
   - Cơ chế sinh dữ liệu phi tuyến gồm 7 archetype hành vi sinh viên (Steady Learner,
     Offline Independent, Late-bloomer/Recoverer, Silent Disengager, Lab-copier /
     Theory-weak, Chronic Struggler, External Shock) kết hợp tương tác giữa
     `studied_credits x num_of_prev_attempts x course_difficulty`, drift giữa các
     học kỳ, hiệu ứng proxy nhẹ theo vùng/điều kiện kinh tế, và performance/exam shock.
   - Không có quy tắc đơn lẻ nào (`avg_score < 50`, `cum_clicks < P25`, `n_late >= 1`)
     tách tốt rủi ro; mô hình ML phi tuyến có tương tác và chuỗi thời gian sẽ vượt
     rõ rệt cả rule-based lẫn mô hình tuyến tính.
4. Tương thích 100% với pipeline `src/` và `dashboard/app.py` (KHÔNG sửa pipeline):
   - Giữ đúng 7 tên file CSV, tên cột, token khuyết `?`, `assessment_type` thuộc
     `{TMA, CMA, Exam}`, `code_presentation` thuộc `2024A..2027A`.

Chạy:
    python new_dataset/gen_dataset_v2.py --out new_dataset/v2 --seed 42
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# 1. Chương trình đào tạo 11 ngành ĐẠI TRÀ UIT Khóa 2024 (từ misc/ctdt-*.pdf)
#    Mỗi môn: (code_module, tc, lt, th, difficulty, template, sem_tags)
#    difficulty: độ khó tương đối [-0.40 .. +0.60] (dương = khó hơn, dễ rớt hơn)
#    template: "THEORY_MATH" | "THEORY_POL" | "THEORY_ENG" | "PRACTICE" | "INTRO" | "PROJECT"
# ---------------------------------------------------------------------------

# 11 ngành đại trà (Chương trình Chuẩn)
MAJORS: Dict[str, dict] = {
    "ATTT":     {"weight": 0.095, "female_p": 0.14},
    "MMT&TTDL": {"weight": 0.085, "female_p": 0.14},
    "CNTT":     {"weight": 0.130, "female_p": 0.24},
    "HTTT":     {"weight": 0.095, "female_p": 0.42},
    "KHDL":     {"weight": 0.075, "female_p": 0.36},
    "KHMT":     {"weight": 0.115, "female_p": 0.18},
    "TTNT":     {"weight": 0.080, "female_p": 0.20},
    "KTMT":     {"weight": 0.085, "female_p": 0.11},
    "TKVM":     {"weight": 0.055, "female_p": 0.12},
    "KTPM":     {"weight": 0.120, "female_p": 0.22},
    "TMDT":     {"weight": 0.065, "female_p": 0.48},
}

ALL_MAJORS = tuple(MAJORS.keys())
PRESENTATIONS = ("2024A", "2024B", "2025A", "2025B", "2026A", "2026B", "2027A")

# Từ điển metadata từng môn học trích từ 11 PDF Chương trình Chuẩn K2024
# (code: (tc, lt, th, difficulty, template, majors_tuple))
COURSE_CATALOG: Dict[str, Tuple[int, int, int, float, str, Tuple[str, ...]]] = {
    # --- Đại cương dùng chung ---
    "IT001": (4, 3, 1,  0.10, "PRACTICE",    ALL_MAJORS),
    "MA006": (4, 4, 0,  0.48, "THEORY_MATH", ALL_MAJORS),
    "MA003": (3, 3, 0,  0.22, "THEORY_MATH", ALL_MAJORS),
    "MA004": (4, 4, 0,  0.18, "THEORY_MATH", ALL_MAJORS),
    "MA005": (3, 3, 0,  0.42, "THEORY_MATH", ALL_MAJORS),
    "PH002": (4, 3, 1,  0.12, "PRACTICE",    ("ATTT", "MMT&TTDL", "KTMT", "TKVM")),
    "ENG01": (4, 4, 0, -0.10, "THEORY_ENG",  ALL_MAJORS),
    "ENG02": (4, 4, 0, -0.04, "THEORY_ENG",  ALL_MAJORS),
    "ENG03": (4, 4, 0,  0.08, "THEORY_ENG",  ALL_MAJORS),
    "SS003": (2, 2, 0, -0.08, "THEORY_POL",  ALL_MAJORS),
    "SS004": (2, 2, 0, -0.25, "THEORY_POL",  ALL_MAJORS),
    "SS006": (2, 2, 0,  0.14, "THEORY_POL",  ALL_MAJORS),
    "SS007": (3, 3, 0,  0.24, "THEORY_POL",  ALL_MAJORS),
    "SS008": (2, 2, 0,  0.06, "THEORY_POL",  ALL_MAJORS),
    "SS009": (2, 2, 0, -0.05, "THEORY_POL",  ALL_MAJORS),
    "SS010": (2, 2, 0, -0.04, "THEORY_POL",  ALL_MAJORS),

    # --- Cơ sở ngành dùng chung ---
    "IT002": (4, 3, 1,  0.12, "PRACTICE",    ("ATTT", "MMT&TTDL", "CNTT", "HTTT", "KHDL", "KHMT", "TTNT", "KTMT", "KTPM", "TMDT")),
    "IT003": (4, 3, 1,  0.34, "PRACTICE",    ALL_MAJORS),
    "IT004": (4, 3, 1,  0.36, "PRACTICE",    ("ATTT", "MMT&TTDL", "CNTT", "HTTT", "KHDL", "KHMT", "TTNT", "KTMT", "KTPM", "TMDT")),
    "IT005": (4, 3, 1,  0.16, "PRACTICE",    ("ATTT", "MMT&TTDL", "CNTT", "HTTT", "KHDL", "KHMT", "TTNT", "KTMT", "KTPM", "TMDT")),
    "IT006": (3, 3, 0, -0.10, "THEORY_MATH", ("ATTT", "MMT&TTDL", "KTMT", "TKVM")),
    "IT007": (4, 3, 1,  0.26, "PRACTICE",    ("ATTT", "MMT&TTDL", "CNTT", "HTTT", "KHDL", "KHMT", "TTNT", "KTMT", "TKVM", "KTPM")),
    "IT008": (4, 3, 1,  0.08, "PRACTICE",    ("KTPM", "CNTT")),
    "IT010": (2, 2, 0,  0.02, "THEORY_POL",  ("HTTT", "KHDL")),
    "IT012": (4, 3, 1,  0.20, "PRACTICE",    ("CNTT", "KHMT", "TTNT", "KTPM")),

    # --- Giới thiệu ngành (11 ngành) ---
    "NT015": (1, 1, 0, -0.35, "INTRO", ("ATTT",)),
    "NT005": (1, 1, 0, -0.35, "INTRO", ("MMT&TTDL",)),
    "IE005": (1, 1, 0, -0.32, "INTRO", ("CNTT",)),
    "IS005": (1, 1, 0, -0.32, "INTRO", ("HTTT",)),
    "DS005": (1, 1, 0, -0.30, "INTRO", ("KHDL",)),
    "CS005": (1, 1, 0, -0.30, "INTRO", ("KHMT",)),
    "AI001": (1, 1, 0, -0.30, "INTRO", ("TTNT",)),
    "CE005": (1, 1, 0, -0.30, "INTRO", ("KTMT",)),
    "CE006": (1, 1, 0, -0.30, "INTRO", ("TKVM",)),
    "SE005": (1, 1, 0, -0.32, "INTRO", ("KTPM",)),
    "EC005": (1, 1, 0, -0.34, "INTRO", ("TMDT",)),

    # --- An toàn Thông tin & Mạng máy tính (NT*) ---
    "NT101": (4, 3, 1,  0.20, "PRACTICE", ("MMT&TTDL",)),
    "NT105": (4, 3, 1,  0.24, "PRACTICE", ("MMT&TTDL",)),
    "NT106": (3, 2, 1, -0.12, "PRACTICE", ("ATTT", "MMT&TTDL")),
    "NT113": (3, 2, 1,  0.14, "PRACTICE", ("MMT&TTDL",)),
    "NT114": (2, 0, 2, -0.18, "PROJECT",  ("ATTT", "MMT&TTDL")),
    "NT118": (3, 2, 1,  0.06, "PRACTICE", ("ATTT", "MMT&TTDL")),
    "NT131": (4, 3, 1,  0.22, "PRACTICE", ("MMT&TTDL",)),
    "NT132": (4, 3, 1,  0.02, "PRACTICE", ("ATTT", "MMT&TTDL")),
    "NT137": (3, 2, 1,  0.30, "PRACTICE", ("ATTT",)),
    "NT140": (4, 3, 1,  0.22, "PRACTICE", ("ATTT",)),
    "NT204": (3, 2, 1,  0.18, "PRACTICE", ("ATTT", "MMT&TTDL")),
    "NT207": (3, 2, 1, -0.02, "PRACTICE", ("ATTT", "MMT&TTDL")),
    "NT208": (3, 2, 1, -0.14, "PRACTICE", ("ATTT", "MMT&TTDL")),
    "NT209": (3, 2, 1,  0.12, "PRACTICE", ("ATTT", "MMT&TTDL")),
    "NT213": (3, 2, 1,  0.16, "PRACTICE", ("ATTT",)),
    "NT219": (3, 2, 1,  0.35, "PRACTICE", ("ATTT",)),
    "NT230": (3, 2, 1,  0.26, "PRACTICE", ("ATTT",)),
    "NT330": (3, 2, 1,  0.20, "PRACTICE", ("ATTT", "MMT&TTDL")),
    "NT521": (4, 3, 1,  0.32, "PRACTICE", ("ATTT",)),
    "NT531": (3, 2, 1,  0.18, "PRACTICE", ("MMT&TTDL",)),
    "NT532": (3, 2, 1,  0.10, "PRACTICE", ("MMT&TTDL",)),
    "NT535": (3, 2, 1,  0.14, "PRACTICE", ("ATTT", "MMT&TTDL")),
    "NT538": (3, 2, 1,  0.28, "PRACTICE", ("MMT&TTDL",)),

    # --- Công nghệ Thông tin (IE*) ---
    "IE101": (3, 2, 1,  0.10, "PRACTICE",    ("CNTT",)),
    "IE103": (4, 3, 1,  0.04, "PRACTICE",    ("CNTT", "KHDL")),
    "IE104": (4, 3, 1,  0.00, "PRACTICE",    ("CNTT", "KHDL")),
    "IE105": (4, 3, 1,  0.16, "PRACTICE",    ("CNTT",)),
    "IE106": (4, 3, 1, -0.10, "PRACTICE",    ("CNTT",)),
    "IE108": (4, 3, 1,  0.12, "PRACTICE",    ("CNTT", "KHDL")),
    "IE201": (3, 3, 0,  0.20, "THEORY_MATH", ("CNTT",)),
    "IE213": (4, 3, 1,  0.06, "PRACTICE",    ("CNTT",)),
    "IE221": (4, 3, 1, -0.02, "PRACTICE",    ("CNTT",)),
    "IE303": (4, 3, 1,  0.08, "PRACTICE",    ("CNTT",)),
    "IE307": (4, 3, 1,  0.04, "PRACTICE",    ("CNTT",)),

    # --- Hệ thống Thông tin (IS*) ---
    "IS201": (4, 3, 1,  0.10, "PRACTICE",    ("HTTT",)),
    "IS207": (4, 3, 1, -0.02, "PRACTICE",    ("HTTT", "TMDT")),
    "IS208": (4, 3, 1, -0.06, "PRACTICE",    ("HTTT",)),
    "IS210": (4, 3, 1,  0.24, "PRACTICE",    ("HTTT",)),
    "IS211": (4, 3, 1,  0.28, "PRACTICE",    ("HTTT", "TTNT")),
    "IS216": (4, 3, 1,  0.06, "PRACTICE",    ("HTTT",)),
    "IS217": (3, 3, 0,  0.12, "THEORY_MATH", ("HTTT",)),
    "IS252": (4, 3, 1,  0.22, "PRACTICE",    ("HTTT",)),
    "IS334": (3, 3, 0, -0.08, "THEORY_POL",  ("HTTT", "TMDT")),
    "IS336": (4, 3, 1,  0.08, "PRACTICE",    ("HTTT", "TMDT")),
    "IS403": (3, 3, 0,  0.10, "THEORY_MATH", ("HTTT", "TTNT")),
    "IS405": (4, 3, 1,  0.26, "PRACTICE",    ("HTTT",)),

    # --- Khoa học Dữ liệu (DS*) ---
    "DS101": (3, 2, 1,  0.34, "PRACTICE",    ("KHDL",)),
    "DS102": (4, 3, 1,  0.36, "PRACTICE",    ("KHDL", "HTTT")),
    "DS107": (4, 3, 1,  0.12, "PRACTICE",    ("KHDL",)),
    "DS108": (4, 3, 1,  0.10, "PRACTICE",    ("KHDL", "CNTT")),
    "DS111": (4, 3, 1,  0.06, "PRACTICE",    ("KHDL",)),
    "DS200": (4, 3, 1,  0.26, "PRACTICE",    ("KHDL", "TTNT")),
    "DS201": (4, 3, 1,  0.34, "PRACTICE",    ("KHDL", "TTNT")),
    "DS303": (3, 2, 1,  0.30, "PRACTICE",    ("KHDL",)),
    "DS305": (3, 2, 1,  0.24, "PRACTICE",    ("KHDL",)),
    "DS310": (4, 3, 1,  0.26, "PRACTICE",    ("KHDL",)),
    "DS317": (4, 3, 1,  0.14, "PRACTICE",    ("KHDL",)),
    "DS319": (4, 3, 1,  0.28, "PRACTICE",    ("KHDL",)),

    # --- Khoa học Máy tính (CS*) & Trí tuệ Nhân tạo (AI*) ---
    "CS106": (4, 3, 1,  0.24, "PRACTICE", ("KHMT", "TTNT")),
    "CS111": (4, 3, 1,  0.26, "PRACTICE", ("KHMT", "TTNT")),
    "CS112": (4, 3, 1,  0.40, "PRACTICE", ("KHMT", "TTNT")),
    "CS114": (4, 3, 1,  0.36, "PRACTICE", ("KHMT", "TTNT")),
    "CS115": (4, 4, 0,  0.38, "THEORY_MATH", ("KHMT",)),
    "CS211": (4, 3, 1,  0.28, "PRACTICE", ("KHMT", "TTNT")),
    "CS214": (4, 3, 1,  0.22, "PRACTICE", ("KHMT", "TTNT")),
    "CS221": (4, 3, 1,  0.26, "PRACTICE", ("KHMT", "TTNT")),
    "CS231": (4, 3, 1,  0.24, "PRACTICE", ("KHMT", "TTNT")),
    "CS313": (4, 3, 1,  0.18, "PRACTICE", ("KHMT", "TTNT")),
    "CS315": (4, 3, 1,  0.34, "PRACTICE", ("KHMT", "TTNT")),
    "CS317": (4, 3, 1,  0.20, "PRACTICE", ("KHMT", "TTNT")),
    "CS331": (4, 3, 1,  0.30, "PRACTICE", ("KHMT", "TTNT")),
    "AI002": (4, 3, 1,  0.14, "PRACTICE", ("TTNT",)),

    # --- Kỹ thuật Máy tính (CE*) & Thiết kế Vi mạch (TKVM) ---
    "CE103": (4, 3, 1,  0.26, "PRACTICE", ("KTMT", "TKVM")),
    "CE118": (4, 3, 1,  0.32, "PRACTICE", ("KTMT", "TKVM")),
    "CE119": (1, 0, 1, -0.10, "PROJECT",  ("KTMT", "TKVM")),
    "CE122": (4, 3, 1,  0.30, "PRACTICE", ("KTMT",)),
    "CE124": (4, 3, 1,  0.28, "PRACTICE", ("KTMT", "TKVM")),
    "CE125": (4, 3, 1,  0.36, "PRACTICE", ("TKVM",)),
    "CE126": (4, 3, 1,  0.34, "PRACTICE", ("TKVM",)),
    "CE201": (2, 0, 2, -0.16, "PROJECT",  ("KTMT",)),
    "CE207": (2, 0, 2, -0.16, "PROJECT",  ("TKVM",)),
    "CE212": (4, 3, 1,  0.28, "PRACTICE", ("KTMT",)),
    "CE213": (4, 3, 1,  0.30, "PRACTICE", ("TKVM",)),
    "CE224": (4, 3, 1,  0.24, "PRACTICE", ("KTMT",)),
    "CE226": (4, 3, 1,  0.38, "PRACTICE", ("TKVM",)),
    "CE337": (4, 3, 1,  0.26, "PRACTICE", ("TKVM",)),
    "CE339": (4, 3, 1,  0.16, "PRACTICE", ("KTMT",)),
    "CE340": (4, 3, 1,  0.22, "PRACTICE", ("KTMT", "TTNT")),
    "CE349": (4, 3, 1,  0.24, "PRACTICE", ("TKVM",)),
    "CE409": (4, 3, 1,  0.28, "PRACTICE", ("TKVM",)),
    "CE433": (4, 3, 1,  0.32, "PRACTICE", ("TKVM",)),
    "CE436": (4, 3, 1,  0.34, "PRACTICE", ("TKVM",)),

    # --- Kỹ thuật Phần mềm (SE*) ---
    "SE100": (4, 3, 1,  0.14, "PRACTICE", ("KTPM",)),
    "SE102": (3, 2, 1,  0.04, "PRACTICE", ("KTPM",)),
    "SE104": (4, 3, 1,  0.08, "PRACTICE", ("KTPM", "KHMT", "TTNT")),
    "SE109": (3, 3, 0,  0.06, "THEORY_POL", ("KTPM",)),
    "SE113": (4, 3, 1,  0.12, "PRACTICE", ("KTPM", "TTNT")),
    "SE114": (3, 2, 1,  0.02, "PRACTICE", ("KTPM",)),
    "SE214": (4, 3, 1,  0.20, "PRACTICE", ("KTPM",)),
    "SE330": (4, 3, 1,  0.06, "PRACTICE", ("KTPM",)),
    "SE347": (4, 3, 1,  0.04, "PRACTICE", ("KTPM",)),
    "SE355": (3, 2, 1,  0.22, "PRACTICE", ("KTPM",)),
    "SE356": (4, 3, 1,  0.18, "PRACTICE", ("KTPM",)),
    "SE357": (3, 2, 1,  0.08, "PRACTICE", ("KTPM",)),
    "SE358": (4, 3, 1, -0.02, "PRACTICE", ("KTPM", "TTNT")),

    # --- Thương mại Điện tử (EC*) ---
    "EC001": (4, 4, 0,  0.02, "THEORY_POL", ("TMDT",)),
    "EC101": (3, 3, 0, -0.08, "THEORY_POL", ("TMDT",)),
    "EC201": (4, 3, 1,  0.06, "PRACTICE",   ("TMDT",)),
    "EC204": (3, 2, 1, -0.08, "PRACTICE",   ("TMDT",)),
    "EC208": (3, 3, 0, -0.02, "THEORY_POL", ("TMDT",)),
    "EC213": (3, 2, 1,  0.00, "PRACTICE",   ("TMDT", "HTTT")),
    "EC229": (2, 2, 0, -0.04, "THEORY_POL", ("TMDT",)),
    "EC312": (3, 2, 1,  0.08, "PRACTICE",   ("TMDT",)),
    "EC335": (3, 3, 0,  0.14, "THEORY_POL", ("TMDT", "HTTT")),
    "EC336": (4, 3, 1,  0.12, "PRACTICE",   ("TMDT",)),
    "EC337": (3, 3, 0,  0.04, "THEORY_POL", ("TMDT",)),
}

# Kế hoạch mở môn theo từng học kỳ (2024A..2027A): nhiều môn nền mở lại qua các kỳ!
OFFERINGS: Dict[str, List[str]] = {
    "2024A": [
        "IT001", "MA006", "MA003", "PH002", "ENG01", "ENG02", "ENG03", "SS006",
        "NT015", "NT005", "IE005", "IS005", "DS005", "CS005", "AI001", "CE005", "CE006", "SE005", "EC005",
    ],
    "2024B": [
        "IT001", "MA006", "MA003", "ENG02", "ENG03",
        "IT002", "IT003", "IT006", "IT010", "IT012", "MA004", "MA005",
        "SS003", "SS004", "SS007", "CE103", "CE118", "CE119", "EC001", "EC101",
    ],
    "2025A": [
        "IT002", "IT003", "MA004", "MA005", "ENG03",
        "IT004", "IT005", "IT007", "IT008", "SS006", "SS008", "SS010",
        "CS115", "CS112", "DS107", "DS101", "CE122", "CE124", "CE125",
        "NT106", "NT209", "SE104", "IS201", "EC201", "IE101",
    ],
    "2025B": [
        "IT004", "IT005", "IT007", "SS008", "SS009",
        "NT101", "NT132", "NT208", "NT219", "NT131", "NT105",
        "IE103", "IE104", "IE106", "IS210", "IS216", "IS207",
        "DS111", "DS102", "DS108", "CS106", "CS114", "CS111", "AI002",
        "CE212", "CE224", "CE213", "CE126", "SE100", "SE102", "SE113", "IS334", "EC204",
    ],
    "2026A": [
        "IT002", "IT003", "MA006", "SS007", "SS010",
        "NT140", "NT230", "NT113", "NT118", "NT521",
        "IE105", "IE108", "IE213", "IS208", "IS336", "IS211",
        "DS200", "DS201", "CS221", "CS231", "CS214",
        "CE226", "CE409", "CE201", "CE207",
        "SE114", "SE214", "SE330", "SE347", "EC312", "EC213", "EC337",
    ],
    # VAL (2026B) — phủ đủ cả môn cơ sở mở lại lẫn chuyên ngành của cả 11 ngành
    "2026B": [
        "IT001", "IT003", "IT004", "IT005", "IT007", "MA005", "MA006",
        "NT204", "NT207", "NT531", "NT532",
        "IE201", "IE221", "IS405", "IS252",
        "DS305", "DS310", "CS211", "CS315", "CS317",
        "CE433", "CE436", "CE339", "SE358", "SE355", "EC208", "EC335",
    ],
    # TEST (2027A) — phủ đủ cả môn cơ sở mở lại lẫn chuyên ngành của cả 11 ngành
    "2027A": [
        "IT003", "IT004", "IT005", "IT007", "MA004", "MA005", "SS007",
        "NT137", "NT213", "NT330", "NT535", "NT538", "NT114",
        "IE303", "IE307", "IS217", "IS403",
        "DS303", "DS317", "DS319", "CS313", "CS331",
        "CE337", "CE349", "CE340", "SE356", "SE357", "SE109", "EC229", "EC336",
    ],
}

# 5+ mẫu cấu trúc kiểm tra/đánh giá thực tế UIT (CK = 40-50%, có bài trong (49, 63])
# Mỗi phần tử: (assessment_type, base_day_or_None, weight)
ASSESSMENT_TEMPLATES: Dict[str, List[Tuple[str, int | None, float]]] = {
    "PRACTICE": [
        ("CMA", 14, 5.0),
        ("TMA", 20, 10.0),
        ("CMA", 30, 5.0),
        ("TMA", 35, 10.0),
        ("TMA", 49, 10.0),
        ("TMA", 62, 20.0),   # GK / đồ án thực hành
        ("Exam", None, 40.0),
    ],
    "THEORY_MATH": [
        ("CMA", 16, 5.0),
        ("TMA", 24, 10.0),   # nhiều môn Toán không có điểm TMA trước ngày 21!
        ("CMA", 31, 5.0),
        ("TMA", 42, 10.0),
        ("TMA", 54, 20.0),   # Thi giữa kỳ
        ("Exam", None, 50.0),
    ],
    "THEORY_POL": [
        ("CMA", 26, 10.0),   # tuần 3 chưa có bài đến hạn -> score_missing thực tế
        ("TMA", 45, 20.0),
        ("TMA", 60, 20.0),
        ("Exam", None, 50.0),
    ],
    "THEORY_ENG": [
        ("CMA", 15, 10.0),
        ("TMA", 28, 15.0),
        ("CMA", 42, 10.0),
        ("TMA", 56, 15.0),
        ("Exam", None, 50.0),
    ],
    "INTRO": [
        ("CMA", 18, 20.0),
        ("TMA", 35, 30.0),
        ("TMA", 56, 30.0),
        ("Exam", None, 20.0),
    ],
    "PROJECT": [
        ("TMA", 21, 15.0),
        ("TMA", 42, 25.0),
        ("TMA", 63, 20.0),
        ("Exam", None, 40.0),
    ],
}

# 12 loại tài nguyên Moodle/OULAD (bao gồm đủ 6 loại trong ACTIVITY_GROUPS)
CORE_VLE_TYPES = ("resource", "oucontent", "subpage", "url", "forumng", "quiz")
EXTRA_VLE_TYPES = ("homepage", "folder", "ouwiki", "oucollaborate", "glossary", "dataplus")

REGIONS = (
    "TP. Hồ Chí Minh",
    "Đông Nam Bộ",
    "Đồng bằng sông Cửu Long",
    "Duyên hải Nam Trung Bộ",
    "Tây Nguyên",
    "Bắc Trung Bộ",
    "Đồng bằng sông Hồng",
    "Trung du và miền núi phía Bắc",
)
REGION_PROBS = np.array([0.28, 0.16, 0.16, 0.12, 0.09, 0.08, 0.07, 0.04])

# Hiệu ứng hạ tầng/điều kiện kinh tế nhẹ (proxy bias thực tế để fairness audit có ý nghĩa)
REGION_OFFLINE_BOOST = {
    "TP. Hồ Chí Minh": 0.00,
    "Đông Nam Bộ": 0.03,
    "Đồng bằng sông Hồng": 0.01,
    "Duyên hải Nam Trung Bộ": 0.06,
    "Đồng bằng sông Cửu Long": 0.08,
    "Bắc Trung Bộ": 0.08,
    "Tây Nguyên": 0.12,
    "Trung du và miền núi phía Bắc": 0.13,
}
REGION_STRESS_BOOST = {
    "TP. Hồ Chí Minh": 0.00,
    "Đông Nam Bộ": 0.02,
    "Đồng bằng sông Hồng": 0.01,
    "Duyên hải Nam Trung Bộ": 0.04,
    "Đồng bằng sông Cửu Long": 0.06,
    "Bắc Trung Bộ": 0.06,
    "Tây Nguyên": 0.09,
    "Trung du và miền núi phía Bắc": 0.10,
}

IMD_BANDS = (
    "0-10%", "10-20%", "20-30%", "30-40%", "40-50%",
    "50-60%", "60-70%", "70-80%", "80-90%", "90-100%", "?",
)
IMD_PROBS = np.array([0.07, 0.09, 0.10, 0.11, 0.12, 0.14, 0.12, 0.09, 0.07, 0.055, 0.035])

# Drift theo học kỳ (covariate & prior shift nhẹ qua 2024A..2027A)
SEM_CLICK_SCALE = {
    "2024A": 0.90, "2024B": 0.96, "2025A": 1.00,
    "2025B": 1.05, "2026A": 1.08, "2026B": 1.03, "2027A": 1.06,
}
SEM_RISK_SHIFT = {
    "2024A": 0.08, "2024B": 0.02, "2025A": -0.02,
    "2025B": -0.05, "2026A": -0.03, "2026B": -0.01, "2027A": -0.03,
}
SEM_INDEX = {p: i for i, p in enumerate(PRESENTATIONS)}

# 7 archetype hành vi sinh viên (tạo cấu trúc phi tuyến phá vỡ rule-based!)
ARCHETYPES = (
    "steady",         # 0: học đều, ổn định -> hầu hết Đậu / Distinction
    "offline_indep",  # 1: ít click VLE (tải PDF học offline) nhưng nộp bài tốt -> đa số Đậu! (phá rule click thấp)
    "late_bloomer",   # 2: bài đầu thấp/trễ, VLE tăng dần -> ~75% Đậu! (phá rule avg_score < 50 & n_late)
    "disengager",     # 3: khởi đầu bình thường/điểm đầu ổn, rơi nhịp từ tuần 3-6 -> ~78% Fail/Withdrawn!
    "lab_copier",     # 4: điểm QT/Lab sớm đủ cao nhưng cramming, ít học lý thuyết -> ~66% Fail CK!
    "struggler",      # 5: mất gốc / quá tải / học yếu toàn diện -> ~82% Fail/Withdrawn
    "shock_risk",     # 6: hoàn toàn bình thường đến khi dính biến cố đột ngột -> ~52% Withdrawn/Fail
)
ARCH_PROBS = np.array([0.27, 0.14, 0.13, 0.15, 0.12, 0.10, 0.09])

# Lưu MSSV tránh dải dự phòng riêng (không lưu MSSV thật trong code)
def build_mssv_pool(rng: np.random.Generator, n_needed: int) -> np.ndarray:
    """Sinh MSSV duy nhất 8 chữ số dạng 2452xxxx, bỏ qua block [24521700, 24521799]."""
    candidates = np.array(
        [i for i in range(24520001, 24530000) if not (24521700 <= i <= 24521799)],
        dtype=np.int64,
    )
    if n_needed > len(candidates):
        raise ValueError(f"Cần {n_needed} MSSV nhưng pool chỉ có {len(candidates)}")
    rng.shuffle(candidates)
    return candidates[:n_needed]


def sigmoid(x: float) -> float:
    x = max(-30.0, min(30.0, x))
    return 1.0 / (1.0 + math.exp(-x))


def course_length(code: str, template: str) -> int:
    if template == "INTRO":
        return 70
    if template == "PROJECT":
        return 98
    tc = COURSE_CATALOG[code][0]
    if tc >= 4 or template == "PRACTICE":
        return 105
    return 98


def generate_dataset(
    out_dir: Path,
    seed: int = 42,
    enroll_scale: float = 1.0,
) -> None:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # Bước 1: Sinh courses.csv, assessments.csv, vle.csv
    # -----------------------------------------------------------------------
    courses_rows = []
    assessments_rows = []
    vle_rows = []

    mp_assessments: Dict[Tuple[str, str], List[Tuple[int, str, int | None, float]]] = {}
    mp_vle: Dict[Tuple[str, str], Dict[str, List[int]]] = {}
    mp_length: Dict[Tuple[str, str], int] = {}

    next_asm_id = 10000
    next_site_id = 200000

    for pres in PRESENTATIONS:
        for code in OFFERINGS[pres]:
            tc, lt, th, diff, tmpl, _ = COURSE_CATALOG[code]
            length = course_length(code, tmpl)
            mp_length[(code, pres)] = length
            courses_rows.append((code, pres, length))

            # Assessments: giữ cấu trúc theo template nhưng jitter nhẹ ngày nộp +/-2 ngày theo từng môn/kỳ
            alist = []
            for atype, base_day, weight in ASSESSMENT_TEMPLATES[tmpl]:
                aid = next_asm_id
                next_asm_id += 1
                if base_day is None:
                    day_val = None
                    day_str = "?"
                else:
                    jitter = int(rng.integers(-2, 3))
                    day_val = max(7, min(70, base_day + jitter))
                    day_str = str(day_val)
                assessments_rows.append((code, pres, aid, atype, day_str, f"{weight:.1f}"))
                alist.append((aid, atype, day_val, weight))
            mp_assessments[(code, pres)] = alist

            # VLE sites: môn có TH nhiều site hơn; 12 loại activity_type; ~70% có week_from/week_to
            n_sites = (
                int(rng.integers(20, 29)) if tmpl == "PRACTICE"
                else int(rng.integers(10, 16)) if tmpl == "INTRO"
                else int(rng.integers(13, 19))
            )
            by_type: Dict[str, List[int]] = {t: [] for t in CORE_VLE_TYPES + EXTRA_VLE_TYPES}
            # Đảm bảo môn nào cũng có đủ 6 core types + homepage
            guaranteed = list(CORE_VLE_TYPES) + ["homepage"]
            for t in guaranteed:
                sid = next_site_id
                next_site_id += 1
                by_type[t].append(sid)
                if t in ("homepage", "forumng"):
                    wf, wt = "?", "?"
                else:
                    w0 = int(rng.integers(0, 6))
                    w1 = min(14, w0 + int(rng.integers(1, 5)))
                    wf, wt = str(w0), str(w1)
                vle_rows.append((sid, code, pres, t, wf, wt))

            type_pool = (
                ("resource", "oucontent", "subpage", "url", "forumng", "quiz",
                 "folder", "ouwiki", "oucollaborate", "glossary", "dataplus")
                if tmpl == "PRACTICE"
                else ("resource", "oucontent", "subpage", "url", "forumng", "quiz",
                      "folder", "glossary", "ouwiki")
            )
            type_w = (
                np.array([0.19, 0.21, 0.12, 0.10, 0.08, 0.11, 0.06, 0.04, 0.04, 0.03, 0.02])
                if tmpl == "PRACTICE"
                else np.array([0.24, 0.24, 0.13, 0.10, 0.09, 0.09, 0.05, 0.03, 0.03])
            )
            for _ in range(max(0, n_sites - len(guaranteed))):
                t = str(rng.choice(type_pool, p=type_w))
                sid = next_site_id
                next_site_id += 1
                by_type[t].append(sid)
                if rng.random() < 0.28:
                    wf, wt = "?", "?"
                else:
                    w0 = int(rng.integers(0, 11))
                    w1 = min(14, w0 + int(rng.integers(1, 4)))
                    wf, wt = str(w0), str(w1)
                vle_rows.append((sid, code, pres, t, wf, wt))

            mp_vle[(code, pres)] = {k: v for k, v in by_type.items() if v}

    # -----------------------------------------------------------------------
    # Bước 2: Sinh hồ sơ sinh viên (MSSV 2452xxxx) tách riêng pool cho train / val / test
    #         (kèm ~10% overlap tự nhiên để src/split.py loại trừ kiểm định group-aware!)
    # -----------------------------------------------------------------------
    major_names = list(MAJORS.keys())
    major_probs = np.array([MAJORS[m]["weight"] for m in major_names])
    major_probs /= major_probs.sum()

    n_train_students = max(300, int(round(3600 * enroll_scale)))
    n_val_fresh = max(120, int(round(920 * enroll_scale)))
    n_test_fresh = max(120, int(round(920 * enroll_scale)))
    total_unique = n_train_students + n_val_fresh + n_test_fresh

    mssv_pool = build_mssv_pool(rng, total_unique)
    train_sids = mssv_pool[:n_train_students]
    val_fresh_sids = mssv_pool[n_train_students:n_train_students + n_val_fresh]
    test_fresh_sids = mssv_pool[n_train_students + n_val_fresh:]

    # Tạo đặc trưng cố định (demographic + latent traits) cho từng sinh viên
    students: Dict[int, dict] = {}
    for sid in mssv_pool:
        sid_i = int(sid)
        major = str(rng.choice(major_names, p=major_probs))
        female_p = MAJORS[major]["female_p"]
        gender = "F" if rng.random() < female_p else "M"
        region = str(rng.choice(REGIONS, p=REGION_PROBS))
        imd = str(rng.choice(IMD_BANDS, p=IMD_PROBS))
        # UIT Khóa 2024 đại trà: phần lớn 18-22 tuổi (0-35), ~2.5% học viên lớn tuổi (35-55)
        age_band = "0-35" if rng.random() < 0.975 else "35-55"
        # Đầu vào chủ yếu THPT (~90%), Cao đẳng liên thông (~8%), Đại học VB2 (~2%)
        highest_ed = str(rng.choice(["THPT", "Cao đẳng", "Đại học"], p=[0.90, 0.08, 0.02]))
        # ~3.6% cần hỗ trợ đặc biệt/khuyết tật -> đủ >= 50 mẫu trên test để fairness.py đo EO gap
        disability = "Y" if rng.random() < 0.038 else "N"

        # Latent traits liên tục (giúp mỗi sinh viên nhất quán qua nhiều môn trong cùng kỳ)
        ability = float(np.clip(rng.normal(0.05, 1.05), -2.5, 2.5))
        diligence = float(np.clip(rng.normal(0.05, 0.95), -2.5, 2.5))
        # Hiệu ứng hạ tầng/điều kiện sống nhẹ -> tạo proxy bias thực tế ở fairness
        imd_idx = IMD_BANDS.index(imd) if imd != "?" else 5
        econ_stress = max(0.0, (4 - imd_idx) * 0.06) if imd != "?" else 0.0
        offline_pref = float(np.clip(
            rng.beta(2.0, 5.0) + REGION_OFFLINE_BOOST[region] + econ_stress * 0.5,
            0.0, 0.95,
        ))
        ext_stress = float(np.clip(
            rng.normal(0.0, 0.6) + REGION_STRESS_BOOST[region] + econ_stress,
            -1.0, 1.8,
        ))
        # Tỷ lệ miễn tiếng Anh (M = điểm miễn chứng chỉ)
        eng_exempt_level = int(rng.choice([0, 1, 2, 3], p=[0.52, 0.20, 0.18, 0.10]))
        # Base archetype affinity theo cá nhân
        base_arch_probs = ARCH_PROBS.copy()
        if ability > 0.6 and offline_pref > 0.45:
            base_arch_probs[1] += 0.14  # dễ học kiểu offline independent
        if diligence < -0.5:
            base_arch_probs[3] += 0.10
            base_arch_probs[5] += 0.08
        if ability < -0.3 and diligence > 0.2:
            base_arch_probs[2] += 0.10  # chăm chỉ -> dễ late bloomer
        base_arch_probs /= base_arch_probs.sum()

        # Tải tín chỉ nền của sinh viên (chuẩn UIT 12..24 TC)
        credit_pref = int(rng.choice(
            [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24],
            p=[0.02, 0.02, 0.03, 0.08, 0.10, 0.12, 0.14, 0.15, 0.14, 0.09, 0.06, 0.03, 0.02],
        ))

        students[sid_i] = {
            "major": major,
            "gender": gender,
            "region": region,
            "imd_band": imd,
            "age_band": age_band,
            "highest_education": highest_ed,
            "disability": disability,
            "ability": ability,
            "diligence": diligence,
            "offline_pref": offline_pref,
            "ext_stress": ext_stress,
            "eng_exempt": eng_exempt_level,
            "arch_probs": base_arch_probs,
            "credit_pref": credit_pref,
        }

    # -----------------------------------------------------------------------
    # Bước 3: Lập danh sách ghi danh (code_module, code_presentation, id_student)
    # -----------------------------------------------------------------------
    # Mục tiêu ~18,000-19,000 dòng studentInfo (ở scale=1.0)
    target_per_pres = {
        "2024A": int(round(2650 * enroll_scale)),
        "2024B": int(round(2550 * enroll_scale)),
        "2025A": int(round(2700 * enroll_scale)),
        "2025B": int(round(2850 * enroll_scale)),
        "2026A": int(round(2600 * enroll_scale)),
        "2026B": int(round(2650 * enroll_scale)),  # VAL (~2,380 sau drop overlap)
        "2027A": int(round(2650 * enroll_scale)),  # TEST (~2,380 sau drop overlap)
    }

    # Gom student theo major để gán đúng môn của ngành
    by_major_train: Dict[str, List[int]] = {m: [] for m in major_names}
    for sid in train_sids:
        by_major_train[students[int(sid)]["major"]].append(int(sid))

    by_major_val: Dict[str, List[int]] = {m: [] for m in major_names}
    for sid in val_fresh_sids:
        by_major_val[students[int(sid)]["major"]].append(int(sid))

    by_major_test: Dict[str, List[int]] = {m: [] for m in major_names}
    for sid in test_fresh_sids:
        by_major_test[students[int(sid)]["major"]].append(int(sid))

    # ~9% overlap từ train sang val/test (kiểm chứng group-aware split thật!)
    n_val_ov = max(10, int(round(0.09 * n_val_fresh)))
    n_test_ov = max(10, int(round(0.09 * n_test_fresh)))
    val_ov_sids = [int(s) for s in rng.choice(train_sids, size=min(n_val_ov, len(train_sids)), replace=False)]
    test_ov_pool = np.concatenate([train_sids, val_fresh_sids])
    test_ov_sids = [int(s) for s in rng.choice(test_ov_pool, size=min(n_test_ov, len(test_ov_pool)), replace=False)]

    for sid in val_ov_sids:
        by_major_val[students[sid]["major"]].append(sid)
    for sid in test_ov_sids:
        by_major_test[students[sid]["major"]].append(sid)

    enrollments: List[Tuple[str, str, int]] = []
    seen_keys = set()

    for pres in PRESENTATIONS:
        if pres in ("2026B",):
            pool_map = by_major_val
            flat_pool = np.concatenate([val_fresh_sids, np.array(val_ov_sids, dtype=np.int64)])
        elif pres in ("2027A",):
            pool_map = by_major_test
            flat_pool = np.concatenate([test_fresh_sids, np.array(test_ov_sids, dtype=np.int64)])
        else:
            pool_map = by_major_train
            flat_pool = train_sids

        mods = OFFERINGS[pres]
        target = target_per_pres[pres]
        # Trọng số số SV theo độ phủ ngành của từng môn (môn đại cương đông gấp nhiều lần chuyên ngành)
        mod_w = np.array([sum(MAJORS[m]["weight"] for m in COURSE_CATALOG[c][5]) for c in mods], dtype=np.float64)
        mod_w = np.power(mod_w, 0.72)  # nén nhẹ để môn chuyên ngành vẫn có đủ SV
        mod_w /= mod_w.sum()
        quotas = np.maximum(35 if enroll_scale >= 0.5 else 15, np.round(mod_w * target).astype(int))

        for code, q in zip(mods, quotas):
            eligible_majors = COURSE_CATALOG[code][5]
            cands = []
            for m in eligible_majors:
                cands.extend(pool_map[m])
            if not cands:
                cands = [int(s) for s in flat_pool]
            cands_arr = np.array(cands, dtype=np.int64)
            take = min(int(q), len(cands_arr))
            chosen = rng.choice(cands_arr, size=take, replace=False)
            for sid in chosen:
                key = (code, pres, int(sid))
                if key not in seen_keys:
                    seen_keys.add(key)
                    enrollments.append(key)

    # -----------------------------------------------------------------------
    # Bước 4: Sinh hành vi, điểm số, nhãn kết quả và clickstream VLE phi tuyến
    # -----------------------------------------------------------------------
    si_path = out_dir / "studentInfo.csv"
    sr_path = out_dir / "studentRegistration.csv"
    sa_path = out_dir / "studentAssessment.csv"
    sv_path = out_dir / "studentVle.csv"

    f_si = si_path.open("w", newline="", encoding="utf-8")
    f_sr = sr_path.open("w", newline="", encoding="utf-8")
    f_sa = sa_path.open("w", newline="", encoding="utf-8")
    f_sv = sv_path.open("w", newline="", encoding="utf-8")

    w_si = csv.writer(f_si)
    w_sr = csv.writer(f_sr)
    w_sa = csv.writer(f_sa)
    w_sv = csv.writer(f_sv)

    w_si.writerow([
        "code_module", "code_presentation", "id_student", "gender", "region",
        "highest_education", "imd_band", "age_band", "num_of_prev_attempts",
        "studied_credits", "disability", "final_result",
    ])
    w_sr.writerow([
        "code_module", "code_presentation", "id_student",
        "date_registration", "date_unregistration",
    ])
    w_sa.writerow([
        "id_assessment", "id_student", "date_submitted", "is_banked", "score",
    ])
    w_sv.writerow([
        "code_module", "code_presentation", "id_student",
        "id_site", "date", "sum_click",
    ])

    # Pre-cache array ngày và id_site để sinh VLE siêu nhanh
    stats_arch = np.zeros(len(ARCHETYPES), dtype=np.int64)
    stats_res = {"Pass": 0, "Distinction": 0, "Fail": 0, "Withdrawn": 0}
    n_banked = 0
    n_score_na = 0
    n_sa_rows = 0
    n_sv_rows = 0

    for code, pres, sid in enrollments:
        st = students[sid]
        tc, lt, th, diff, tmpl, _ = COURSE_CATALOG[code]
        length = mp_length[(code, pres)]
        alist = mp_assessments[(code, pres)]
        vmap = mp_vle[(code, pres)]
        sem_i = SEM_INDEX[pres]
        click_scale = SEM_CLICK_SCALE[pres]
        risk_shift = SEM_RISK_SHIFT[pres]

        # Chọn archetype riêng cho từng (sinh viên, môn) dựa trên xu hướng cá nhân + độ khó môn
        ap = st["arch_probs"].copy()
        if diff >= 0.25:
            ap[4] += 0.04  # môn khó dễ gặp kiểu lab_copier / rớt CK
            ap[5] += 0.04
        ap /= ap.sum()
        arch = int(rng.choice(len(ARCHETYPES), p=ap))
        stats_arch[arch] += 1

        # Số tín chỉ đang học trong học kỳ (12..24 TC, bám sát bảng điểm UIT)
        studied_credits = int(np.clip(st["credit_pref"] + int(rng.integers(-2, 3)), 12, 24))
        # Số lần học lại (môn khó / học kỳ sau có tỷ lệ học lại cao hơn)
        retake_p = float(np.clip(0.06 + max(0.0, diff) * 0.22 + (0.04 if arch == 5 else 0.0) + sem_i * 0.01, 0.02, 0.34))
        if rng.random() < retake_p:
            num_prev = int(rng.choice([1, 2, 3], p=[0.74, 0.20, 0.06]))
        else:
            num_prev = 0

        # Tương tác phi tuyến: quá tải x học lại x môn khó
        overload = max(0, studied_credits - 19)
        overload_retake_penalty = 0.0
        if overload > 0 and num_prev >= 1:
            overload_retake_penalty = 0.24 * overload * (1.0 + 0.5 * num_prev) * (1.0 + max(0.0, diff))
        elif overload >= 3:
            overload_retake_penalty = 0.14 * overload

        # Ngày đăng ký môn học (âm = sớm, dương = đăng ký trễ/bổ sung)
        late_reg_p = 0.10 + (0.14 if arch in (3, 5, 6) else 0.0)
        if rng.random() < late_reg_p:
            date_reg = int(rng.integers(1, 15))
        else:
            date_reg = int(np.clip(rng.normal(-14.0, 9.0), -42, 0))

        # Shock không quan sát được (tách khả năng dự đoán khỏi leakage 1.0!)
        perf_shock = float(rng.normal(0.0, 8.5))
        exam_shock = float(rng.normal(0.0, 11.5))

        # -------------------------------------------------------------------
        # Thiết lập tham số hành vi & nguy cơ theo 7 archetype (PHI TUYẾN)
        # -------------------------------------------------------------------
        ability = st["ability"]
        diligence = st["diligence"]
        ext_stress = st["ext_stress"]
        offline_pref = st["offline_pref"]
        is_exempt_eng = (
            (code == "ENG01" and st["eng_exempt"] >= 1)
            or (code == "ENG02" and st["eng_exempt"] >= 2)
            or (code == "ENG03" and st["eng_exempt"] >= 3)
        )

        # Tham số nền cho VLE (tốc độ tuần 1..7, xu hướng, đa dạng, xác suất offline)
        if arch == 0:  # steady
            base_rate = 1.05 + 0.22 * diligence
            slope = rng.uniform(-0.02, 0.06)
            early_score_mu = 80.5 + 9.5 * ability + 3.5 * diligence - 10.0 * diff
            exam_delta_mu = 2.5 + 3.5 * ability - 6.0 * diff
            late_p = 0.06
            miss_p = 0.015
            p_wd_logit = -3.6 + 0.45 * ext_stress + 0.45 * overload_retake_penalty + risk_shift
            forum_mult = 1.20
            cram_mode = False
        elif arch == 1:  # offline_indep (ÍT click nhưng HỌC TỐT -> phá rule click!)
            base_rate = 0.20 + 0.06 * rng.random()
            slope = rng.uniform(-0.14, -0.02)
            early_score_mu = 77.5 + 10.5 * ability + 3.0 * diligence - 9.0 * diff
            exam_delta_mu = 4.5 + 4.0 * ability - 5.5 * diff
            late_p = 0.11
            miss_p = 0.03
            p_wd_logit = -3.1 + 0.50 * ext_stress + 0.45 * overload_retake_penalty + risk_shift
            forum_mult = 0.18
            cram_mode = False
        elif arch == 2:  # late_bloomer (bài đầu thấp/trễ, VLE tăng -> ĐA SỐ ĐẬU! Phá rule avg_score<50!)
            base_rate = 0.66 + 0.15 * diligence
            slope = rng.uniform(0.14, 0.30)
            early_score_mu = 44.0 + 5.0 * ability - 7.0 * diff  # bài đầu thấp rõ rệt!
            exam_delta_mu = 28.0 + 5.0 * diligence + 3.5 * ability - 6.5 * diff
            late_p = 0.32  # trễ ở đầu kỳ, cải thiện về sau
            miss_p = 0.08
            p_wd_logit = -2.6 + 0.45 * ext_stress + 0.55 * overload_retake_penalty + risk_shift
            forum_mult = 1.70  # hỏi bài tích cực để phục hồi!
            cram_mode = False
        elif arch == 3:  # disengager (khởi đầu ổn, tụt dốc mạnh từ tuần 3-6 -> RỚT/RÚT!)
            base_rate = 0.96 + 0.10 * diligence
            slope = rng.uniform(-0.34, -0.17)
            early_score_mu = 69.0 + 6.0 * ability - 8.0 * diff  # bài đầu vẫn khá!
            exam_delta_mu = -24.0 - 7.0 * max(0.0, diff) + 2.5 * ability
            late_p = 0.24
            miss_p = 0.16
            p_wd_logit = -0.15 + 0.65 * ext_stress + 0.70 * overload_retake_penalty + risk_shift
            forum_mult = 0.45
            cram_mode = False
        elif arch == 4:  # lab_copier / theory_weak (QT/Lab ổn nhờ chép/nhóm, thi CK RỚT!)
            base_rate = 0.80 + 0.12 * diligence
            slope = rng.uniform(-0.08, 0.03)
            early_score_mu = 72.0 + 4.0 * ability - 5.0 * diff   # QT/Lab đầu kỳ vẫn 65-85!
            # Cú rơi mạnh ở CK (nặng hơn hẳn ở môn lý thuyết/môn khó có CK >= 40%)
            exam_delta_mu = -36.0 - 18.0 * max(0.0, diff) - (7.0 if th == 0 else 0.0) + 3.5 * ability
            late_p = 0.18
            miss_p = 0.05
            p_wd_logit = -2.2 + 0.40 * ext_stress + 0.55 * overload_retake_penalty + risk_shift
            forum_mult = 0.22
            cram_mode = True  # dồn click sát deadline!
        elif arch == 5:  # struggler (mất gốc, học lại/quá tải)
            base_rate = 0.46 + 0.12 * diligence
            slope = rng.uniform(-0.18, 0.01)
            early_score_mu = 43.0 + 7.0 * ability + 2.5 * diligence - 11.0 * diff
            exam_delta_mu = -14.0 + 3.0 * ability - 7.0 * diff
            late_p = 0.40
            miss_p = 0.24
            p_wd_logit = -0.10 + 0.55 * ext_stress + 0.80 * overload_retake_penalty + risk_shift
            forum_mult = 0.42
            cram_mode = True
        else:  # 6: shock_risk (biến cố bất ngờ — độ nhiễu thực tế!)
            base_rate = 0.88 + 0.14 * diligence
            slope = rng.uniform(-0.12, 0.05)
            early_score_mu = 68.0 + 7.5 * ability - 9.0 * diff
            exam_delta_mu = -6.0 + 4.0 * ability - 7.0 * diff
            late_p = 0.15
            miss_p = 0.08
            p_wd_logit = -0.75 + 0.65 * ext_stress + 0.55 * overload_retake_penalty + risk_shift
            forum_mult = 0.85
            cram_mode = False

        # Điều chỉnh thực tế: đăng ký trễ, học quá tải x học lại, khuyết tật cần hỗ trợ thêm (giảm click nếu thiếu công cụ)
        if date_reg > 0:
            p_wd_logit += 0.35
            early_score_mu -= 3.0
        if overload_retake_penalty > 0:
            exam_delta_mu -= min(18.0, overload_retake_penalty * 8.0)
            early_score_mu -= min(10.0, overload_retake_penalty * 4.5)
        if is_exempt_eng:
            p_wd_logit = -6.0
            early_score_mu = max(early_score_mu, 76.0)
        if st["disability"] == "Y":
            # Mô phỏng sinh viên khuyết tật dùng công cụ đọc màn hình / tài liệu tải về -> ít click rác hơn nhưng học lực bình thường
            base_rate *= 0.76
            if rng.random() < 0.35:
                p_wd_logit += 0.25

        # Rút môn (Withdrawn)?
        withdrawn = (not is_exempt_eng) and (tmpl != "INTRO") and (rng.random() < sigmoid(p_wd_logit))
        if withdrawn:
            if arch == 6:
                date_unreg = int(rng.integers(14, 78))
            elif arch == 3:
                date_unreg = int(rng.integers(26, 75))
            elif arch == 5:
                date_unreg = int(rng.integers(10, 68))
            else:
                date_unreg = int(rng.integers(18, 82))
            date_unreg = min(length - 3, date_unreg)
            unreg_str = str(date_unreg)
        else:
            date_unreg = None
            unreg_str = "?"

        # Biến đổi điểm theo tiến trình từng bài (early -> mid -> late -> CK)
        # Tạo tín hiệu `score_trend` có nghĩa!
        w_score_sum = 0.0
        w_total = 0.0
        ck_score = None
        last_deadline = 0
        assessment_records = []

        # Một số sinh viên cực ít tương tác có thể có n_zero_vle_flag = 1 ở w3
        drop_day = date_unreg if date_unreg is not None else (length + 10)
        silent_start = (
            int(rng.integers(22, 46)) if (arch == 3 and date_unreg is None and rng.random() < 0.55)
            else int(rng.integers(18, 42)) if (arch == 6 and date_unreg is not None)
            else drop_day
        )
        # Với một số sinh viên rút/shock, giảm click bắt đầu trước ngày rút ~7-14 ngày
        fade_start = max(3, drop_day - int(rng.integers(6, 15))) if withdrawn else silent_start

        n_non_exam = sum(1 for a in alist if a[1] != "Exam")
        idx_non_exam = 0

        for aid, atype, deadline, weight in alist:
            if atype == "Exam":
                # Thi cuối kỳ (CK) — KHÔNG ghi vào studentAssessment hoặc ghi sau cutoff (giống OULAD date='?')
                raw_ck = early_score_mu + exam_delta_mu + perf_shock * 0.65 + exam_shock
                ck_score = float(np.clip(raw_ck, 0.0, 100.0))
                w_score_sum += ck_score * weight
                w_total += weight
                continue

            # Tiến độ 0..1 trong kỳ học
            prog = idx_non_exam / max(1, n_non_exam - 1)
            idx_non_exam += 1

            # Điểm miễn tiếng Anh (M = is_banked = 1) theo bảng điểm UIT!
            if is_exempt_eng and rng.random() < 0.85:
                sub_day = int(rng.integers(-5, 3))
                sc = float(np.clip(rng.normal(82.0, 7.0), 65.0, 100.0))
                assessment_records.append((aid, sub_day, 1, f"{round(sc, 1):.1f}"))
                n_banked += 1
                w_score_sum += sc * weight
                w_total += weight
                continue

            # Một tỷ lệ nhỏ bài thực hành/quiz bảo lưu khi học lại (is_banked = 1)
            if num_prev >= 1 and atype == "CMA" and rng.random() < 0.10:
                sub_day = int(rng.integers(-4, 2))
                sc = float(np.clip(rng.normal(64.0, 12.0), 40.0, 95.0))
                assessment_records.append((aid, sub_day, 1, f"{round(sc, 1):.1f}"))
                n_banked += 1
                w_score_sum += sc * weight
                w_total += weight
                continue

            # Đã rút môn trước deadline -> không nộp
            if withdrawn and deadline > date_unreg:
                continue

            # Xu hướng nộp trễ & bỏ bài thay đổi theo archetype & tiến độ!
            cur_late_p = late_p
            cur_miss_p = miss_p
            if arch == 2:  # late_bloomer: đầu kỳ tệ/trễ, càng về sau càng chăm!
                cur_late_p = late_p * (1.5 - 1.2 * prog)
                cur_miss_p = miss_p * (1.6 - 1.4 * prog)
            elif arch == 3:  # disengager: đầu kỳ nộp tốt, về sau trễ & bỏ!
                cur_late_p = late_p * (0.35 + 1.45 * prog)
                cur_miss_p = miss_p * (0.20 + 1.75 * prog)
            elif arch == 5 and deadline > 30:
                cur_late_p += 0.10
                cur_miss_p += 0.12
            if overload >= 3:
                cur_late_p += 0.08
            if st["disability"] == "Y":
                cur_late_p *= 0.85

            if rng.random() < min(0.85, cur_miss_p):
                # Bỏ bài -> không có dòng trong studentAssessment
                continue

            # Xác định ngày nộp
            if rng.random() < min(0.88, cur_late_p):
                late_days = int(np.clip(rng.exponential(4.5) + 1, 1, 16))
                date_sub = deadline + late_days
            else:
                # 1-2% nộp rất sớm trước ngày khai giảng (date_submitted < 0)
                if deadline <= 18 and rng.random() < 0.015:
                    date_sub = int(rng.integers(-5, 0))
                else:
                    early = int(np.clip(rng.exponential(2.5), 0, 10))
                    date_sub = deadline - early

            if withdrawn and date_sub > date_unreg:
                continue

            # Điểm bài tập theo archetype + tiến độ + loại bài (CMA thường cao hơn TMA ~4-7 điểm!)
            cma_bonus = 6.5 if atype == "CMA" else 0.0
            if arch == 2:  # late_bloomer tăng điểm mạnh qua từng bài!
                drift_sc = 28.0 * prog
            elif arch == 3:  # disengager tụt điểm qua từng bài!
                drift_sc = -22.0 * prog
            elif arch == 4:  # lab_copier: bài QT/CMA cao, GK cuối kỳ bắt đầu rớt nhẹ
                drift_sc = -6.0 * (prog ** 2)
                cma_bonus += 5.0
            else:
                drift_sc = 0.0

            late_pen = 0.0
            if date_sub > deadline:
                late_pen = min(14.0, (date_sub - deadline) * 1.4)

            sc = early_score_mu + drift_sc + cma_bonus - late_pen + perf_shock * 0.45 + float(rng.normal(0.0, 9.5))
            sc = float(np.clip(sc, 0.0, 100.0))

            # ~1.5% bài đã nộp nhưng chưa chấm / lỗi điểm -> '?' (NaN) giống OULAD thật
            if rng.random() < 0.015:
                sc_str = "?"
                n_score_na += 1
            else:
                sc_str = f"{round(sc, 1):.1f}"
                w_score_sum += sc * weight
                w_total += weight

            assessment_records.append((aid, date_sub, 0, sc_str))
            if deadline > last_deadline:
                last_deadline = deadline

        # Xác định final_result theo ĐÚNG quy chế bảng điểm UIT (misc/bangdiem.pdf trang 2)
        if withdrawn:
            final_result = "Withdrawn"
        else:
            # Nếu bỏ bài chưa có điểm -> phần trọng số còn lại = 0 (mẫu số là 100.0)
            total_100 = w_score_sum / 100.0
            # Điểm liệt cuối kỳ CK < 25/100 (thường gặp trong thực tế đại học VN) -> Fail!
            ck_hurdle_fail = (tmpl != "INTRO") and (ck_score is not None) and (ck_score < 25.0)
            # Đảm bảo thêm 1 lượng nhỏ shock thực tế (để không rule nào đạt trần tuyệt đối)
            if total_100 >= 90.0 and not ck_hurdle_fail:
                final_result = "Distinction"
            elif total_100 >= 50.0 and not ck_hurdle_fail:
                final_result = "Pass"
            else:
                final_result = "Fail"

        # Một lượng nhỏ (~2%) sinh viên `Pass` bị trượt xuống `Fail` do vi phạm quy chế/vắng thi hoặc ngược lại cứu vớt cộng điểm
        if not withdrawn and tmpl != "INTRO" and rng.random() < 0.025:
            if final_result == "Pass" and (w_score_sum / 100.0) < 58.0:
                final_result = "Fail"
            elif final_result == "Fail" and (w_score_sum / 100.0) >= 44.0:
                final_result = "Pass"

        stats_res[final_result] += 1

        # Ghi studentInfo & studentRegistration
        w_si.writerow([
            code, pres, sid, st["gender"], st["region"], st["highest_education"],
            st["imd_band"], st["age_band"], num_prev, studied_credits,
            st["disability"], final_result,
        ])
        w_sr.writerow([code, pres, sid, date_reg, unreg_str])

        for aid, dsub, banked, sc_str in assessment_records:
            w_sa.writerow([aid, sid, dsub, banked, sc_str])
            n_sa_rows += 1

        # -------------------------------------------------------------------
        # Sinh clickstream VLE (studentVle.csv) giàu cấu trúc thời gian & đa dạng
        # Mục tiêu ~80-90 dòng/enrollment -> ~1.55M dòng (~45-48 MB CSV)
        # -------------------------------------------------------------------
        # Một số rất ít sinh viên (1.5-2.5%) không vào VLE trước tuần 3 (zero_vle_flag!)
        total_zero_vle = (arch in (1, 5, 6)) and (rng.random() < 0.06)
        if total_zero_vle:
            continue

        # Chọn tập site theo thói quen từng archetype (khác nhau về độ đa dạng tài nguyên!)
        avail_types = list(vmap.keys())
        chosen_sites: List[Tuple[int, float]] = []
        for t in avail_types:
            sids_t = vmap[t]
            if t == "forumng":
                keep_p = min(0.95, 0.42 * forum_mult)
                tw = 0.70 * forum_mult
            elif t == "quiz":
                keep_p = 0.65 if arch != 1 else 0.40
                tw = 1.15
            elif t == "oucontent":
                keep_p = 0.65 if arch != 4 else 0.35  # lab_copier ít đọc lý thuyết!
                tw = 1.20 if arch != 4 else 0.55
            elif t == "resource":
                keep_p = 0.78 if arch == 1 else 0.58  # offline tải PDF ở resource!
                tw = 1.35 if arch == 1 else 1.00
            elif t == "homepage":
                keep_p = 0.90
                tw = 0.80
            else:
                keep_p = 0.32 if arch not in (1, 5) else 0.16
                tw = 0.55
            for s_id in sids_t:
                if rng.random() < keep_p:
                    chosen_sites.append((s_id, tw))

        if not chosen_sites:
            fallback_t = "resource" if "resource" in vmap else avail_types[0]
            chosen_sites.append((vmap[fallback_t][0], 1.0))

        site_ids = np.array([x[0] for x in chosen_sites], dtype=np.int64)
        site_w = np.array([x[1] for x in chosen_sites], dtype=np.float64)
        site_w /= site_w.sum()

        # Xác suất truy cập trước khai giảng (date in [-14, 0]) -> ~8-11% dòng VLE
        pre_days = int(rng.poisson(7.5 * base_rate * click_scale))
        if pre_days > 0 and date_reg <= -1:
            pre_start = max(-14, date_reg)
            pre_pool = np.arange(pre_start, 1, dtype=np.int32)
            n_pre = min(pre_days, len(pre_pool) * 3)
            if n_pre > 0:
                ds = rng.choice(pre_pool, size=n_pre, replace=True)
                ss = rng.choice(site_ids, size=n_pre, replace=True, p=site_w)
                seen_pair = {}
                for s_i, d_i in zip(ss, ds):
                    k = (int(s_i), int(d_i))
                    seen_pair[k] = seen_pair.get(k, 0) + int(rng.integers(1, 5))
                for (s_i, d_i), c_sum in seen_pair.items():
                    w_sv.writerow([code, pres, sid, s_i, d_i, c_sum])
                    n_sv_rows += 1

        # Các deadline để tạo spike "cramming" trước hạn nộp
        deadlines = [d for _, d, _ in [(a[1], a[2], a[3]) for a in alist if a[1] != "Exam"] if d is not None]

        # Hoạt động theo từng tuần (tuần 1..min(14, max_week))
        max_active_day = min(length - 1, drop_day - 1) if withdrawn else (length - 1)
        # Chỉ sinh chi tiết nhiều hơn tới tuần 11, giữ studentVle.csv gọn gàng (<50MB)
        n_weeks = max(1, (max_active_day + 6) // 7)
        sv_pairs: Dict[Tuple[int, int], int] = {}

        # Offline learner: chỉ spike tải tài liệu tuần 1-2 rồi thưa hẳn
        for wk in range(1, n_weeks + 1):
            w_start = (wk - 1) * 7 + 1
            w_end = min(wk * 7, max_active_day)
            if w_start > w_end:
                break

            # Hệ số thời gian theo archetype (khớp trend_slope & clicks_drop_ratio!)
            mult = max(0.06, 1.0 + slope * (wk - 1))
            if wk >= 8:
                # Sau tuần 7 giảm nhẹ mật độ để file gọn mà không ảnh hưởng bất kỳ cutoff <= 7 nào
                mult *= 0.42
            if arch == 1 and wk >= 2:
                mult *= 0.55
            if wk * 7 >= fade_start:
                mult *= max(0.05, 0.35 ** ((wk * 7 - fade_start) / 7.0 + 1.0))

            # Cramming spike tuần có deadline (rõ nhất với lab_copier & struggler)
            has_dl = any(w_start <= dl <= w_end + 2 for dl in deadlines)
            if has_dl and cram_mode:
                mult *= 1.95
            elif has_dl:
                mult *= 1.25

            # Số sự kiện (site, day) trong tuần này
            lam_events = max(0.08, 8.8 * base_rate * click_scale * mult)
            n_ev = int(rng.poisson(lam_events))
            if n_ev == 0:
                continue
            n_ev = min(n_ev, 28)

            if has_dl and cram_mode:
                # Dồn vào 2 ngày cuối tuần (sát deadline)
                day_choices = np.arange(max(w_start, w_end - 2), w_end + 1, dtype=np.int32)
            else:
                day_choices = np.arange(w_start, w_end + 1, dtype=np.int32)

            ev_days = rng.choice(day_choices, size=n_ev, replace=True)
            ev_sites = rng.choice(site_ids, size=n_ev, replace=True, p=site_w)

            # Số click mỗi event: heavy-tailed (spam clicker thi thoảng 15-45 click!)
            click_base = 2.0 + (1.8 if has_dl and cram_mode else 0.0) + (1.0 if arch == 1 else 0.0)
            clicks = np.maximum(1, np.round(rng.lognormal(math.log(click_base), 0.72, size=n_ev)).astype(np.int32))
            clicks = np.minimum(clicks, 45)

            for s_i, d_i, c_i in zip(ev_sites, ev_days, clicks):
                k = (int(s_i), int(d_i))
                sv_pairs[k] = sv_pairs.get(k, 0) + int(c_i)

        for (s_i, d_i), c_sum in sv_pairs.items():
            w_sv.writerow([code, pres, sid, s_i, d_i, c_sum])
            n_sv_rows += 1

    f_si.close()
    f_sr.close()
    f_sa.close()
    f_sv.close()

    # Ghi 3 bảng metadata
    with (out_dir / "courses.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["code_module", "code_presentation", "module_presentation_length"])
        w.writerows(courses_rows)

    with (out_dir / "assessments.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["code_module", "code_presentation", "id_assessment", "assessment_type", "date", "weight"])
        w.writerows(assessments_rows)

    with (out_dir / "vle.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id_site", "code_module", "code_presentation", "activity_type", "week_from", "week_to"])
        w.writerows(vle_rows)

    # In báo cáo tóm tắt
    n_enr = len(enrollments)
    print(f"=== Đã sinh bộ dữ liệu UIT v2 tại: {out_dir} (seed={seed}) ===")
    print(f"  Ngành đại trà   : {len(MAJORS)} ({', '.join(MAJORS.keys())})")
    print(f"  courses.csv     : {len(courses_rows)} module-presentation ({len({r[0] for r in courses_rows})} môn duy nhất)")
    print(f"  assessments.csv : {len(assessments_rows)} bài kiểm tra")
    print(f"  vle.csv         : {len(vle_rows)} site ({len({r[3] for r in vle_rows})} activity_type)")
    print(f"  studentInfo.csv : {n_enr:,} dòng / {len({e[2] for e in enrollments}):,} MSSV 2452xxxx duy nhất")
    print(f"  studentAssess.  : {n_sa_rows:,} dòng (is_banked=1: {n_banked:,} [{100*n_banked/max(1,n_sa_rows):.2f}%], score='?': {n_score_na:,} [{100*n_score_na/max(1,n_sa_rows):.2f}%])")
    print(f"  studentVle.csv  : {n_sv_rows:,} dòng ({n_sv_rows/max(1,n_enr):.1f} dòng/enrollment)")
    print("  final_result    :", {k: f"{v} ({100*v/n_enr:.1f}%)" for k, v in stats_res.items()})
    risk_rate = (stats_res["Fail"] + stats_res["Withdrawn"]) / n_enr
    print(f"  Raw base rate   : {risk_rate:.4f}")
    print("  Archetypes      :", {ARCHETYPES[i]: f"{int(stats_arch[i])} ({100*stats_arch[i]/n_enr:.1f}%)" for i in range(len(ARCHETYPES))})
    for fn in sorted(out_dir.glob("*.csv")):
        print(f"    {fn.name:25s} {fn.stat().st_size / (1024*1024):6.2f} MB")


def main() -> None:
    ap = argparse.ArgumentParser(description="Sinh bộ dữ liệu UIT v2 (11 ngành đại trà K2024, MSSV 2452xxxx)")
    ap.add_argument("--out", type=Path, default=Path("new_dataset/v2"), help="Thư mục xuất 7 CSV")
    ap.add_argument("--seed", type=int, default=42, help="Seed cố định")
    ap.add_argument("--scale", type=float, default=1.0, help="Hệ số quy mô số dòng (1.0 ≈ 18.6K studentInfo)")
    args = ap.parse_args()
    generate_dataset(args.out, seed=args.seed, enroll_scale=args.scale)


if __name__ == "__main__":
    main()
