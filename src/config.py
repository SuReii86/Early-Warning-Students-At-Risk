"""Cấu hình trung tâm cho pipeline cảnh báo sớm (OULAD).

Mọi hằng số dùng chung nằm ở đây để experiment log có thể hash lại được.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --- DATA PROFILE -----------------------------------------------------------
# Chọn nguồn dữ liệu qua biến môi trường ML_PROFILE (mặc định oulad để giữ
# khả năng tái lập kết quả cũ). Không cần sửa logic ở bất kỳ module nào khác.
#
#   ./run_all.sh                       # chạy OULAD như cũ
#   ML_PROFILE=uit ./run_all.sh        # chạy bộ dữ liệu UIT mới (OULAD-format)
DATA_PROFILE = os.environ.get("ML_PROFILE", "oulad").strip().lower()

if DATA_PROFILE == "uit":
    RAW_DIR = PROJECT_ROOT / "new_dataset" / "csv"
    ARTIFACT_DIR = PROJECT_ROOT / "artifacts_uit"
    TRAIN_PRESENTATIONS = ("2024A", "2024B", "2025A", "2025B", "2026A")
    VAL_PRESENTATIONS = ("2026B",)
    TEST_PRESENTATIONS = ("2027A",)
elif DATA_PROFILE == "oulad":
    RAW_DIR = PROJECT_ROOT / "open+university+learning+analytics+dataset"
    ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
    TRAIN_PRESENTATIONS = ("2013B", "2013J")
    VAL_PRESENTATIONS = ("2014B",)
    TEST_PRESENTATIONS = ("2014J",)
else:
    raise ValueError(f"ML_PROFILE không hợp lệ: {DATA_PROFILE!r} (chọn 'oulad' hoặc 'uit')")

PARQUET_DIR = ARTIFACT_DIR / "parquet"
SNAPSHOT_DIR = ARTIFACT_DIR / "snapshots"
REPORT_DIR = ARTIFACT_DIR / "reports"
MODEL_DIR = ARTIFACT_DIR / "models"

# --- Quy ước bài toán ------------------------------------------------------
# Mốc dự đoán (tuần học). cutoff(w) = 7*w ngày kể từ ngày bắt đầu presentation
# (OULAD đã quy mọi cột `date` về số ngày tương đối, nên t0 = 0).
CUTOFF_WEEKS = (3, 5, 7)

# Nhãn dương: sinh viên rớt hoặc rút môn (§2.2 tài liệu hướng dẫn).
RISK_LABELS = ("Fail", "Withdrawn")

# Khóa tự nhiên của một quan sát: một sinh viên trong một module-presentation.
KEYS = ("code_module", "code_presentation", "id_student")

# --- Split theo thời gian (§3.4) -------------------------------------------
# Huấn luyện trên quá khứ, dự đoán học kỳ sau — mô phỏng điều kiện vận hành.
# TRAIN/VAL/TEST_PRESENTATIONS được định nghĩa theo DATA_PROFILE ở trên.

# --- Thuộc tính nhạy cảm (§3.5) -------------------------------------------
# CHỈ dùng để đo fairness sau khi dự đoán. Tuyệt đối không vào feature space.
SENSITIVE_COLS = ("gender", "region", "imd_band", "age_band", "disability")

# Metadata hành vi/hành chính được phép làm feature (không phải demographic).
ALLOWED_META_COLS = ("num_of_prev_attempts", "studied_credits", "date_registration")

# --- Hằng số kỹ thuật ------------------------------------------------------
SEED = 42
CLICK_WINSOR_QUANTILE = 0.99  # §4.1.2: chặn sinh viên "spam click"
NA_TOKENS = ("?",)  # OULAD dùng '?' cho giá trị khuyết, KHÔNG dùng -1


def ensure_dirs() -> None:
    for d in (ARTIFACT_DIR, PARQUET_DIR, SNAPSHOT_DIR, REPORT_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)
