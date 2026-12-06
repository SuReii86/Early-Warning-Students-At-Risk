#!/usr/bin/env bash
# Chạy lại toàn bộ pipeline từ raw CSV -> metrics -> cảnh báo.
# Deliverable 2 (§11.2): "một lệnh chạy lại toàn bộ".
#
# Hai profile dữ liệu (src/config.py đọc biến môi trường ML_PROFILE):
#   ./run_all.sh                # OULAD gốc (mặc định) -> artifacts/
#   ML_PROFILE=uit ./run_all.sh # bộ dữ liệu UIT mới   -> artifacts_uit/
# Sinh lại bộ dữ liệu UIT:  .venv/bin/python -m new_dataset.gen_dataset
set -euo pipefail
cd "$(dirname "$0")"

PY=.venv/bin/python

OUT_DIR=artifacts
if [ "${ML_PROFILE:-oulad}" = "uit" ]; then OUT_DIR=artifacts_uit; fi
echo "Profile: ${ML_PROFILE:-oulad} -> $OUT_DIR/"

echo "=== [1/7] Nạp dữ liệu + Veracity audit ==="
$PY -W ignore -m src.data_load

echo; echo "=== [2/7] Cohort + nhãn theo cutoff ==="
$PY -W ignore -m src.cohort

echo; echo "=== [3/7] Sinh snapshot tuần 3/5/7 ==="
$PY -W ignore -m src.features

echo; echo "=== [4/7] Test leakage (CHẶN nếu fail) ==="
$PY -W ignore -m src.leakage_tests

echo; echo "=== [5/7] Split theo thời gian ==="
$PY -W ignore -m src.split

echo; echo "=== [6/7] Train 9 cấu hình + calibrate + chốt ngưỡng ==="
$PY -W ignore -m src.train

echo; echo "=== [7/7] Fairness + cảnh báo SHAP ==="
$PY -W ignore -m src.fairness
$PY -W ignore -m src.alerts

echo; echo "Xong. Báo cáo trong $OUT_DIR/reports/"
