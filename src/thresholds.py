"""Bước 6c — Chính sách ngưỡng và đường biên trade-off (§6.1, §11.3 tiêu chí 6).

PHÁT HIỆN QUAN TRỌNG (lý do module này tồn tại)
------------------------------------------------
Hai tiêu chí nghiệm thu của tài liệu hướng dẫn không thể cùng đạt:

  * §11.3 tiêu chí 1: recall >= 0.70 ở tuần 5
  * §6.1: alert budget ~8-10 cảnh báo/tuần cho lớp 120 sinh viên

Với base rate thực đo trên test 2014J là 0.378, số cảnh báo tối thiểu để đạt
recall 0.70 là 0.70 * 0.378 * 120 = 31.7 cảnh báo/tuần — và đó là trường hợp
precision = 100%, tức mọi cảnh báo đều đúng. Trần recall khi chỉ phát 10 cảnh
báo/tuần là 10/120/0.378 = 0.221, bất kể mô hình tốt đến đâu.

Nguyên nhân: tài liệu giả định base rate 20-30%, nhưng dữ liệu thật là 42-53%
(xem báo cáo 02_cohort_label.csv). Khi hơn một phần ba lớp thực sự có nguy cơ,
"sàng lọc 8 người mỗi tuần" không còn là bài toán cảnh báo sớm nữa.

Cách xử lý: không tự chọn một bên. Module này xuất **đường biên đầy đủ**
recall × precision × APW và ba điểm vận hành có tên, để người quyết định chính
sách chọn, đúng tinh thần human-in-the-loop của đề tài.

Chạy: ``python -m src.thresholds``
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C
from .metrics import CLASS_SIZE, evaluate

RECALL_TARGETS = {3: 0.60, 5: 0.70, 7: 0.80}  # §11.3 tiêu chí 1
PRECISION_FLOOR = 0.50  # §11.1 tuần 8
APW_BUDGET = 10.0  # §6.1


def frontier(y: np.ndarray, p: np.ndarray, n_points: int = 60) -> pd.DataFrame:
    """Đường biên: mỗi dòng là một ngưỡng với recall/precision/APW tương ứng."""
    taus = np.unique(np.quantile(p, np.linspace(0.01, 0.99, n_points)))
    rows = []
    for t in taus:
        m = evaluate(y, p, float(t))
        rows.append(
            {k: m[k] for k in ("threshold", "recall", "precision", "f2", "alert_rate", "apw_per_120")}
        )
    return pd.DataFrame(rows)


def pick_by_recall_floor(y: np.ndarray, p: np.ndarray, target: float) -> float:
    """Ngưỡng thấp nhất-có-thể vẫn đạt recall >= target, tối đa precision.

    Đây là chính sách khớp tiêu chí nghiệm thu chính của đề tài (recall-first).
    """
    fr = frontier(y, p, n_points=400)
    ok = fr[fr["recall"] >= target]
    if ok.empty:
        # Không ngưỡng nào đạt recall mục tiêu: chọn ngưỡng CAO nhất (bảo thủ
        # nhất) để hạn chế false positive, không phải thấp nhất — vì chọn min
        # sẽ cảnh báo gần hết lớp (APW cực lớn) mà vẫn không đạt recall.
        return float(fr["threshold"].max())
    return float(ok.loc[ok["precision"].idxmax(), "threshold"])


def pick_by_precision_floor(y: np.ndarray, p: np.ndarray, floor: float = PRECISION_FLOOR) -> float:
    """Ngưỡng cho recall cao nhất trong số các ngưỡng có precision >= floor.

    Chính sách của §11.1 tuần 8: giữ precision đủ cao để giảng viên không mất
    niềm tin, rồi mới tối đa recall.
    """
    fr = frontier(y, p, n_points=400)
    ok = fr[fr["precision"] >= floor]
    if ok.empty:
        return float(fr["threshold"].max())
    return float(ok.loc[ok["recall"].idxmax(), "threshold"])


def pick_by_budget(y: np.ndarray, p: np.ndarray, apw: float = APW_BUDGET) -> float:
    from .metrics import pick_threshold_by_budget

    return pick_threshold_by_budget(y, p, apw_budget=apw)


POLICIES = {
    "recall_floor": "đạt recall mục tiêu của §11.3 (tiêu chí nghiệm thu chính)",
    "precision_floor_050": "precision >= 0.50 rồi tối đa recall (§11.1 tuần 8)",
    "apw_budget_10": "<= 10 cảnh báo/tuần/lớp 120 SV (§6.1) — chặn trần recall",
}


def pick_all(y_val: np.ndarray, p_val: np.ndarray, week: int) -> dict[str, float]:
    return {
        "recall_floor": pick_by_recall_floor(y_val, p_val, RECALL_TARGETS[week]),
        "precision_floor_050": pick_by_precision_floor(y_val, p_val),
        "apw_budget_10": pick_by_budget(y_val, p_val),
    }


def feasibility_table(preds: pd.DataFrame) -> pd.DataFrame:
    """Bằng chứng số học cho mâu thuẫn giữa hai tiêu chí nghiệm thu."""
    rows = []
    for week, g in preds.groupby("week"):
        br = float(g["y_risk"].mean())
        target = RECALL_TARGETS[int(week)]
        rows.append(
            {
                "week": int(week),
                "test_base_rate": round(br, 4),
                "recall_target_doc": target,
                "min_alert_rate_needed": round(target * br, 4),
                "min_apw_needed_perfect_precision": round(target * br * CLASS_SIZE, 1),
                "apw_budget_doc": APW_BUDGET,
                "recall_ceiling_at_budget": round(min(1.0, (APW_BUDGET / CLASS_SIZE) / br), 4),
                "compatible": bool(target * br * CLASS_SIZE <= APW_BUDGET),
            }
        )
    return pd.DataFrame(rows)
