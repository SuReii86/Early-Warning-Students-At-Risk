"""Bước 6a — Bộ metric đánh giá (§6.1, §6.2).

Metric chính là recall nhóm risk: bỏ sót một sinh viên có nguy cơ là mất một cơ
hội can thiệp, trong khi một cảnh báo nhầm chỉ tốn ~15 phút của giảng viên.

Riêng APW (Alerts Per Week per Instructor) là metric vận hành: ngưỡng nào cho
recall cao mà sinh 30 cảnh báo/tuần thì không dùng được trong thực tế.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)

CLASS_SIZE = 120  # quy mô lớp giả định để quy đổi APW (§6.1)


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    """ECE = sum_b (n_b/N) * |acc(b) - conf(b)| trên các bin xác suất."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def reliability_curve(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        rows.append(
            {
                "bin": b,
                "bin_lo": edges[b],
                "bin_hi": edges[b + 1],
                "n": int(m.sum()),
                "mean_pred": float(p[m].mean()) if m.any() else np.nan,
                "frac_actual": float(y[m].mean()) if m.any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def recall_at_k(y: np.ndarray, p: np.ndarray, k_frac: float) -> float:
    """Recall trong top-k% sinh viên có điểm risk cao nhất.

    Góc nhìn xếp hạng, khớp ràng buộc "thời gian can thiệp là tài nguyên khan hiếm".
    """
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    k = max(1, int(round(k_frac * len(y))))
    top = np.argsort(-p)[:k]
    return float(y[top].sum() / n_pos)


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Khoảng tin cậy Wilson 95% cho recall (§3.2 yêu cầu báo cáo kèm recall)."""
    if total == 0:
        return (float("nan"), float("nan"))
    phat = successes / total
    denom = 1 + z**2 / total
    centre = (phat + z**2 / (2 * total)) / denom
    half = z * np.sqrt(phat * (1 - phat) / total + z**2 / (4 * total**2)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def evaluate(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    """Toàn bộ metric suite tại một ngưỡng cho trước."""
    yhat = (p >= threshold).astype(int)
    tp = int(((yhat == 1) & (y == 1)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum())
    tn = int(((yhat == 0) & (y == 0)).sum())

    recall = tp / (tp + fn) if tp + fn else float("nan")
    precision = tp / (tp + fp) if tp + fp else float("nan")
    f2 = (
        5 * precision * recall / (4 * precision + recall)
        if precision + recall > 0 and not np.isnan(precision)
        else float("nan")
    )
    lo, hi = wilson_ci(tp, tp + fn)
    alert_rate = yhat.mean()
    return {
        "threshold": round(float(threshold), 4),
        "recall": round(recall, 4),
        "recall_ci_lo": round(lo, 4),
        "recall_ci_hi": round(hi, 4),
        "precision": round(float(precision), 4),
        "f2": round(float(f2), 4),
        "specificity": round(tn / (tn + fp), 4) if tn + fp else float("nan"),
        "alert_rate": round(float(alert_rate), 4),
        "apw_per_120": round(float(alert_rate) * CLASS_SIZE, 1),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "brier": round(float(brier_score_loss(y, p)), 4),
        "ece": round(expected_calibration_error(y, p), 4),
        "recall_at_10pct": round(recall_at_k(y, p, 0.10), 4),
        "recall_at_20pct": round(recall_at_k(y, p, 0.20), 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": int(len(y)),
        "base_rate": round(float(y.mean()), 4),
    }


def pick_threshold_by_budget(y: np.ndarray, p: np.ndarray, apw_budget: float = 10.0,
                             class_size: int = CLASS_SIZE) -> float:
    """Chọn ngưỡng trên VALIDATION theo alert budget của giảng viên (§6.1).

    Không chọn theo F1: ngưỡng phải sinh ra số cảnh báo mà giảng viên xử lý nổi
    (~10 cảnh báo/tuần với lớp 120 sinh viên, 15 phút mỗi cảnh báo).
    Trong số các ngưỡng thỏa budget, lấy ngưỡng cho recall cao nhất.
    """
    max_rate = apw_budget / class_size
    grid = np.quantile(p, np.linspace(0.0, 1.0, 501))
    best_t, best_recall = 1.0, -1.0
    for t in np.unique(grid):
        yhat = p >= t
        if yhat.mean() > max_rate:
            continue
        r = (yhat & (y == 1)).sum() / max(1, y.sum())
        if r > best_recall:
            best_t, best_recall = float(t), float(r)
    return best_t
