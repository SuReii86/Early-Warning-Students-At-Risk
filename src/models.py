"""Bước 5b — Ba họ mô hình (§5.2, §5.3, §5.4).

Lưu ý quan trọng khác tài liệu: base rate thực tế là 42–45% (đã đếm trên dữ liệu),
KHÔNG phải 20–30%. Đây không phải bài toán imbalance, nên:
  * không dùng ``scale_pos_weight``/``class_weight='balanced'`` (sẽ đẩy xác suất
    lệch khỏi tần suất thật và phá calibration — thứ mà đề tài yêu cầu),
  * không dùng SMOTE.
Thay vào đó, trade-off recall/precision được điều khiển bằng **ngưỡng** chọn trên
validation theo alert budget — cách làm giữ được tính calibrated của xác suất.

"Time-aware" triển khai ở cấp (a) của §5.4: per-week model trên feature lũy kế +
chuỗi clicks theo tuần rời rạc + slope. Không dùng GRU/LSTM: với ~12K dòng train
tabular, §5.4 yêu cầu chỉ thăng cấp (b) khi cải thiện ĐỒNG THỜI recall@k và
calibration vượt khoảng tin cậy — điều kiện gần như không thể đạt ở quy mô này.
"""
from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C

LGBM_PARAMS = dict(
    objective="binary",
    n_estimators=600,
    learning_rate=0.05,
    num_leaves=15,      # cây nông: dữ liệu nhỏ-vừa, chống overfit (§5.3)
    max_depth=4,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=C.SEED,
    verbose=-1,
)


def make_logistic() -> Pipeline:
    """Baseline bắt buộc (§5.2): impute + missing-indicator + chuẩn hóa + L2.

    Missing-indicator là thiết yếu ở tuần 3, nơi 58% sinh viên chưa có điểm nào:
    "chưa có bài đến hạn" phải phân biệt được với "điểm thấp".
    """
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
            (
                "clf",
                # l1_ratio=0 là cách khai L2 ở sklearn >=1.8 (penalty= đã deprecated)
                LogisticRegression(l1_ratio=0.0, C=1.0, max_iter=2000, random_state=C.SEED),
            ),
        ]
    )


def make_boosting():
    """Tree boosting (§5.3). Xử lý missing tự nhiên (learned default direction)."""
    from lightgbm import LGBMClassifier

    return LGBMClassifier(**LGBM_PARAMS)


def make_time_aware(week: int):
    """Time-aware cấp (a) (§5.4): boosting trên feature tôn trọng trục thời gian.

    Khác biệt so với ``make_boosting``: chỉ dùng tập feature thời gian (chuỗi
    clicks theo tuần, slope, delta, gap, tiến độ nộp bài theo deadline đã mở),
    bỏ các feature tổng hợp tĩnh. Mô hình riêng cho từng tuần, nên tự nhiên
    không thể nhìn quá cutoff.
    """
    from lightgbm import LGBMClassifier

    params = dict(LGBM_PARAMS)
    params["n_estimators"] = 800
    params["learning_rate"] = 0.04
    return LGBMClassifier(**params)


def time_aware_feature_subset(all_features: list[str], week: int) -> list[str]:
    """Tập feature mang cấu trúc thời gian cho model time-aware."""
    prefixes = (
        "clicks_w",
        "clicks_delta",
        "clicks_drop_ratio",
        "mean_prev3_clicks",
        "trend_slope",
        "z_trend_slope",
        "rank_trend_slope",
        "z_clicks_delta_3w",
        "rank_clicks_delta_3w",
        "gap_days_last_active",
        "weeks_inactive_tail",
        "first_active_day",
        "cum_active_days",
        "z_cum_active_days",
        "cum_clicks",
        "log_cum_clicks",
        "z_log_cum_clicks",
        "n_late",
        "avg_late_days",
        "max_late_days",
        "n_missed",
        "n_submitted",
        "n_assessments_opened",
        "completion_ratio",
        "days_to_next_deadline",
        "days_since_last_submit",
        "score_trend",
        "has_any_submission",
        "score_missing_flag",
        "n_zero_vle_flag",
    )
    return [f for f in all_features if any(f.startswith(p) for p in prefixes)]


def calibrate(model, X_val, y_val, method: str = "isotonic"):
    """Hiệu chỉnh xác suất trên validation (§6.2).

    Boosting over-confident là chuyện mặc định. Trong hệ thống mà giảng viên đọc
    risk = 0.74 như "74% khả năng", lệch xác suất là lệch niềm tin — nên tài liệu
    cấm báo cáo điểm thô của boosting khi chưa calibrate.

    Model đã fit trên train được đóng băng bằng ``FrozenEstimator`` (sklearn >=1.6
    thay cho ``cv='prefit'`` cũ), calibrator fit riêng trên validation — nên train
    không bị dùng lại và test vẫn sạch.
    """
    from sklearn.frozen import FrozenEstimator

    cal = CalibratedClassifierCV(FrozenEstimator(model), method=method)
    cal.fit(X_val, y_val)
    return cal


def predict_proba(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]
