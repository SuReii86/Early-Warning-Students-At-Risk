"""Bước 7 — Sinh cảnh báo kèm giải thích SHAP (§6.3 explainability, §8.2 alert design).

Mục tiêu: sinh đúng dạng câu kim chỉ nam của đề tài —

    "Tuần 5, sinh viên có risk = 0.74 vì giảm VLE activity + trễ 2 bài
     -> hệ thống đề xuất giảng viên kiểm tra, không tự động xử phạt."

Bốn nguyên tắc bắt buộc của §1.1.3, cài trực tiếp vào output:
  1. xác suất (đã calibrate), không phải nhãn tuyệt đối;
  2. giải thích đi kèm cảnh báo (top-k SHAP khớp giá trị feature thật);
  3. human-in-the-loop: hành động đề xuất là "kiểm tra/liên hệ", không bao giờ
     là xử phạt, chặn đăng ký hay điều chỉnh học bổng;
  4. kèm disclaimer: tín hiệu hỗ trợ, không phải đánh giá năng lực.

Chạy: ``python -m src.alerts``
"""
from __future__ import annotations

import json
import pickle

import numpy as np
import pandas as pd

from . import config as C
from .features import feature_columns
from .split import split_snapshot

DISCLAIMER = (
    "Đây là tín hiệu hỗ trợ dựa trên hành vi học tập đến thời điểm cắt dữ liệu, "
    "KHÔNG phải đánh giá năng lực sinh viên. Quyết định can thiệp thuộc về giảng viên."
)

# Diễn giải feature sang ngôn ngữ giảng viên đọc được. Chỉ mô tả HÀNH VI
# tương tác với môn học, không mô tả con người.
FEATURE_PHRASES: dict[str, str] = {
    "cum_clicks": "tổng tương tác LMS",
    "log_cum_clicks": "tổng tương tác LMS",
    "z_log_cum_clicks": "tổng tương tác LMS so với mặt bằng môn",
    "z_cum_clicks": "tổng tương tác LMS so với mặt bằng môn",
    "rank_cum_clicks": "xếp hạng tương tác LMS trong môn",
    "rank_log_cum_clicks": "xếp hạng tương tác LMS trong môn",
    "cum_active_days": "số ngày có truy cập VLE",
    "z_cum_active_days": "số ngày truy cập VLE so với mặt bằng môn",
    "rank_cum_active_days": "xếp hạng số ngày truy cập VLE",
    "cum_sites": "số tài liệu đã truy cập",
    "z_cum_sites": "số tài liệu truy cập so với mặt bằng môn",
    "rank_cum_sites": "xếp hạng số tài liệu truy cập",
    "cum_events": "số lượt truy cập VLE",
    "clicks_delta_w1": "thay đổi tương tác so với tuần trước",
    "clicks_delta_3w": "giảm tương tác VLE so với 3 tuần trước",
    "z_clicks_delta_3w": "giảm tương tác VLE so với 3 tuần trước",
    "rank_clicks_delta_3w": "xu hướng tương tác so với bạn cùng môn",
    "clicks_drop_ratio": "tỷ lệ suy giảm tương tác VLE",
    "mean_prev3_clicks": "mức tương tác 3 tuần gần nhất",
    "trend_slope": "xu hướng tương tác VLE đi xuống",
    "z_trend_slope": "xu hướng tương tác VLE so với mặt bằng môn",
    "rank_trend_slope": "xu hướng tương tác so với bạn cùng môn",
    "gap_days_last_active": "số ngày không truy cập VLE",
    "weeks_inactive_tail": "số tuần liên tiếp không hoạt động",
    "clicks_per_active_day": "cường độ học mỗi ngày truy cập",
    "z_clicks_per_active_day": "cường độ học so với mặt bằng môn",
    "rank_clicks_per_active_day": "xếp hạng cường độ học trong môn",
    "first_active_day": "thời điểm bắt đầu truy cập môn",
    "n_activity_types": "mức đa dạng loại tài nguyên sử dụng",
    "z_n_activity_types": "đa dạng tài nguyên so với mặt bằng môn",
    "rank_n_activity_types": "xếp hạng đa dạng tài nguyên",
    "forum_ratio": "mức tham gia diễn đàn",
    "n_forumng": "số diễn đàn đã truy cập",
    "n_quiz": "số quiz đã truy cập",
    "n_resource": "số tài liệu đã mở",
    "n_oucontent": "số bài học đã mở",
    "n_subpage": "số trang môn học đã mở",
    "n_url": "số liên kết đã mở",
    "n_late": "số bài nộp trễ",
    "avg_late_days": "độ trễ trung bình khi nộp bài",
    "max_late_days": "độ trễ lớn nhất khi nộp bài",
    "n_missed": "số bài quá hạn chưa nộp",
    "n_submitted": "số bài đã nộp",
    "n_assessments_opened": "số bài đã đến hạn",
    "completion_ratio": "tỷ lệ hoàn thành bài tập",
    "has_any_submission": "chưa nộp bài nào",
    "days_since_last_submit": "số ngày từ lần nộp bài cuối",
    "days_to_next_deadline": "khoảng cách tới deadline kế tiếp",
    "avg_score": "điểm quá trình",
    "avg_score_weighted": "điểm quá trình có trọng số",
    "z_avg_score_weighted": "điểm quá trình so với mặt bằng môn",
    "rank_avg_score_weighted": "xếp hạng điểm quá trình trong môn",
    "min_score": "điểm thấp nhất đã nhận",
    "avg_tma": "điểm bài tự luận (TMA)",
    "z_avg_tma": "điểm TMA so với mặt bằng môn",
    "rank_avg_tma": "xếp hạng điểm TMA",
    "avg_cma": "điểm bài máy chấm (CMA)",
    "n_tma_submitted": "số bài TMA đã nộp",
    "n_cma_submitted": "số bài CMA đã nộp",
    "score_trend": "xu hướng điểm đi xuống",
    "score_missing_flag": "chưa có điểm quá trình nào",
    "n_zero_vle_flag": "không có tương tác VLE nào",
    "num_of_prev_attempts": "số lần học lại môn",
    "studied_credits": "số tín chỉ đang học",
    "date_registration": "thời điểm đăng ký môn",
    "has_any_interaction": "chưa có tương tác VLE nào",
    "weight_opened": "tổng trọng số bài đã đến hạn",
    "weeks_inactive_tail": "nhiều tuần liên tiếp không hoạt động",
    "n_tma_submitted": "số bài TMA đã nộp",
    "n_cma_submitted": "số bài CMA đã nộp",
    "min_score": "điểm thấp nhất đã nhận",
    "cum_events": "số lượt truy cập VLE",
}
# Thêm các feature clicks_w1..w7 theo tuần một cách động
FEATURE_PHRASES.update({f"clicks_w{i}": f"tương tác VLE tuần {i}" for i in range(1, 8)})

ACTIONS = (
    "Gửi email hỏi thăm tình hình học tập",
    "Đề nghị gặp cố vấn học tập",
    "Giới thiệu nhóm học tập / giờ hỗ trợ của môn",
)


def phrase(feat: str, value: float, shap_val: float) -> str:
    """Diễn giải một đóng góp SHAP thành cụm từ cho giảng viên.

    HƯỚNG phải suy từ GIÁ TRỊ feature thật, không từ dấu SHAP: build_alerts chỉ
    lấy các đóng góp dương (đẩy risk lên), nên nếu dùng dấu SHAP thì mọi feature
    đều bị gán chữ "thấp" — kể cả khi sinh viên có giá trị CAO bất thường và
    chính giá trị cao đó mới là lý do cảnh báo.
    """
    base = FEATURE_PHRASES.get(feat, feat)
    if feat == "n_late" and value > 0:
        return f"trễ {int(value)} bài"
    if feat == "n_missed" and value > 0:
        return f"{int(value)} bài quá hạn chưa nộp"
    if feat == "gap_days_last_active" and value > 0:
        return f"không truy cập VLE {int(value)} ngày"
    if feat == "clicks_drop_ratio" and value < 0:
        return f"giảm tương tác VLE {abs(value) * 100:.0f}%"
    if feat.startswith("clicks_w") and feat[8:].isdigit():
        return f"tương tác tuần {feat[8:]} thấp"
    if feat in ("score_missing_flag", "n_zero_vle_flag", "has_any_submission",
                "weight_opened", "weeks_inactive_tail"):
        return base
    # z-score/rank âm = thấp hơn mặt bằng môn; dương = cao hơn
    if feat.startswith(("z_", "rank_")):
        return f"{base} thấp" if value < 0 else f"{base} cao"
    # Feature ngày/gap: giá trị càng lớn càng xấu (cách đây lâu / trễ nhiều)
    if feat in ("days_since_last_submit", "days_to_next_deadline", "avg_late_days",
                "max_late_days", "num_of_prev_attempts", "date_registration"):
        return f"{base} bất thường"
    # Với giá trị tuyệt đối (số bài, điểm, click) không đoán hướng bằng dấu SHAP
    return base


def build_alerts(model_name: str, week: int, top_k: int = 3,
                 max_alerts: int | None = None) -> pd.DataFrame:
    """Sinh danh sách cảnh báo cho test set tại một cutoff.

    SHAP được tính trên **model gốc** (TreeExplainer chính xác cho tree), còn
    xác suất hiển thị là xác suất **đã calibrate** — SHAP giải thích thứ tự
    xếp hạng, calibration làm cho con số 0.74 đọc được như "74%".
    """
    import shap

    with open(C.MODEL_DIR / f"{model_name}_w{week}.pkl", "rb") as f:
        bundle = pickle.load(f)
    model, feats = bundle["model"], bundle["features"]

    snap = pd.read_parquet(C.SNAPSHOT_DIR / f"snapshot_w{week}.parquet")
    test = split_snapshot(snap)["test"].reset_index(drop=True)
    X = test[feats].to_numpy(dtype="float64")

    with open(C.REPORT_DIR / "06_locked_thresholds.json") as f:
        tau = json.load(f)["thresholds"][f"{model_name}_w{week}"]["recall_floor"]

    cal = bundle["calibrator"]
    p = cal.predict_proba(X)[:, 1]

    explainer = shap.TreeExplainer(model)
    sv = explainer.shap_values(X)
    if isinstance(sv, list):          # một số phiên bản trả list theo class
        sv = sv[1]
    if sv.ndim == 3:                  # (n, p, n_classes)
        sv = sv[:, :, 1]

    flagged = np.where(p >= tau)[0]
    order = flagged[np.argsort(-p[flagged])]
    if max_alerts is not None:
        order = order[:max_alerts]

    rows = []
    for i in order:
        contrib = sv[i]
        top = np.argsort(-contrib)[:top_k]
        reasons, evidence = [], []
        for j in top:
            if contrib[j] <= 0:
                continue
            fname = feats[j]
            val = float(X[i, j])
            reasons.append(phrase(fname, val, float(contrib[j])))
            evidence.append(
                {"feature": fname, "value": None if np.isnan(val) else round(val, 3),
                 "shap": round(float(contrib[j]), 4)}
            )
        rows.append(
            {
                "week": week,
                "model": model_name,
                "code_module": test.at[i, "code_module"],
                "code_presentation": test.at[i, "code_presentation"],
                "id_student": int(test.at[i, "id_student"]),
                "risk": round(float(p[i]), 3),
                "threshold": round(float(tau), 3),
                "reasons": " + ".join(reasons) if reasons else "tổng hợp nhiều yếu tố",
                "evidence_json": json.dumps(evidence, ensure_ascii=False),
                "suggested_actions": " | ".join(ACTIONS),
                "disclaimer": DISCLAIMER,
                "y_risk_actual": int(test.at[i, "y_risk"]),
            }
        )
    out = pd.DataFrame(rows)
    out.attrs["n_test"] = len(test)
    return out


def alert_sentence(row: pd.Series) -> str:
    """Câu cảnh báo đúng dạng kim chỉ nam của đề tài."""
    return (
        f"Tuần {row['week']}, sinh viên {row['id_student']} "
        f"({row['code_module']}/{row['code_presentation']}) có risk = {row['risk']:.2f} "
        f"vì {row['reasons']} -> đề xuất giảng viên kiểm tra, không tự động xử phạt."
    )


def spot_check(alerts: pd.DataFrame, week: int, n: int = 10,
               seed: int = C.SEED) -> pd.DataFrame:
    """§11.3 tiêu chí 4: giá trị SHAP hiển thị phải khớp feature THẬT của chính
    sinh viên đó. Lấy ngẫu nhiên n cảnh báo, truy ngược về snapshot để đối chiếu.
    """
    snap = pd.read_parquet(C.SNAPSHOT_DIR / f"snapshot_w{week}.parquet")
    idx = snap.set_index(list(C.KEYS))
    sample = alerts.sample(min(n, len(alerts)), random_state=seed)
    rows = []
    for _, a in sample.iterrows():
        key = (a["code_module"], a["code_presentation"], a["id_student"])
        for ev in json.loads(a["evidence_json"]):
            actual = idx.at[key, ev["feature"]]
            actual = None if pd.isna(actual) else round(float(actual), 3)
            rows.append(
                {
                    "id_student": a["id_student"], "week": week,
                    "feature": ev["feature"],
                    "value_in_alert": ev["value"], "value_in_snapshot": actual,
                    "match": (ev["value"] is None and actual is None)
                    or (ev["value"] is not None and actual is not None
                        and abs(ev["value"] - actual) < 1e-3),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    C.ensure_dirs()
    all_alerts, checks = [], []
    for week in C.CUTOFF_WEEKS:
        al = build_alerts("boosting", week)
        all_alerts.append(al)
        checks.append(spot_check(al, week))
        print(
            f"w={week}: {len(al):,} cảnh báo / {al.attrs['n_test']:,} sinh viên test "
            f"({len(al) / al.attrs['n_test']:.1%}), "
            f"precision thực tế = {al['y_risk_actual'].mean():.3f}"
        )

    alerts = pd.concat(all_alerts, ignore_index=True)
    alerts.to_csv(C.REPORT_DIR / "08_alerts.csv", index=False)
    chk = pd.concat(checks, ignore_index=True)
    chk.to_csv(C.REPORT_DIR / "08_shap_spot_check.csv", index=False)

    n_ok = int(chk["match"].sum())
    print(
        f"\nSpot-check SHAP (§11.3 tiêu chí 4): {n_ok}/{len(chk)} giá trị khớp snapshot "
        f"-> {'PASS' if n_ok == len(chk) else 'FAIL'}"
    )

    print("\nVí dụ cảnh báo tuần 5 (5 trường hợp risk cao nhất):")
    w5 = alerts[alerts["week"] == 5].head(5)
    for _, r in w5.iterrows():
        print("  " + alert_sentence(r))
    print(f"\n  Disclaimer kèm mọi cảnh báo: {DISCLAIMER}")


if __name__ == "__main__":
    main()
