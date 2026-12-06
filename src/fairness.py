"""Bước 6d — Đánh giá fairness theo nhóm (§3.5, §6.5, §11.3 tiêu chí 3).

Năm thuộc tính demographic (gender, region, imd_band, age_band, disability)
KHÔNG nằm trong feature space — kiểm tra bằng ``NON_FEATURE_COLS`` ở features.py.
Chúng chỉ được JOIN vào **sau khi** đã dự đoán, đúng thiết kế "evaluation-only".

Chỉ số: demographic parity gap (chênh tỷ lệ cảnh báo), equalized odds gap
(chênh TPR và FPR), và calibration theo nhóm — nếu risk = 0.74 nghĩa là 74%
ở nhóm này nhưng 55% ở nhóm kia thì điểm số không trung thực.

Nhóm metadata khuyết được báo cáo riêng thành 'Unknown', không gộp vào nhóm lớn
nhất (§3.3 mục 6).

Chạy: ``python -m src.fairness``
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config as C
from .metrics import expected_calibration_error

MIN_GROUP_SIZE = 50  # nhóm nhỏ hơn: metric quá nhiễu, báo cáo nhưng không tính gap
GAP_ALERT = 0.10  # ngưỡng chênh lệch cần phân tích nguyên nhân + biện pháp giảm


def group_metrics(df: pd.DataFrame, attr: str, threshold: float) -> pd.DataFrame:
    """Metric theo từng nhóm của một thuộc tính nhạy cảm."""
    rows = []
    for g, sub in df.groupby(attr, dropna=False, observed=True):
        name = "Unknown" if pd.isna(g) else str(g)
        y = sub["y_risk"].to_numpy()
        p = sub["p_cal"].to_numpy()
        yhat = (p >= threshold).astype(int)
        pos, neg = y == 1, y == 0
        rows.append(
            {
                "attribute": attr,
                "group": name,
                "n": len(sub),
                "base_rate": round(float(y.mean()), 4),
                "alert_rate": round(float(yhat.mean()), 4),
                "tpr_recall": round(float(yhat[pos].mean()), 4) if pos.any() else np.nan,
                "fpr": round(float(yhat[neg].mean()), 4) if neg.any() else np.nan,
                "precision": (
                    round(float(y[yhat == 1].mean()), 4) if (yhat == 1).any() else np.nan
                ),
                "mean_pred": round(float(p.mean()), 4),
                "ece": round(expected_calibration_error(y, p), 4),
            }
        )
    return pd.DataFrame(rows).sort_values("n", ascending=False)


def gaps(gm: pd.DataFrame) -> dict:
    """Chênh lệch max-min giữa các nhóm đủ lớn."""
    big = gm[gm["n"] >= MIN_GROUP_SIZE]
    if len(big) < 2:
        return {}

    def spread(col: str) -> float:
        v = big[col].dropna()
        return round(float(v.max() - v.min()), 4) if len(v) >= 2 else np.nan

    # equalized odds gap = max(TPR gap, FPR gap). Phải loại NaN trước khi max:
    # max(nan, valid) trả về nan và làm MẤT tín hiệu bất công có thật khi một
    # trong hai vế không tính được (nhóm chỉ có toàn dương hoặc toàn âm).
    tpr_gap = spread("tpr_recall")
    fpr_gap = spread("fpr")
    valid = [v for v in (tpr_gap, fpr_gap) if not np.isnan(v)]

    return {
        "attribute": gm["attribute"].iloc[0],
        "n_groups_compared": len(big),
        "demographic_parity_gap": spread("alert_rate"),
        "tpr_gap": tpr_gap,
        "fpr_gap": fpr_gap,
        "equalized_odds_gap": round(float(max(valid)), 4) if valid else np.nan,
        "calibration_ece_gap": spread("ece"),
        "worst_tpr_group": (
            str(big.loc[big["tpr_recall"].idxmin(), "group"])
            if big["tpr_recall"].notna().any() else None
        ),
        "worst_tpr": (
            round(float(big["tpr_recall"].min()), 4)
            if big["tpr_recall"].notna().any() else None
        ),
    }


def assert_no_sensitive_in_features() -> list[str]:
    """Bằng chứng cho §3.5: demographic không có trong feature space của model."""
    import pickle

    violations = []
    from .features import NON_FEATURE_COLS

    for col in C.SENSITIVE_COLS:
        assert col in NON_FEATURE_COLS, f"{col} không bị loại khỏi feature space"
    for pkl in sorted(C.MODEL_DIR.glob("*.pkl")):
        with open(pkl, "rb") as f:
            feats = pickle.load(f)["features"]
        hits = [f for f in feats if any(s in f for s in C.SENSITIVE_COLS)]
        if hits:
            violations.append(f"{pkl.name}: {hits}")
    return violations


def main() -> None:
    C.ensure_dirs()
    preds = pd.read_parquet(C.REPORT_DIR / "06_test_predictions.parquet")
    with open(C.REPORT_DIR / "06_locked_thresholds.json") as f:
        locked = json.load(f)["thresholds"]

    viol = assert_no_sensitive_in_features()
    print("Kiểm tra §3.5 (demographic không làm feature):",
          "PASS" if not viol else f"FAIL {viol}")

    si = pd.read_parquet(C.PARQUET_DIR / "studentInfo.parquet")
    # JOIN demographic CHỈ ở bước này, sau khi đã có dự đoán
    df = preds.merge(
        si[list(C.KEYS) + list(C.SENSITIVE_COLS)], on=list(C.KEYS), how="left",
        validate="many_to_one",
    )

    gm_all, gap_all = [], []
    for (model, week), sub in df.groupby(["model", "week"]):
        tau = locked[f"{model}_w{week}"]["recall_floor"]
        for attr in C.SENSITIVE_COLS:
            gm = group_metrics(sub, attr, tau)
            gm.insert(0, "model", model)
            gm.insert(1, "week", week)
            gm_all.append(gm)
            g = gaps(gm)
            if g:
                g.update({"model": model, "week": int(week), "threshold": tau})
                gap_all.append(g)

    gm_df = pd.concat(gm_all, ignore_index=True)
    gap_df = pd.DataFrame(gap_all)
    gm_df.to_csv(C.REPORT_DIR / "07_fairness_by_group.csv", index=False)
    gap_df.to_csv(C.REPORT_DIR / "07_fairness_gaps.csv", index=False)

    if gap_df.empty:
        print(
            "\nKhông tính được fairness gaps: mọi nhóm đều dưới MIN_GROUP_SIZE "
            f"({MIN_GROUP_SIZE}) — dataset quá nhỏ. Metric theo nhóm vẫn được ghi "
            "trong 07_fairness_by_group.csv để tham khảo."
        )
        return

    print("\nFairness gaps — model tốt nhất (boosting), mọi thuộc tính:")
    best = gap_df[gap_df["model"] == "boosting"][
        ["week", "attribute", "n_groups_compared", "demographic_parity_gap",
         "tpr_gap", "fpr_gap", "calibration_ece_gap", "worst_tpr_group", "worst_tpr"]
    ]
    print(best.to_string(index=False))

    flagged = gap_df[gap_df["equalized_odds_gap"] > GAP_ALERT]
    print(
        f"\n{len(flagged)}/{len(gap_df)} cấu hình (model×week×attribute) có "
        f"equalized odds gap > {GAP_ALERT} -> cần phân tích nguyên nhân "
        f"và biện pháp giảm (§11.3 tiêu chí 3)"
    )
    if not flagged.empty:
        print(
            flagged[["model", "week", "attribute", "equalized_odds_gap",
                     "worst_tpr_group", "worst_tpr"]]
            .sort_values("equalized_odds_gap", ascending=False)
            .head(12).to_string(index=False)
        )


if __name__ == "__main__":
    main()
