"""Bước 5c+6b — Train 9 cấu hình, calibrate, chốt ngưỡng, đánh giá trên test.

Kỷ luật quan trọng nhất của bước này (§11.1 tuần 8, §11.3 tiêu chí 1):
ngưỡng tau được chọn trên VALIDATION rồi **khóa cứng**; test set chỉ được chấm
một lần với ngưỡng đã khóa. Ngưỡng đã khóa được ghi ra
``artifacts/reports/06_locked_thresholds.json`` để commit vào git làm bằng chứng.

Chạy: ``python -m src.train``
"""
from __future__ import annotations

import json
import subprocess
import time

import numpy as np
import pandas as pd

from . import config as C
from . import models as M
from .features import feature_columns
from .metrics import evaluate, reliability_curve
from .split import assert_no_student_overlap, split_snapshot
from .thresholds import POLICIES, feasibility_table, pick_all

APW_BUDGET = 10.0  # cảnh báo/tuần/giảng viên cho lớp 120 sinh viên (§6.1)
MODEL_NAMES = ("logistic", "boosting", "time_aware")


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=C.PROJECT_ROOT, capture_output=True, text=True, timeout=5,
        )
        return out.stdout.strip() or "no-git"
    except Exception:
        return "no-git"


def build_xy(parts: dict[str, pd.DataFrame], feats: list[str]):
    data = {}
    for name, df in parts.items():
        data[name] = (
            df[feats].to_numpy(dtype="float64"),
            df["y_risk"].to_numpy(dtype="int64"),
        )
    return data


def run_one(model_name: str, week: int, parts: dict[str, pd.DataFrame],
            all_feats: list[str]) -> dict:
    feats = (
        M.time_aware_feature_subset(all_feats, week)
        if model_name == "time_aware"
        else all_feats
    )
    # Loại cột không có giá trị quan sát nào trên train (vd. avg_cma ở module
    # không có bài CMA đến hạn): không impute được, và giữ lại chỉ thêm nhiễu.
    usable = parts["train"][feats].notna().any()
    feats = [f for f in feats if usable[f]]
    data = build_xy(parts, feats)
    (Xtr, ytr), (Xva, yva), (Xte, yte) = data["train"], data["val"], data["test"]

    t0 = time.time()
    if model_name == "logistic":
        model = M.make_logistic()
    elif model_name == "boosting":
        model = M.make_boosting()
    else:
        model = M.make_time_aware(week)

    # LightGBM không nhận NaN qua pipeline sklearn impute -> fit trực tiếp,
    # để nó tự học hướng mặc định cho missing (ưu điểm của §5.3).
    model.fit(Xtr, ytr)

    p_val_raw = M.predict_proba(model, Xva)
    p_test_raw = M.predict_proba(model, Xte)

    # Calibrate trên validation, áp cho test (§6.2)
    cal = M.calibrate(model, Xva, yva, method="isotonic")
    p_val_cal = M.predict_proba(cal, Xva)
    p_test_cal = M.predict_proba(cal, Xte)

    # --- chốt ngưỡng trên VALIDATION (đã calibrate), rồi khóa ---
    # Ba chính sách vì hai tiêu chí nghiệm thu của tài liệu loại trừ nhau về
    # mặt toán học ở base rate thật — xem src/thresholds.py.
    taus = pick_all(yva, p_val_cal, week)
    tau = taus["recall_floor"]  # chính sách chính: recall-first theo §11.3

    res = {
        "model": model_name,
        "week": week,
        "n_features": len(feats),
        "n_train": len(Xtr),
        "fit_seconds": round(time.time() - t0, 2),
        "locked_threshold": round(float(tau), 4),
        "locked_thresholds_all": {k: round(float(v), 4) for k, v in taus.items()},
        "val_raw": evaluate(yva, p_val_raw, tau),
        "val_cal": evaluate(yva, p_val_cal, tau),
        "test_raw": evaluate(yte, p_test_raw, tau),
        "test_cal": evaluate(yte, p_test_cal, tau),
    }
    # đánh giá test dưới từng chính sách, dùng ngưỡng đã khóa từ validation
    for pol, t in taus.items():
        res[f"policy_{pol}"] = evaluate(yte, p_test_cal, float(t))
    rel = reliability_curve(yte, p_test_cal)
    rel.insert(0, "model", model_name)
    rel.insert(1, "week", week)
    res["_reliability"] = rel
    res["_preds"] = pd.DataFrame(
        {
            "code_module": parts["test"]["code_module"].to_numpy(),
            "code_presentation": parts["test"]["code_presentation"].to_numpy(),
            "id_student": parts["test"]["id_student"].to_numpy(),
            "y_risk": yte,
            "p_raw": p_test_raw,
            "p_cal": p_test_cal,
            "model": model_name,
            "week": week,
        }
    )
    res["_model"] = model
    res["_cal"] = cal
    res["_feats"] = feats
    return res


def main() -> None:
    C.ensure_dirs()
    import pickle

    commit = git_commit()
    hash_path = C.REPORT_DIR / "01_data_hash.txt"
    data_hash = hash_path.read_text().strip() if hash_path.exists() else None
    rows, rels, preds, thresholds = [], [], [], {}

    for week in C.CUTOFF_WEEKS:
        snap = pd.read_parquet(C.SNAPSHOT_DIR / f"snapshot_w{week}.parquet")
        parts = split_snapshot(snap)
        assert_no_student_overlap(parts)
        all_feats = feature_columns(snap)

        for model_name in MODEL_NAMES:
            r = run_one(model_name, week, parts, all_feats)
            rels.append(r.pop("_reliability"))
            preds.append(r.pop("_preds"))
            model, cal, feats = r.pop("_model"), r.pop("_cal"), r.pop("_feats")
            with open(C.MODEL_DIR / f"{model_name}_w{week}.pkl", "wb") as f:
                pickle.dump(
                    {
                        "model": model,
                        "calibrator": cal,
                        "features": feats,
                        # provenance: để dashboard phát hiện dùng nhầm model/profile
                        "profile": C.DATA_PROFILE,
                        "data_hash": data_hash,
                        "git_commit": commit,
                        "n_train": r["n_train"],
                        "train_presentations": ",".join(C.TRAIN_PRESENTATIONS),
                        "val_presentations": ",".join(C.VAL_PRESENTATIONS),
                        "week": week,
                    },
                    f,
                )

            thresholds[f"{model_name}_w{week}"] = r["locked_thresholds_all"]
            flat = {
                "model": r["model"], "week": r["week"],
                "n_features": r["n_features"], "fit_seconds": r["fit_seconds"],
                "locked_threshold": r["locked_threshold"], "git_commit": commit,
            }
            phases = ["val_raw", "val_cal", "test_raw", "test_cal"] + [
                f"policy_{p}" for p in POLICIES
            ]
            for phase in phases:
                for k, v in r[phase].items():
                    flat[f"{phase}.{k}"] = v
            rows.append(flat)
            t = r["test_cal"]
            print(
                f"  {model_name:11s} w{week}  recall={t['recall']:.3f} "
                f"[{t['recall_ci_lo']:.3f},{t['recall_ci_hi']:.3f}]  "
                f"prec={t['precision']:.3f}  F2={t['f2']:.3f}  "
                f"PR-AUC={t['pr_auc']:.3f}  ECE={t['ece']:.3f} "
                f"(raw {r['test_raw']['ece']:.3f})  APW={t['apw_per_120']:.1f}  "
                f"tau={r['locked_threshold']:.3f}"
            )

    res = pd.DataFrame(rows)
    res.to_csv(C.REPORT_DIR / "06_results_full.csv", index=False)
    pd.concat(rels, ignore_index=True).to_csv(
        C.REPORT_DIR / "06_reliability.csv", index=False
    )
    all_preds = pd.concat(preds, ignore_index=True)
    all_preds.to_parquet(C.REPORT_DIR / "06_test_predictions.parquet", index=False)

    feas = feasibility_table(all_preds)
    feas.to_csv(C.REPORT_DIR / "06_threshold_feasibility.csv", index=False)
    with open(C.REPORT_DIR / "06_locked_thresholds.json", "w") as f:
        json.dump(
            {
                "chosen_on": f"validation {','.join(C.VAL_PRESENTATIONS)}, sau isotonic calibration",
                "locked_before_test": True,
                "primary_policy": "recall_floor",
                "policies": POLICIES,
                "class_size_assumed": 120,
                "git_commit": commit,
                "thresholds": thresholds,
            },
            f, indent=2,
        )

    # Bảng so sánh 9 hàng theo yêu cầu deliverable 4 (§11.2)
    cmp_cols = {
        "model": "model", "week": "week",
        "test_cal.roc_auc": "AUC", "test_cal.pr_auc": "PR-AUC",
        "test_cal.recall": "recall", "test_cal.precision": "precision",
        "test_cal.f2": "F2", "test_cal.ece": "ECE",
        "test_raw.ece": "ECE_raw", "test_cal.brier": "Brier",
        "test_cal.recall_at_10pct": "recall@10%", "test_cal.apw_per_120": "APW",
        "locked_threshold": "tau",
    }
    tbl = res[list(cmp_cols)].rename(columns=cmp_cols)
    tbl.to_csv(C.REPORT_DIR / "06_comparison_table.csv", index=False)
    test_name = ",".join(C.TEST_PRESENTATIONS)
    print(
        f"\nBảng so sánh model × week (test {test_name}, calibrated, "
        f"chính sách recall-first):"
    )
    print(tbl.to_string(index=False))

    print("\nKiểm tra tính khả thi của hai tiêu chí nghiệm thu (§6.1 vs §11.3):")
    print(feas.to_string(index=False))

    pol_rows = []
    for pol in POLICIES:
        sub = res[["model", "week"]].copy()
        sub["policy"] = pol
        for k in ("recall", "precision", "f2", "apw_per_120", "threshold"):
            sub[k] = res[f"policy_{pol}.{k}"]
        pol_rows.append(sub)
    pol_tbl = pd.concat(pol_rows, ignore_index=True)
    pol_tbl.to_csv(C.REPORT_DIR / "06_policy_comparison.csv", index=False)
    print("\nSo sánh ba chính sách ngưỡng (test, mỗi chính sách khóa từ validation):")
    print(
        pol_tbl.pivot_table(
            index=["model", "week"], columns="policy",
            values=["recall", "precision", "apw_per_120"],
        ).round(3).to_string()
    )


if __name__ == "__main__":
    main()
