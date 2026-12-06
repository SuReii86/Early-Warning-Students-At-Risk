"""Bước 5a — Split theo thời gian, group-aware (§3.4).

Quy tắc cứng: KHÔNG chia random theo sinh viên. Random split đo khả năng nội suy
trong một học kỳ đã biết, không phản ánh điều kiện vận hành thật — cảnh báo luôn
chạy trên một học kỳ mới mà mô hình chưa từng thấy.

Train 2013B+2013J -> Validation 2014B -> Test 2014J.

11,7% sinh viên học nhiều môn nên cùng ``id_student`` có thể xuất hiện ở nhiều
presentation. Hàm ``assert_no_student_overlap`` loại các sinh viên trùng khỏi
tập sau để chặn leakage cấp cá nhân.
"""
from __future__ import annotations

import pandas as pd

from . import config as C


def split_snapshot(snap: pd.DataFrame) -> dict[str, pd.DataFrame]:
    pres = snap["code_presentation"]
    parts = {
        "train": snap[pres.isin(C.TRAIN_PRESENTATIONS)].copy(),
        "val": snap[pres.isin(C.VAL_PRESENTATIONS)].copy(),
        "test": snap[pres.isin(C.TEST_PRESENTATIONS)].copy(),
    }
    return drop_student_overlap(parts)


def drop_student_overlap(parts: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Ưu tiên giữ train; loại sinh viên trùng khỏi val rồi test.

    Loại khỏi tập đánh giá (không khỏi train) để tập test vẫn là "cohort mới"
    thuần, và việc loại bỏ được ghi nhận, không im lặng.
    """
    train_ids = set(parts["train"]["id_student"])
    val = parts["val"]
    parts["val"] = val[~val["id_student"].isin(train_ids)].copy()
    seen = train_ids | set(parts["val"]["id_student"])
    test = parts["test"]
    parts["test"] = test[~test["id_student"].isin(seen)].copy()
    return parts


def assert_no_student_overlap(parts: dict[str, pd.DataFrame]) -> None:
    ids = {k: set(v["id_student"]) for k, v in parts.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        inter = ids[a] & ids[b]
        assert not inter, f"Leakage cấp cá nhân: {len(inter)} sinh viên ở cả {a} và {b}"


def split_report(snap: pd.DataFrame, week: int) -> pd.DataFrame:
    raw = {
        "train": snap[snap["code_presentation"].isin(C.TRAIN_PRESENTATIONS)],
        "val": snap[snap["code_presentation"].isin(C.VAL_PRESENTATIONS)],
        "test": snap[snap["code_presentation"].isin(C.TEST_PRESENTATIONS)],
    }
    parts = split_snapshot(snap)
    assert_no_student_overlap(parts)
    rows = []
    for name, df in parts.items():
        rows.append(
            {
                "week": week,
                "split": name,
                "presentations": ",".join(sorted(df["code_presentation"].unique())),
                "n": len(df),
                "n_dropped_overlap": len(raw[name]) - len(df),
                "n_students": df["id_student"].nunique(),
                "base_rate": round(float(df["y_risk"].mean()), 4),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    C.ensure_dirs()
    reps = []
    for w in C.CUTOFF_WEEKS:
        snap = pd.read_parquet(C.SNAPSHOT_DIR / f"snapshot_w{w}.parquet")
        reps.append(split_report(snap, w))
    rep = pd.concat(reps, ignore_index=True)
    rep.to_csv(C.REPORT_DIR / "05_split.csv", index=False)
    print("Split theo thời gian, group-aware (§3.4):")
    print(rep.to_string(index=False))


if __name__ == "__main__":
    main()
