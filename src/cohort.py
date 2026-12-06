"""Bước 2 — Cohort hợp lệ và nhãn tại từng cutoff (§2.2).

Đây là quyết định cấp *problem definition*, không phải preprocessing phụ: nó
thay đổi phân phối lớp dương và do đó thay đổi mọi metric báo cáo sau này.

Quy tắc: tại cutoff tuần w, chỉ giữ sinh viên **chưa rút môn** tại thời điểm đó
(``date_unregistration`` khuyết, nghĩa là không rút, hoặc > 7w). Sinh viên đã rút
trước cutoff không còn là đối tượng để cảnh báo — giữ lại sẽ thổi phồng recall
một cách giả tạo vì mô hình "biết chắc" họ đã rớt.
"""
from __future__ import annotations

import pandas as pd

from . import config as C


def load_tables() -> dict[str, pd.DataFrame]:
    names = (
        "courses",
        "assessments",
        "vle",
        "studentInfo",
        "studentRegistration",
        "studentAssessment",
        "studentVle",
    )
    return {n: pd.read_parquet(C.PARQUET_DIR / f"{n}.parquet") for n in names}


def build_population(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Khung dân số: 1 dòng = 1 sinh viên × module-presentation, kèm nhãn."""
    si = tables["studentInfo"]
    sr = tables["studentRegistration"]
    pop = si.merge(
        sr[list(C.KEYS) + ["date_registration", "date_unregistration"]],
        on=list(C.KEYS),
        how="left",
        validate="one_to_one",
    )
    pop["y_risk"] = (
        pop["final_result"].isin(C.RISK_LABELS).astype("int8")
        if "final_result" in pop.columns else 0
    )
    return pop


def cohort_at(pop: pd.DataFrame, week: int) -> pd.DataFrame:
    """Lọc cohort còn hiệu lực tại cutoff tuần ``week``."""
    cutoff = 7 * week
    still_enrolled = pop["date_unregistration"].isna() | (
        pop["date_unregistration"] > cutoff
    )
    out = pop.loc[still_enrolled].copy()
    out["week"] = week
    out["cutoff_day"] = cutoff
    return out.reset_index(drop=True)


def cohort_report(pop: pd.DataFrame) -> pd.DataFrame:
    """Bảng số liệu bắt buộc ghi vào báo cáo (§2.2)."""
    rows = []
    for w in C.CUTOFF_WEEKS:
        c = cohort_at(pop, w)
        n_drop = len(pop) - len(c)
        vc = c["final_result"].value_counts()
        rows.append(
            {
                "week": w,
                "cutoff_day": 7 * w,
                "n_cohort": len(c),
                "n_dropped_withdrawn_early": n_drop,
                "n_fail": int(vc.get("Fail", 0)),
                "n_withdrawn_after_cutoff": int(vc.get("Withdrawn", 0)),
                "n_pass": int(vc.get("Pass", 0)),
                "n_distinction": int(vc.get("Distinction", 0)),
                "base_rate": round(float(c["y_risk"].mean()), 4),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    C.ensure_dirs()
    tables = load_tables()
    pop = build_population(tables)
    pop.to_parquet(C.PARQUET_DIR / "population.parquet", index=False)

    rep = cohort_report(pop)
    rep.to_csv(C.REPORT_DIR / "02_cohort_label.csv", index=False)
    print("Dân số gốc:", len(pop), "dòng /", pop["id_student"].nunique(), "sinh viên")
    print(f"Base rate toàn bộ (chưa lọc cohort): {pop['y_risk'].mean():.4f}")
    print("\nCohort & nhãn theo cutoff (§2.2):")
    print(rep.to_string(index=False))


if __name__ == "__main__":
    main()
