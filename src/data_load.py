"""Bước 1 — Nạp 7 bảng OULAD, ép kiểu đúng, xuất Parquet + audit report.

Hai cạm bẫy đã được xác nhận trên dữ liệu thật và xử lý ở đây:

1. OULAD dùng ký tự ``?`` cho giá trị khuyết (KHÔNG phải ``-1`` như nhiều tài
   liệu mô tả). Nếu không khai ``na_values``, pandas đọc ``studentAssessment.score``
   thành cột ``object`` và mọi phép tính điểm sau đó sai lặng lẽ.
2. ``studentVle.csv`` nặng ~454 MB / 10,6 triệu dòng. Đọc theo chunk, lọc ngay
   các dòng sau cutoff lớn nhất rồi mới lưu Parquet.

Chạy: ``python -m src.data_load``
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

# Cột cần ép sang numeric sau khi '?' đã thành NaN.
NUMERIC_FIXUPS: dict[str, tuple[str, ...]] = {
    "studentInfo": ("num_of_prev_attempts", "studied_credits"),
    "studentRegistration": ("date_registration", "date_unregistration"),
    "studentAssessment": ("date_submitted", "score", "is_banked"),
    "assessments": ("date", "weight"),
    "vle": ("week_from", "week_to"),
    "courses": ("module_presentation_length",),
}

VLE_CHUNK = 2_000_000


def _read_csv(name: str, directory: Path | None = None) -> pd.DataFrame:
    """Đọc một bảng CSV. ``directory`` cho phép dashboard nạp dataset tùy ý
    mà không phải đổi ``config.RAW_DIR`` (tránh lẫn dữ liệu train/inference).
    """
    base = Path(directory) if directory is not None else C.RAW_DIR
    df = pd.read_csv(base / f"{name}.csv", na_values=list(C.NA_TOKENS))
    for col in NUMERIC_FIXUPS.get(name, ()):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


REQUIRED_COLUMNS: dict[str, tuple[str, ...]] = {
    "courses": ("code_module", "code_presentation", "module_presentation_length"),
    "assessments": ("code_module", "code_presentation", "id_assessment",
                    "assessment_type", "date", "weight"),
    "vle": ("id_site", "code_module", "code_presentation", "activity_type"),
    "studentInfo": (*C.KEYS, "num_of_prev_attempts", "studied_credits"),
    "studentRegistration": (*C.KEYS, "date_registration", "date_unregistration"),
    "studentAssessment": ("id_assessment", "id_student", "date_submitted",
                          "is_banked", "score"),
    "studentVle": (*C.KEYS, "id_site", "date", "sum_click"),
}
# final_result không bắt buộc: dashboard suy luận trên dữ liệu MỚI chưa có nhãn
# là use case hợp lệ (cảnh báo sớm cho học kỳ đang diễn ra).


def describe_source(directory: Path | str) -> pd.DataFrame:
    """Kiểm tra 7 CSV có đủ cột cần thiết chưa — trả báo cáo cho UI, fail loud."""
    base = Path(directory)
    rows = []
    for name, required in REQUIRED_COLUMNS.items():
        path = base / f"{name}.csv"
        if not path.exists():
            rows.append({"table": name, "status": "MISSING FILE", "detail": str(path)})
            continue
        cols = pd.read_csv(path, nrows=0).columns.tolist()
        missing = [c for c in required if c not in cols]
        rows.append({
            "table": name,
            "status": "OK" if not missing else "MISSING COLUMNS",
            "detail": ", ".join(missing) if missing else f"{len(cols)} cột",
        })
    return pd.DataFrame(rows)


def load_student_vle(max_day: int, directory: Path | None = None) -> pd.DataFrame:
    """Đọc studentVle theo chunk, chỉ giữ ``date <= max_day``.

    max_day là cutoff lớn nhất của dự án (7*7 = 49). Cắt tại đây là an toàn:
    không snapshot nào được phép nhìn quá mốc này, nên dữ liệu bị bỏ không thể
    lọt vào feature kể cả do lỗi lập trình sau này.
    """
    kept = []
    base = Path(directory) if directory is not None else C.RAW_DIR
    reader = pd.read_csv(
        base / "studentVle.csv",
        na_values=list(C.NA_TOKENS),
        chunksize=VLE_CHUNK,
    )
    total = 0
    for chunk in reader:
        total += len(chunk)
        chunk["date"] = pd.to_numeric(chunk["date"], errors="coerce")
        chunk["sum_click"] = pd.to_numeric(chunk["sum_click"], errors="coerce")
        kept.append(chunk[chunk["date"] <= max_day])
    out = pd.concat(kept, ignore_index=True)
    out.attrs["rows_source"] = total
    return out


def build_audit(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Veracity audit (§3.3): mỗi bất thường = 1 dòng, có số lượng và quy tắc.

    Nguyên tắc của tài liệu: không drop/điền im lặng. Bảng này là bằng chứng
    cho tiêu chí nghiệm thu, nên mọi con số phải đếm từ dữ liệu, không hard-code.
    """
    si = tables["studentInfo"]
    sr = tables["studentRegistration"]
    sa = tables["studentAssessment"]
    asm = tables["assessments"]
    vle = tables["vle"]
    rows = []

    def add(issue: str, n: int, denom: int, rule: str) -> None:
        rows.append(
            {
                "issue": issue,
                "n_rows": int(n),
                "denominator": int(denom),
                "pct": round(100 * n / denom, 3) if denom else 0.0,
                "rule": rule,
            }
        )

    add(
        "studentAssessment.score khuyết ('?')",
        sa["score"].isna().sum(),
        len(sa),
        "Giữ NaN + cờ missing; KHÔNG điền 0 (0 là điểm tệ thật, khác với chưa nộp)",
    )
    add(
        "studentAssessment.is_banked = 1",
        (sa["is_banked"] == 1).sum(),
        len(sa),
        "Loại khỏi feature: điểm mang từ presentation trước, không phản ánh hành vi hiện tại",
    )
    add(
        "assessments.date khuyết (Exam cuối kỳ)",
        asm["date"].isna().sum(),
        len(asm),
        "Loại khỏi feature mọi cutoff w<=7: không đối chiếu được thời gian, là sự kiện tương lai",
    )
    add(
        "studentInfo.imd_band khuyết",
        si["imd_band"].isna().sum(),
        len(si),
        "Giữ thành nhóm 'Unknown' riêng trong báo cáo fairness; không gộp vào nhóm lớn nhất",
    )
    add(
        "studentRegistration.date_unregistration khuyết",
        sr["date_unregistration"].isna().sum(),
        len(sr),
        "KHÔNG phải lỗi: nghĩa là sinh viên không rút môn. Giữ NaN, xử lý ở bước cohort",
    )
    add(
        "vle.week_from khuyết",
        vle["week_from"].isna().sum(),
        len(vle),
        "Không dùng week_from/week_to để lọc tuần (khuyết quá nhiều); lọc bằng studentVle.date",
    )
    add(
        "studentVle.date < 0 (truy cập trước ngày khai giảng)",
        (tables["studentVle"]["date"] < 0).sum(),
        len(tables["studentVle"]),
        "Giữ lại: là hành vi hợp lệ trước t0, nằm trong mọi cutoff w>=1",
    )
    add(
        "studentAssessment.date_submitted < 0",
        (sa["date_submitted"] < 0).sum(),
        len(sa),
        "Giữ lại: nộp sớm trước khai giảng, hợp lệ",
    )
    add(
        "sinh viên xuất hiện ở nhiều module-presentation",
        len(si) - si["id_student"].nunique(),
        len(si),
        "Bắt buộc group-aware split theo id_student (§3.4) để tránh leakage cấp cá nhân",
    )
    return pd.DataFrame(rows)


def data_hash(tables: dict[str, pd.DataFrame], sample_size: int = 20_000) -> str:
    """Hash NỘI DUNG dữ liệu đã nạp — ghi vào mọi experiment log (§3.6).

    Hash phải bao gồm giá trị ô, không chỉ tên cột: hai dataset cùng schema nhưng
    khác nhãn phải ra hash khác nhau, nếu không experiment log không phát hiện
    được việc đổi dữ liệu. Với bảng lớn (studentVle ~1 triệu dòng) ta lấy mẫu
    cố định theo seed để hash vẫn deterministic mà không tốn bộ nhớ.
    """
    import hashlib

    h = hashlib.sha256()
    for name in sorted(tables):
        df = tables[name]
        h.update(name.encode())
        h.update(str(df.shape).encode())
        sample = (
            df
            if len(df) <= sample_size
            else df.iloc[np.random.RandomState(42).choice(len(df), sample_size, replace=False)]
        )
        h.update(pd.util.hash_pandas_object(sample, index=False).values.tobytes())
    return h.hexdigest()[:16]


def main() -> None:
    C.ensure_dirs()
    max_day = 7 * max(C.CUTOFF_WEEKS)

    tables: dict[str, pd.DataFrame] = {}
    for name in (
        "courses",
        "assessments",
        "vle",
        "studentInfo",
        "studentRegistration",
        "studentAssessment",
    ):
        tables[name] = _read_csv(name)
        print(f"  {name:22s} {tables[name].shape}")

    print(f"  studentVle ... đọc theo chunk, lọc date <= {max_day}")
    sv = load_student_vle(max_day)
    tables["studentVle"] = sv
    print(
        f"  {'studentVle':22s} {sv.shape}  "
        f"(giữ {len(sv):,} / {sv.attrs['rows_source']:,} dòng nguồn)"
    )

    for name, df in tables.items():
        df.to_parquet(C.PARQUET_DIR / f"{name}.parquet", index=False)

    audit = build_audit(tables)
    audit.to_csv(C.REPORT_DIR / "01_veracity_audit.csv", index=False)
    dh = data_hash(tables)
    # Ghi hash ra file để train.py nhúng vào model bundle (provenance).
    (C.REPORT_DIR / "01_data_hash.txt").write_text(dh)
    print("\nVeracity audit (§3.3):")
    print(audit.to_string(index=False))
    print(f"\ndata_hash = {dh}")
    print(f"Parquet -> {C.PARQUET_DIR}")


if __name__ == "__main__":
    main()
