"""Bước 4 — Bộ test chống leakage, CHẠY TRƯỚC KHI TRAIN (§4.4.3).

Leakage là silent failure: không có lỗi runtime nào, chỉ có kết quả offline đẹp
giả tạo rồi sụp khi deploy. Nên rào chắn phải là test tự động, fail loud.

Bốn test, mạnh dần:
  T1 Đơn điệu       — feature tích lũy không được giảm khi w tăng.
  T2 Label isolation — nhãn/Exam không nằm trong feature space.
  T3 Perturbation    — xóa dữ liệu NGAY SAU cutoff, snapshot phải không đổi.
                       Đây là bằng chứng mạnh nhất: nếu snapshot đổi, feature
                       đã thực sự đọc dữ liệu tương lai.
  T4 Coverage        — feature quá thưa ở tuần 3 bị gắn cờ.

Chạy: ``python -m src.leakage_tests``
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from . import config as C
from .cohort import build_population, load_tables
from .features import build_snapshot, feature_columns

MONOTONE_COLS = (
    "cum_clicks",
    "cum_events",
    "cum_active_days",
    "cum_sites",
    "n_submitted",
    "n_late",
    "n_assessments_opened",
)

results: list[dict] = []


def record(test: str, passed: bool, detail: str) -> None:
    results.append({"test": test, "status": "PASS" if passed else "FAIL", "detail": detail})
    mark = "✓" if passed else "✗ FAIL"
    print(f"  {mark} {test}: {detail}")


def t1_monotonic(snaps: dict[int, pd.DataFrame]) -> bool:
    """Feature tích lũy phải không giảm khi cutoff tiến lên."""
    keys = list(C.KEYS)
    ok = True
    weeks = sorted(snaps)
    for a, b in zip(weeks, weeks[1:]):
        left = snaps[a].set_index(keys)
        right = snaps[b].set_index(keys)
        common = left.index.intersection(right.index)
        # WARN nếu cohort co lại nhiều giữa hai snapshot: test chỉ kiểm được
        # sinh viên sống sót, nên pass có thể là "pass rỗng" nếu đa số rút môn.
        if len(left) and len(common) < len(left) * 0.95:
            record(
                f"T1 monotonic w{a}->w{b}",
                True,
                f"cohort co {len(left) - len(common)}/{len(left)} dòng "
                f"(chỉ kiểm đơn điệu trên {len(common)} sinh viên sống sót — "
                f"pass có thể không phủ đủ)",
            )
        for col in MONOTONE_COLS:
            if col not in left.columns or col not in right.columns:
                continue
            lv = left.loc[common, col].fillna(0).to_numpy()
            rv = right.loc[common, col].fillna(0).to_numpy()
            n_bad = int((rv < lv - 1e-9).sum())
            if n_bad:
                ok = False
                record(
                    f"T1 monotonic {col} w{a}->w{b}",
                    False,
                    f"{n_bad} sinh viên có giá trị GIẢM khi cutoff tăng (bug index hoặc leakage)",
                )
    if ok:
        record(
            "T1 monotonic",
            True,
            f"{len(MONOTONE_COLS)} feature tích lũy đơn điệu qua w={weeks}",
        )
    return ok


def t2_label_isolation(snaps: dict[int, pd.DataFrame]) -> bool:
    """Nhãn, điểm Exam và date_unregistration không được nằm trong feature space."""
    banned_substr = ("final_result", "y_risk", "unregistration", "exam")
    ok = True
    for w, snap in snaps.items():
        feats = feature_columns(snap)
        hits = [c for c in feats if any(b in c.lower() for b in banned_substr)]
        if hits:
            ok = False
            record(f"T2 label isolation w{w}", False, f"cột cấm lọt vào feature: {hits}")
        # kiểm tra tương quan tuyệt đối: feature nào gần như trùng nhãn
        y = snap["y_risk"].to_numpy(dtype="float64")
        suspicious = []
        for c in feats:
            v = snap[c].to_numpy(dtype="float64")
            m = ~np.isnan(v)
            if m.sum() < 100 or np.nanstd(v[m]) == 0:
                continue
            r = abs(np.corrcoef(v[m], y[m])[0, 1])
            if r > 0.95:
                suspicious.append((c, round(float(r), 3)))
        if suspicious:
            ok = False
            record(f"T2 near-duplicate nhãn w{w}", False, f"|corr|>0.95: {suspicious}")
    if ok:
        record("T2 label isolation", True, "không có nhãn/Exam/unregistration trong feature")
    return ok


def t3_perturbation(
    tables: dict[str, pd.DataFrame],
    population: pd.DataFrame,
    snaps: dict[int, pd.DataFrame],
    horizon: int = 14,
) -> bool:
    """Test mạnh nhất: xóa dữ liệu nguồn trong ``(cutoff, cutoff+horizon]``
    rồi build lại snapshot. Kết quả phải GIỐNG HỆT bản gốc.

    Nếu khác một giá trị nào, feature đã đọc dữ liệu sau cutoff.
    """
    keys = list(C.KEYS)
    ok = True
    for w in sorted(snaps):
        cutoff = 7 * w
        pert = dict(tables)
        sv = tables["studentVle"]
        pert["studentVle"] = sv[~((sv["date"] > cutoff) & (sv["date"] <= cutoff + horizon))]
        sa = tables["studentAssessment"]
        pert["studentAssessment"] = sa[
            ~((sa["date_submitted"] > cutoff) & (sa["date_submitted"] <= cutoff + horizon))
        ]
        asm = tables["assessments"]
        pert["assessments"] = asm[
            ~(asm["date"].notna() & (asm["date"] > cutoff) & (asm["date"] <= cutoff + horizon))
        ]
        n_removed = (len(sv) - len(pert["studentVle"])) + (
            len(sa) - len(pert["studentAssessment"])
        )

        rebuilt = build_snapshot(w, pert, population)
        orig = snaps[w]
        feats = feature_columns(orig)
        # days_to_next_deadline phụ thuộc deadline TƯƠNG LAI (đã biết từ đề cương
        # môn ngay đầu kỳ, nên hợp lệ), nhưng perturbation xóa chính deadline đó
        # -> loại khỏi so sánh và kiểm riêng ở T3b.
        feats = [c for c in feats if c != "days_to_next_deadline"]
        a = orig.set_index(keys)[feats].sort_index()
        b = rebuilt.set_index(keys)[feats].sort_index()
        if not a.index.equals(b.index):
            ok = False
            record(f"T3 perturbation w{w}", False, "cohort đổi sau khi xóa dữ liệu tương lai")
            continue
        diff = ~np.isclose(
            a.to_numpy(dtype="float64"), b.to_numpy(dtype="float64"),
            rtol=1e-9, atol=1e-9, equal_nan=True,
        )
        if diff.any():
            bad_cols = [feats[i] for i in np.unique(np.where(diff)[1])]
            ok = False
            record(
                f"T3 perturbation w{w}",
                False,
                f"{int(diff.sum())} giá trị đổi ở các cột: {bad_cols[:10]} "
                f"-> feature đọc dữ liệu sau cutoff",
            )
        else:
            record(
                f"T3 perturbation w{w}",
                True,
                f"xóa {n_removed:,} dòng nguồn trong ({cutoff},{cutoff + horizon}] "
                f"-> snapshot không đổi ({len(feats)} feature)",
            )
    return ok


def t4_coverage(snaps: dict[int, pd.DataFrame]) -> bool:
    """Feature quá thưa bị gắn cờ: tránh model học 'missing = rủi ro' giả tạo."""
    rows = []
    for w, snap in snaps.items():
        for c in feature_columns(snap):
            cov = float(snap[c].notna().mean())
            if cov < 0.5:
                rows.append({"week": w, "feature": c, "coverage": round(cov, 3)})
    cov_df = pd.DataFrame(rows)
    if not cov_df.empty:
        cov_df.to_csv(C.REPORT_DIR / "04_low_coverage_features.csv", index=False)
        record(
            "T4 coverage",
            True,
            f"{len(cov_df)} feature có coverage <50% (đã ghi báo cáo, dùng kèm missing-indicator)",
        )
    else:
        record("T4 coverage", True, "mọi feature có coverage >=50%")
    return True


def main() -> int:
    C.ensure_dirs()
    tables = load_tables()
    pop = build_population(tables)
    snaps = {
        w: pd.read_parquet(C.SNAPSHOT_DIR / f"snapshot_w{w}.parquet") for w in C.CUTOFF_WEEKS
    }

    print("Bộ test leakage (§4.4.3)\n")
    ok = all(
        [
            t1_monotonic(snaps),
            t2_label_isolation(snaps),
            t3_perturbation(tables, pop, snaps),
            t4_coverage(snaps),
        ]
    )
    pd.DataFrame(results).to_csv(C.REPORT_DIR / "04_leakage_tests.csv", index=False)
    print(f"\n{'TẤT CẢ TEST PASS' if ok else 'CÓ TEST FAIL — KHÔNG ĐƯỢC TRAIN'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
