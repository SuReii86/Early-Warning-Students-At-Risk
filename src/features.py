"""Bước 3 — MỘT hàm snapshot duy nhất cho cả ba cutoff (§4.4.2).

Nguyên tắc kiến trúc: ``build_snapshot(week)`` dùng cho w = 3, 5, 7 — không viết
ba hàm riêng, vì ba bản sao gần như chắc chắn lệch nhau theo thời gian
("pipeline debt").

Quy ước tuần: ``week_idx = clip(ceil(date / 7), 1, w)`` → đúng w bucket tuần.
Hoạt động trước ngày khai giảng (``date < 0``, 17,3% dòng VLE) được dồn vào tuần 1.

Mọi filter là ``date <= 7*w``. Không có ngoại lệ.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

ACTIVITY_GROUPS = ("resource", "oucontent", "subpage", "url", "forumng", "quiz")


def _week_idx(date: pd.Series, week: int) -> pd.Series:
    """Tuần học của một ngày tương đối.

    date ∈ (0,7] → tuần 1; (7,14] → tuần 2; ... đúng 7 ngày/tuần.
    Ngày ≤ 0 (trước khai giảng) nhận week_idx ≤ 0 và BỊ LOẠI khỏi các bucket
    tuần — nếu dồn vào tuần 1 thì tuần 1 chứa tới 18 ngày dữ liệu, làm lệch
    có hệ thống clicks_delta_3w và trend_slope (tuần 1 "phình" → mọi tuần sau
    trông như đang giảm). Hoạt động trước khai giảng vẫn được tính đầy đủ
    trong các feature tích lũy (cum_clicks, first_active_day...).
    """
    return np.ceil(date / 7).clip(upper=week).astype("int16")


def _trend_slope(wide: pd.DataFrame, week: int) -> pd.Series:
    """Hệ số hồi quy tuyến tính của clicks theo tuần (§4.1.3).

    Dạng đóng: beta = sum((i - i_bar)(x_i - x_bar)) / sum((i - i_bar)^2).
    Mẫu số là hằng số với mọi sinh viên nên tính một lần.
    """
    idx = np.arange(1, week + 1, dtype="float64")
    centered = idx - idx.mean()
    denom = float((centered**2).sum())
    x = wide.to_numpy(dtype="float64")
    num = (x - x.mean(axis=1, keepdims=True)) @ centered
    return pd.Series(num / denom, index=wide.index)


def vle_features(student_vle: pd.DataFrame, vle: pd.DataFrame, week: int) -> pd.DataFrame:
    """Nhóm feature tương tác LMS (§4.1). Chỉ dữ liệu ``date <= 7*week``."""
    cutoff = 7 * week
    sv = student_vle[student_vle["date"] <= cutoff].copy()
    sv["week_idx"] = _week_idx(sv["date"], week)
    keys = list(C.KEYS)

    # --- tích lũy (§4.1.2) ---
    agg = sv.groupby(keys).agg(
        cum_clicks=("sum_click", "sum"),
        cum_events=("sum_click", "size"),
        last_active_day=("date", "max"),
        first_active_day=("date", "min"),
    )
    agg["cum_active_days"] = sv.groupby(keys)["date"].nunique()
    agg["cum_sites"] = sv.groupby(keys)["id_site"].nunique()
    agg["log_cum_clicks"] = np.log1p(agg["cum_clicks"])
    # gap_days_last_active: tín hiệu "biến mất khỏi VLE", mạnh hơn tổng tích lũy
    agg["gap_days_last_active"] = cutoff - agg["last_active_day"]
    agg["clicks_per_active_day"] = agg["cum_clicks"] / agg["cum_active_days"]

    # --- clicks theo tuần rời rạc + xu hướng (§4.1.3) ---
    wide = (
        sv.groupby(keys + ["week_idx"])["sum_click"]
        .sum()
        .unstack("week_idx")
        .reindex(columns=range(1, week + 1))
        .fillna(0.0)
    )
    wide.columns = [f"clicks_w{i}" for i in wide.columns]
    agg = agg.join(wide)

    last, prev = f"clicks_w{week}", f"clicks_w{week - 1}"
    agg["clicks_delta_w1"] = agg[last] - agg[prev]
    # delta so với trung bình 3 tuần trước — bản trơn, ít nhiễu hơn delta 1 tuần
    prev3 = [f"clicks_w{i}" for i in range(max(1, week - 3), week)]
    agg["mean_prev3_clicks"] = agg[prev3].mean(axis=1)
    agg["clicks_delta_3w"] = agg[last] - agg["mean_prev3_clicks"]
    # tỷ lệ suy giảm tương đối: nền của câu "giảm VLE activity 42%"
    agg["clicks_drop_ratio"] = np.where(
        agg["mean_prev3_clicks"] > 0,
        (agg[last] - agg["mean_prev3_clicks"]) / agg["mean_prev3_clicks"],
        np.nan,
    )
    agg["trend_slope"] = _trend_slope(wide, week)
    agg["weeks_inactive_tail"] = (
        (wide.to_numpy() == 0)[:, ::-1].cumprod(axis=1).sum(axis=1)
    )

    # --- đa dạng loại tài nguyên (§4.1.4) ---
    sv_typed = sv.merge(
        vle[["id_site", "activity_type"]], on="id_site", how="left", validate="many_to_one"
    )
    by_type = (
        sv_typed.groupby(keys + ["activity_type"])["id_site"]
        .nunique()
        .unstack("activity_type")
        .fillna(0.0)
    )
    for t in ACTIVITY_GROUPS:
        agg[f"n_{t}"] = by_type[t] if t in by_type.columns else 0.0
    agg["n_activity_types"] = (by_type > 0).sum(axis=1)
    clicks_by_type = (
        sv_typed.groupby(keys + ["activity_type"])["sum_click"].sum().unstack("activity_type")
    )
    forum = clicks_by_type["forumng"] if "forumng" in clicks_by_type.columns else 0.0
    agg["forum_ratio"] = (forum / agg["cum_clicks"]).fillna(0.0)
    agg["has_any_interaction"] = 1

    return agg.drop(columns=["last_active_day"])


def assessment_features(
    population: pd.DataFrame,
    assessments: pd.DataFrame,
    student_assessment: pd.DataFrame,
    week: int,
) -> pd.DataFrame:
    """Nhóm feature điểm quá trình và nộp bài (§4.2).

    Ba lớp lọc point-in-time:
      * chỉ bài đã **đến hạn** tại cutoff (``assessments.date <= 7*week``);
      * chỉ lần nộp đã **xảy ra** tại cutoff (``date_submitted <= 7*week``);
      * loại ``is_banked = 1`` và các bài ``date`` khuyết (Exam cuối kỳ).

    Phân biệt bắt buộc: bài quá hạn mà chưa nộp = ``n_missed`` (tín hiệu mạnh);
    bài chưa đến hạn = không tính gì cả (không phải missed).
    """
    cutoff = 7 * week
    keys = list(C.KEYS)

    asm = assessments[
        assessments["date"].notna() & (assessments["date"] <= cutoff)
    ][["code_module", "code_presentation", "id_assessment", "assessment_type", "date", "weight"]]

    # Số bài đã mở đến cutoff, theo module-presentation: mẫu số chuẩn hóa (§4.2.4)
    opened = (
        asm.groupby(["code_module", "code_presentation"])
        .agg(n_assessments_opened=("id_assessment", "nunique"), weight_opened=("weight", "sum"))
    )
    # deadline gần nhất phía trước cutoff -> days_to_next_deadline
    future = assessments[assessments["date"].notna() & (assessments["date"] > cutoff)]
    next_dl = (
        future.groupby(["code_module", "code_presentation"])["date"].min().rename("next_deadline")
    )

    sa = student_assessment[student_assessment["is_banked"] == 0]
    sa = sa.merge(asm, on="id_assessment", how="inner", validate="many_to_one")
    sa = sa[sa["date_submitted"] <= cutoff].copy()

    sa["late_days"] = (sa["date_submitted"] - sa["date"]).clip(lower=0)
    sa["is_late"] = (sa["date_submitted"] > sa["date"]).astype("int8")
    sa["w_score"] = sa["score"] * sa["weight"]

    g = sa.groupby(keys)
    feats = g.agg(
        n_submitted=("id_assessment", "nunique"),
        n_late=("is_late", "sum"),
        avg_late_days=("late_days", "mean"),
        max_late_days=("late_days", "max"),
        avg_score=("score", "mean"),
        min_score=("score", "min"),
        last_submit_day=("date_submitted", "max"),
    )
    # điểm trung bình CÓ TRỌNG SỐ, chỉ trên các bài đã chấm
    scored = sa[sa["score"].notna()]
    wsum = scored.groupby(keys)["weight"].sum()
    feats["avg_score_weighted"] = scored.groupby(keys)["w_score"].sum() / wsum.replace(0, np.nan)

    # TMA phản ánh hiểu bài, CMA phản ánh compliance -> tách riêng (§4.2.3)
    for t in ("TMA", "CMA"):
        sub = scored[scored["assessment_type"] == t]
        feats[f"avg_{t.lower()}"] = sub.groupby(keys)["score"].mean()
        feats[f"n_{t.lower()}_submitted"] = sub.groupby(keys)["id_assessment"].nunique()

    # score_trend: bài gần nhất so với trung bình các bài trước đó
    srt = scored.sort_values("date_submitted")
    last_score = srt.groupby(keys)["score"].last()
    prior_mean = srt.groupby(keys)["score"].apply(
        lambda s: s.iloc[:-1].mean() if len(s) > 1 else np.nan
    )
    feats["score_trend"] = last_score - prior_mean

    out = (
        population.set_index(keys)[[]]
        .join(feats)
        .join(opened, on=["code_module", "code_presentation"])
        .join(next_dl, on=["code_module", "code_presentation"])
    )
    out["n_assessments_opened"] = out["n_assessments_opened"].fillna(0)
    out["n_submitted"] = out["n_submitted"].fillna(0)
    out["n_late"] = out["n_late"].fillna(0)
    # quá hạn mà chưa nộp; không âm hóa khi sinh viên nộp bù nhiều bài
    out["n_missed"] = (out["n_assessments_opened"] - out["n_submitted"]).clip(lower=0)
    out["completion_ratio"] = np.where(
        out["n_assessments_opened"] > 0,
        out["n_submitted"] / out["n_assessments_opened"],
        np.nan,  # chưa có bài nào đến hạn -> KHÔNG phải 0% hoàn thành
    )
    out["has_any_submission"] = (out["n_submitted"] > 0).astype("int8")
    out["days_to_next_deadline"] = out["next_deadline"] - cutoff
    out["days_since_last_submit"] = cutoff - out["last_submit_day"]
    return out.drop(columns=["next_deadline", "last_submit_day"])


# Feature được chuẩn hóa theo module-presentation (§4.3): click 40 lần/tuần ở
# AAA khác hẳn ở GGG, so sánh giá trị tuyệt đối qua ranh giới module là sai thang đo.
NORMALIZE_COLS = (
    "cum_clicks",
    "log_cum_clicks",
    "cum_active_days",
    "cum_sites",
    "clicks_per_active_day",
    "clicks_delta_3w",
    "trend_slope",
    "avg_score_weighted",
    "avg_tma",
    "n_activity_types",
)


def add_module_normalized(df: pd.DataFrame) -> pd.DataFrame:
    """Thêm z-score và rank trong từng module-presentation.

    Thống kê mu/sigma được tính **trong cùng snapshot** (dữ liệu <= cutoff) và
    **trong cùng cohort** — không dùng thống kê cả học kỳ. Chuẩn hóa bằng thống kê
    cả kỳ là một dạng look-ahead leakage rất dễ bỏ sót (§4.3.1).
    """
    out = df.copy()
    grp = out.groupby(["code_module", "code_presentation"], observed=True)
    for col in NORMALIZE_COLS:
        if col not in out.columns:
            continue
        mu = grp[col].transform("mean")
        sd = grp[col].transform("std")
        out[f"z_{col}"] = (out[col] - mu) / sd.replace(0, np.nan)
        out[f"rank_{col}"] = grp[col].rank(pct=True)
    return out


def build_snapshot(
    week: int,
    tables: dict[str, pd.DataFrame],
    population: pd.DataFrame,
) -> pd.DataFrame:
    """Sinh feature matrix tại cutoff tuần ``week`` cho cohort hợp lệ.

    Dùng chung cho w = 3, 5, 7 — chỉ khác tham số ``week``.
    """
    from .cohort import cohort_at

    cohort = cohort_at(population, week)
    keys = list(C.KEYS)

    vf = vle_features(tables["studentVle"], tables["vle"], week)
    af = assessment_features(cohort, tables["assessments"], tables["studentAssessment"], week)

    snap = cohort.set_index(keys).join(vf, how="left").join(af, how="left")

    # Sinh viên không có dòng VLE nào đến cutoff: feature hóa tường minh,
    # KHÔNG drop (§3.3 mục 3). 0 click là một quan sát thật, không phải thiếu dữ liệu.
    zero_vle = snap["cum_clicks"].isna()
    for col, fill in (
        ("cum_clicks", 0.0),
        ("cum_events", 0.0),
        ("cum_active_days", 0.0),
        ("cum_sites", 0.0),
        ("log_cum_clicks", 0.0),
        ("forum_ratio", 0.0),
        ("n_activity_types", 0.0),
        ("has_any_interaction", 0),
        ("weeks_inactive_tail", float(week)),
    ):
        snap[col] = snap[col].fillna(fill)
    for i in range(1, week + 1):
        snap[f"clicks_w{i}"] = snap[f"clicks_w{i}"].fillna(0.0)
    for t in ACTIVITY_GROUPS:
        snap[f"n_{t}"] = snap[f"n_{t}"].fillna(0.0)
    for col in ("clicks_delta_w1", "clicks_delta_3w", "mean_prev3_clicks", "trend_slope"):
        snap[col] = snap[col].fillna(0.0)
    snap["gap_days_last_active"] = snap["gap_days_last_active"].fillna(7 * week)
    snap["clicks_per_active_day"] = snap["clicks_per_active_day"].fillna(0.0)
    snap["n_zero_vle_flag"] = zero_vle.astype("int8")

    # Điểm thiếu thì GIỮ NaN + cờ: ở tuần 3 chỉ 11/22 module-presentation có bài
    # đến hạn, điền 0 sẽ biến "chưa có bài" thành "điểm 0" — sai hoàn toàn.
    snap["score_missing_flag"] = snap["avg_score_weighted"].isna().astype("int8")

    snap = add_module_normalized(snap)
    snap["week"] = week
    snap["cutoff_day"] = 7 * week
    return snap.reset_index()


# Cột KHÔNG được vào feature space của model.
NON_FEATURE_COLS = set(C.KEYS) | set(C.SENSITIVE_COLS) | {
    "final_result",       # nhãn
    "y_risk",             # nhãn
    "date_unregistration",  # thông tin tương lai: chỉ biết SAU khi sinh viên rút
    "highest_education",  # demographic
    "week",
    "cutoff_day",
}


def feature_columns(snap: pd.DataFrame) -> list[str]:
    """Danh sách cột feature hợp lệ (loại nhãn, demographic, thông tin tương lai)."""
    return [
        c
        for c in snap.columns
        if c not in NON_FEATURE_COLS and pd.api.types.is_numeric_dtype(snap[c])
    ]


def main() -> None:
    from .cohort import build_population, load_tables

    C.ensure_dirs()
    tables = load_tables()
    pop = build_population(tables)

    for w in C.CUTOFF_WEEKS:
        snap = build_snapshot(w, tables, pop)
        path = C.SNAPSHOT_DIR / f"snapshot_w{w}.parquet"
        snap.to_parquet(path, index=False)
        feats = feature_columns(snap)
        print(
            f"w={w}: {len(snap):>6,} dòng × {len(feats):>3} feature  "
            f"base_rate={snap['y_risk'].mean():.4f}  "
            f"score_missing={snap['score_missing_flag'].mean():.1%}  "
            f"zero_vle={snap['n_zero_vle_flag'].mean():.1%}"
        )
    print(f"\nSnapshots -> {C.SNAPSHOT_DIR}")


if __name__ == "__main__":
    main()
