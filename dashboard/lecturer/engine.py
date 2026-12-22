"""Bộ xử lý chỉ đọc (read-only) cho trang Giảng viên.

Tái sử dụng hoàn toàn logic nạp dữ liệu, lọc cohort và sinh đặc trưng của
pipeline `src/` hiện có, KHÔNG sửa dataset, KHÔNG tự định nghĩa lại ngưỡng,
và KHÔNG ghi dữ liệu nhạy cảm không cần thiết ra log.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config as C  # noqa: E402
from src.cohort import build_population  # noqa: E402
from src.data_load import _read_csv, load_student_vle  # noqa: E402
from src.features import build_snapshot  # noqa: E402

LECTURER_DIR = Path(__file__).resolve().parent
CATALOG_PATH = LECTURER_DIR / "course_catalog.json"
TEMPLATES_PATH = LECTURER_DIR / "templates.json"

DEFAULT_DATASET_DIR = (
    PROJECT_ROOT / "new_dataset" / "v2"
    if (PROJECT_ROOT / "new_dataset" / "v2").is_dir()
    else PROJECT_ROOT / "new_dataset" / "csv"
)
DEFAULT_ARTIFACT_DIR = (
    PROJECT_ROOT / "artifacts_uit_v2"
    if (PROJECT_ROOT / "artifacts_uit_v2").is_dir()
    else PROJECT_ROOT / "artifacts_uit"
)

MAX_DAY = 7 * max(C.CUTOFF_WEEKS)  # 49
PRESENTATION_ORDER = ("2024A", "2024B", "2025A", "2025B", "2026A", "2026B", "2027A")
ASSESSMENT_TYPE_VI = {
    "TMA": "Thực hành / Quá trình / Giữa kỳ",
    "CMA": "Trắc nghiệm trực tuyến",
    "Exam": "Thi cuối kỳ",
}
SEVERITY_LABEL_VI = {
    "high": "Cao",
    "medium": "Trung bình",
    "low": "Thấp",
}


def load_catalog() -> dict[str, Any]:
    with TEMPLATES_PATH.open("r", encoding="utf-8"):
        pass
    with CATALOG_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_templates() -> list[dict[str, Any]]:
    with TEMPLATES_PATH.open("r", encoding="utf-8") as f:
        data = json.load(f)
    return data["templates"]


def load_dataset_readonly(dataset_dir: Path = DEFAULT_DATASET_DIR) -> dict[str, pd.DataFrame]:
    """Đọc 7 bảng CSV ở chế độ chỉ đọc; tuyệt đối không ghi ra đĩa."""
    tables: dict[str, pd.DataFrame] = {}
    for name in (
        "courses",
        "assessments",
        "vle",
        "studentInfo",
        "studentRegistration",
        "studentAssessment",
    ):
        tables[name] = _read_csv(name, directory=dataset_dir)
    tables["studentVle"] = load_student_vle(MAX_DAY, directory=dataset_dir)
    return tables


def load_model_bundle(
    artifact_dir: Path = DEFAULT_ARTIFACT_DIR,
    model_name: str = "boosting",
    week: int = 5,
) -> tuple[dict[str, Any], float]:
    """Nạp model bundle và ĐÚNG ngưỡng khóa cứng `recall_floor` của hệ thống."""
    model_path = artifact_dir / "models" / f"{model_name}_w{week}.pkl"
    with model_path.open("rb") as f:
        bundle = pickle.load(f)
    thresh_path = artifact_dir / "reports" / "06_locked_thresholds.json"
    with thresh_path.open("r", encoding="utf-8") as f:
        locked = json.load(f)["thresholds"]
    tau = float(locked[f"{model_name}_w{week}"]["recall_floor"])
    return bundle, tau


def available_presentations(tables: dict[str, pd.DataFrame]) -> list[str]:
    present = set(tables["courses"]["code_presentation"].dropna().astype(str).unique())
    ordered = [p for p in PRESENTATION_ORDER if p in present]
    extras = sorted(present - set(ordered))
    return ordered + extras


def available_majors_for_presentation(
    tables: dict[str, pd.DataFrame],
    catalog: dict[str, Any],
    presentation: str,
) -> list[tuple[str, str, int]]:
    """Trả về [(mã_ngành, tên_ngành, số_môn_trong_kỳ)] chỉ gồm các ngành có môn mở trong kỳ."""
    mods = set(
        tables["courses"]
        .loc[tables["courses"]["code_presentation"] == presentation, "code_module"]
        .astype(str)
        .unique()
    )
    major_names: dict[str, str] = catalog["majors"]
    courses_meta: dict[str, dict[str, Any]] = catalog["courses"]

    out: list[tuple[str, str, int]] = []
    for m_code, m_name in major_names.items():
        n_mods = sum(
            1 for c in mods if c in courses_meta and m_code in courses_meta[c]["majors"]
        )
        if n_mods > 0:
            out.append((m_code, m_name, n_mods))
    return out


def course_modules_for_major(
    tables: dict[str, pd.DataFrame],
    catalog: dict[str, Any],
    presentation: str,
    major_code: str,
) -> list[str]:
    mods = sorted(
        tables["courses"]
        .loc[tables["courses"]["code_presentation"] == presentation, "code_module"]
        .astype(str)
        .unique()
    )
    courses_meta = catalog["courses"]
    return [c for c in mods if c in courses_meta and major_code in courses_meta[c]["majors"]]


def compute_scored_snapshot(
    tables: dict[str, pd.DataFrame],
    artifact_dir: Path,
    presentation: str,
    week: int,
    model_name: str = "boosting",
) -> tuple[pd.DataFrame, float]:
    """Sinh snapshot bằng chính `src.features.build_snapshot()` và chấm theo ngưỡng hệ thống."""
    pop = build_population(tables)
    pop_pres = pop[pop["code_presentation"] == presentation].copy()
    tables_pres = {
        k: (
            v[v["code_presentation"] == presentation].copy()
            if "code_presentation" in v.columns
            else v
        )
        for k, v in tables.items()
    }
    snap = build_snapshot(week, tables_pres, pop_pres).reset_index(drop=True)
    bundle, tau = load_model_bundle(artifact_dir=artifact_dir, model_name=model_name, week=week)
    feats = bundle["features"]
    cal = bundle["calibrator"]
    X = snap.reindex(columns=feats).to_numpy(dtype="float64")
    p_cal = cal.predict_proba(X)[:, 1]

    snap["_prob"] = p_cal
    snap["_is_alert"] = (p_cal >= tau).astype(int)
    snap["_status_label"] = np.where(
        snap["_is_alert"] == 1,
        "Cần ưu tiên hỗ trợ",
        "Theo dõi bình thường",
    )
    return snap, tau


def build_course_peer_averages(
    tables: dict[str, pd.DataFrame],
    presentation: str,
    week: int,
) -> dict[str, dict[str, float]]:
    """Trung bình từng bài đánh giá và trung bình loại tài nguyên trong cùng môn/kỳ đến tuần cắt."""
    cutoff = 7 * week
    asm = tables["assessments"]
    asm_p = asm[
        (asm["code_presentation"] == presentation)
        & asm["date"].notna()
        & (asm["date"] <= cutoff)
    ][["id_assessment", "code_module"]]

    sa = tables["studentAssessment"]
    sa_p = sa[(sa["is_banked"] == 0) & (sa["date_submitted"] <= cutoff) & sa["score"].notna()]
    sa_m = sa_p.merge(asm_p, on="id_assessment", how="inner")
    by_asm = sa_m.groupby("id_assessment")["score"].mean().to_dict()
    by_mod = sa_m.groupby("code_module")["score"].mean().to_dict()
    return {"by_assessment": by_asm, "by_module": by_mod}


def build_prior_term_averages(
    tables: dict[str, pd.DataFrame],
    current_presentation: str,
) -> dict[int, tuple[str, float]]:
    """Tính điểm TB quá trình thực tế ở học kỳ gần nhất TRƯỚC học kỳ hiện tại (chỉ nếu có thật)."""
    if current_presentation not in PRESENTATION_ORDER:
        return {}
    cur_idx = PRESENTATION_ORDER.index(current_presentation)
    prior_pres = list(PRESENTATION_ORDER[:cur_idx])
    if not prior_pres:
        return {}

    asm = tables["assessments"]
    asm_prev = asm[asm["code_presentation"].isin(prior_pres) & asm["date"].notna()][
        ["id_assessment", "code_presentation", "weight"]
    ]
    sa = tables["studentAssessment"]
    sa_prev = sa[(sa["is_banked"] == 0) & sa["score"].notna()].merge(
        asm_prev, on="id_assessment", how="inner"
    )
    if sa_prev.empty:
        return {}

    sa_prev["_pres_idx"] = sa_prev["code_presentation"].map({p: i for i, p in enumerate(prior_pres)})
    sa_prev["_w_score"] = sa_prev["score"] * sa_prev["weight"]
    grp = sa_prev.groupby(["id_student", "code_presentation", "_pres_idx"]).agg(
        ws=("_w_score", "sum"),
        wt=("weight", "sum"),
    ).reset_index()
    grp = grp[grp["wt"] > 0]
    grp["avg"] = grp["ws"] / grp["wt"]
    grp = grp.sort_values(["id_student", "_pres_idx"]).groupby("id_student").last()
    return {
        int(sid): (str(row["code_presentation"]), round(float(row["avg"]), 1))
        for sid, row in grp.iterrows()
    }


def build_student_gradebook(
    tables: dict[str, pd.DataFrame],
    peer_avgs: dict[str, dict[str, float]],
    code_module: str,
    presentation: str,
    id_student: int,
    week: int,
) -> pd.DataFrame:
    """Xây bảng điểm bài đánh giá thực tế của sinh viên tính đến tuần cắt `week`."""
    cutoff = 7 * week
    asm = tables["assessments"]
    asm_mod = asm[
        (asm["code_module"] == code_module)
        & (asm["code_presentation"] == presentation)
        & asm["date"].notna()
        & (asm["date"] <= cutoff)
    ].sort_values("date")

    sa = tables["studentAssessment"]
    sa_stu = sa[
        (sa["id_student"] == id_student)
        & (sa["date_submitted"] <= cutoff)
    ]

    by_asm_avg = peer_avgs["by_assessment"]
    rows = []
    for seq_i, (_, a) in enumerate(asm_mod.iterrows(), start=1):
        aid = int(a["id_assessment"])
        atype = str(a["assessment_type"])
        dl = int(round(float(a["date"])))
        weight = float(a["weight"])
        sub = sa_stu[sa_stu["id_assessment"] == aid]

        class_avg = by_asm_avg.get(aid)
        class_avg_val = round(float(class_avg), 1) if class_avg is not None and not np.isnan(class_avg) else None

        if sub.empty:
            status = "Chưa nộp (quá hạn)"
            sub_day = None
            late_days = None
            score_val = None
            is_banked = 0
        else:
            rec = sub.iloc[-1]
            is_banked = int(rec["is_banked"]) if pd.notna(rec["is_banked"]) else 0
            sub_day = int(round(float(rec["date_submitted"]))) if pd.notna(rec["date_submitted"]) else None
            score_val = round(float(rec["score"]), 1) if pd.notna(rec["score"]) else None
            if is_banked == 1:
                status = "Bảo lưu / Miễn"
                late_days = 0
            elif sub_day is not None and sub_day > dl:
                late_days = sub_day - dl
                status = f"Nộp trễ {late_days} ngày"
            elif score_val is None:
                late_days = 0
                status = "Đã nộp (chờ chấm)"
            else:
                late_days = 0
                status = "Đúng hạn"

        rows.append({
            "id_assessment": aid,
            "Bài đánh giá": f"Bài {seq_i} ({atype})",
            "Loại": ASSESSMENT_TYPE_VI.get(atype, atype),
            "atype_raw": atype,
            "Hạn nộp (ngày)": dl,
            "Ngày nộp": sub_day,
            "Trạng thái": status,
            "Trọng số (%)": round(weight, 1),
            "Điểm (/100)": score_val,
            "TB lớp (/100)": class_avg_val,
            "is_banked": is_banked,
            "late_days": late_days,
        })
    return pd.DataFrame(rows)


def _safe_num(val: Any) -> float | None:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if pd.isna(val):
        return None
    return float(val)


def evaluate_reasons(
    row: pd.Series,
    gradebook: pd.DataFrame,
    snap_course_df: pd.DataFrame,
    prior_term_map: dict[int, tuple[str, float]],
    catalog: dict[str, Any],
    templates: list[dict[str, Any]],
    week: int,
) -> list[dict[str, Any]]:
    """Áp dụng thư viện template JSON chỉ từ dữ liệu thật; thiếu trường thì bỏ qua."""
    code_module = str(row["code_module"])
    id_student = int(row["id_student"])
    course_info = catalog["courses"].get(code_module, {})
    course_name = course_info.get("name", code_module)

    avg_score = _safe_num(row.get("avg_score_weighted"))
    n_opened = int(row.get("n_assessments_opened", 0) or 0)
    n_missed = int(row.get("n_missed", 0) or 0)
    n_late = int(row.get("n_late", 0) or 0)
    avg_late_days = _safe_num(row.get("avg_late_days"))
    max_late_days = _safe_num(row.get("max_late_days"))
    avg_tma = _safe_num(row.get("avg_tma"))
    avg_cma = _safe_num(row.get("avg_cma"))
    zero_vle = int(row.get("n_zero_vle_flag", 0) or 0)
    gap_days = _safe_num(row.get("gap_days_last_active"))
    clicks_now = _safe_num(row.get(f"clicks_w{week}"))
    clicks_prev3 = _safe_num(row.get("mean_prev3_clicks"))
    drop_ratio = _safe_num(row.get("clicks_drop_ratio"))
    n_act_types = _safe_num(row.get("n_activity_types"))
    prev_attempts = int(row.get("num_of_prev_attempts", 0) or 0)
    studied_credits = int(row.get("studied_credits", 0) or 0)

    # Trung bình lớp từ snapshot cùng môn/kỳ (dữ liệu thật)
    course_avg = _safe_num(snap_course_df["avg_score_weighted"].mean()) if "avg_score_weighted" in snap_course_df else None
    course_avg_types = _safe_num(snap_course_df["n_activity_types"].mean()) if "n_activity_types" in snap_course_df else None

    # Bài gần nhất vs trung bình các bài trước (từ bảng điểm thật đã lọc is_banked=0)
    graded_gb = (
        gradebook[(gradebook["is_banked"] == 0) & gradebook["Điểm (/100)"].notna()]
        .sort_values("Hạn nộp (ngày)")
        if not gradebook.empty
        else pd.DataFrame()
    )
    latest_score = prior_score = score_drop_abs = None
    latest_aid = None
    prior_aids: list[int] = []
    if len(graded_gb) >= 2:
        latest_score = float(graded_gb.iloc[-1]["Điểm (/100)"])
        latest_aid = int(graded_gb.iloc[-1]["id_assessment"])
        prior_vals = graded_gb.iloc[:-1]["Điểm (/100)"].astype(float)
        prior_score = round(float(prior_vals.mean()), 1)
        prior_aids = [int(x) for x in graded_gb.iloc[:-1]["id_assessment"].tolist()]
        if latest_score < prior_score - 5.0:
            score_drop_abs = round(prior_score - latest_score, 1)

    # Học kỳ trước (chỉ có nếu sinh viên thật sự học ở kỳ trước)
    prev_term_info = prior_term_map.get(id_student)
    prev_term = prev_term_avg = prev_term_drop = None
    if prev_term_info is not None and avg_score is not None:
        pt_name, pt_avg = prev_term_info
        if avg_score < pt_avg - 5.0:
            prev_term = pt_name
            prev_term_avg = f"{pt_avg:.1f}"
            prev_term_drop = f"{(pt_avg - avg_score):.1f}"

    # Xác định điều kiện kích hoạt từng template & dòng bảng điểm liên quan
    values_by_tid: dict[str, tuple[dict[str, Any], list[int], list[str]]] = {}

    if not gradebook.empty:
        missed_aids = gradebook.loc[
            gradebook["Trạng thái"] == "Chưa nộp (quá hạn)", "id_assessment"
        ].astype(int).tolist()
        if missed_aids:
            # Dùng đúng số dòng thực tế "Chưa nộp (quá hạn)" trong bảng điểm để
            # không bao giờ lệch với bài đã bảo lưu/miễn (is_banked=1).
            values_by_tid["missed_assessments"] = (
                {
                    "n_missed": len(missed_aids),
                    "course_name": course_name,
                    "code_module": code_module,
                    "n_opened": len(gradebook),
                    "week": week,
                },
                missed_aids,
                ["Trạng thái", "Ngày nộp"],
            )

    if avg_score is not None and avg_score < 50.0 and not graded_gb.empty:
        aids = graded_gb.loc[graded_gb["Điểm (/100)"] < 50.0, "id_assessment"].astype(int).tolist()
        if not aids:
            aids = graded_gb["id_assessment"].astype(int).tolist()
        values_by_tid["low_weighted_score"] = (
            {"course_name": course_name, "code_module": code_module, "avg_score": f"{avg_score:.1f}", "below_pass_gap": f"{(50.0 - avg_score):.1f}"},
            aids,
            ["Điểm (/100)"],
        )

    if score_drop_abs is not None and latest_aid is not None:
        values_by_tid["score_drop_within_term"] = (
            {
                "course_name": course_name,
                "code_module": code_module,
                "latest_score": f"{latest_score:.1f}",
                "score_drop_abs": f"{score_drop_abs:.1f}",
                "prior_score": f"{prior_score:.1f}",
            },
            [latest_aid] + prior_aids,
            ["Điểm (/100)"],
        )

    if zero_vle == 1:
        values_by_tid["zero_vle_activity"] = (
            {"week": week, "course_name": course_name, "code_module": code_module},
            [],
            [],
        )
    elif gap_days is not None and gap_days >= 10:
        values_by_tid["long_inactivity_gap"] = (
            {"gap_days": int(round(gap_days)), "course_name": course_name, "code_module": code_module, "week": week},
            [],
            [],
        )

    if avg_score is not None and course_avg is not None and avg_score < course_avg - 5.0 and not graded_gb.empty:
        aids = graded_gb.loc[
            graded_gb["TB lớp (/100)"].notna() & (graded_gb["Điểm (/100)"] < graded_gb["TB lớp (/100)"]),
            "id_assessment",
        ].astype(int).tolist()
        if not aids:
            aids = graded_gb["id_assessment"].astype(int).tolist()
        values_by_tid["score_below_course_avg"] = (
            {
                "course_name": course_name,
                "code_module": code_module,
                "avg_score": f"{avg_score:.1f}",
                "course_avg": f"{course_avg:.1f}",
                "below_course_gap": f"{(course_avg - avg_score):.1f}",
            },
            aids,
            ["Điểm (/100)", "TB lớp (/100)"],
        )

    if prev_term is not None and prev_term_avg is not None and prev_term_drop is not None and not graded_gb.empty:
        values_by_tid["score_drop_vs_prev_term"] = (
            {
                "course_name": course_name,
                "code_module": code_module,
                "avg_score": f"{avg_score:.1f}",
                "prev_term": prev_term,
                "prev_term_avg": prev_term_avg,
                "prev_term_drop": prev_term_drop,
            },
            graded_gb["id_assessment"].astype(int).tolist(),
            ["Điểm (/100)"],
        )

    if not gradebook.empty:
        late_df = gradebook[gradebook["Trạng thái"].str.startswith("Nộp trễ")]
        if not late_df.empty:
            late_vals = late_df["late_days"].dropna().astype(float)
            aids = late_df["id_assessment"].astype(int).tolist()
            # Tính trung bình trên CHÍNH các bài nộp trễ (không pha 0 của bài đúng hạn)
            values_by_tid["late_submissions"] = (
                {
                    "n_late": len(aids),
                    "course_name": course_name,
                    "code_module": code_module,
                    "avg_late_days": f"{float(late_vals.mean()):.1f}",
                    "max_late_days": int(round(float(late_vals.max()))),
                },
                aids,
                ["Trạng thái", "Ngày nộp", "Hạn nộp (ngày)"],
            )

    if avg_tma is not None and avg_cma is not None and avg_tma < avg_cma - 8.0 and not graded_gb.empty:
        aids = graded_gb["id_assessment"].astype(int).tolist()
        values_by_tid["cma_tma_gap"] = (
            {
                "course_name": course_name,
                "code_module": code_module,
                "avg_tma": f"{avg_tma:.1f}",
                "avg_cma": f"{avg_cma:.1f}",
                "tma_cma_gap": f"{(avg_cma - avg_tma):.1f}",
            },
            aids,
            ["Loại", "Điểm (/100)"],
        )

    if (
        zero_vle == 0
        and drop_ratio is not None
        and drop_ratio <= -0.30
        and clicks_now is not None
        and clicks_prev3 is not None
        and clicks_prev3 > 0
    ):
        values_by_tid["vle_activity_drop"] = (
            {
                "week": week,
                "course_name": course_name,
                "code_module": code_module,
                "clicks_now": int(round(clicks_now)),
                "drop_pct": int(round(abs(drop_ratio) * 100)),
                "clicks_prev3": f"{clicks_prev3:.1f}",
            },
            [],
            [],
        )

    if prev_attempts >= 1 and studied_credits >= 19:
        values_by_tid["heavy_load_retake"] = (
            {
                "course_name": course_name,
                "code_module": code_module,
                "prev_attempts": prev_attempts,
                "studied_credits": studied_credits,
            },
            [],
            [],
        )

    if (
        zero_vle == 0
        and n_act_types is not None
        and course_avg_types is not None
        and n_act_types + 1.5 <= course_avg_types
    ):
        values_by_tid["low_resource_diversity"] = (
            {
                "course_name": course_name,
                "code_module": code_module,
                "n_activity_types": int(round(n_act_types)),
                "course_avg_types": f"{course_avg_types:.1f}",
                "week": week,
            },
            [],
            [],
        )

    n_missed_gb = int((gradebook["Trạng thái"] == "Chưa nộp (quá hạn)").sum()) if not gradebook.empty else 0
    if len(gradebook) > 0 and avg_score is None and n_missed_gb == 0:
        aids = gradebook["id_assessment"].astype(int).tolist()
        values_by_tid["no_graded_score_yet"] = (
            {"week": week, "course_name": course_name, "code_module": code_module, "n_opened": len(gradebook)},
            aids,
            ["Trạng thái", "Điểm (/100)"],
        )

    # Render template, kiểm tra chặt required_fields (thiếu -> bỏ qua, không tự bịa)
    reasons: list[dict[str, Any]] = []
    for tpl in templates:
        tid = tpl["id"]
        if tid not in values_by_tid:
            continue
        vals, aids, cols = values_by_tid[tid]
        if any(k not in vals or vals[k] is None or vals[k] == "" for k in tpl["required_fields"]):
            continue
        reasons.append({
            "id": tid,
            "name": tpl["name"],
            "severity": tpl["severity"],
            "severity_label": SEVERITY_LABEL_VI.get(tpl["severity"], tpl["severity"]),
            "severity_rank": int(tpl.get("severity_rank", 1)),
            "text": tpl["description"].format(**vals),
            "action_hint": tpl["action_hint"],
            "email_bullet": tpl.get("email_bullet", tpl["description"]).format(**vals),
            "highlight_type": tpl.get("highlight_type", "graded"),
            "highlight_assessment_ids": aids,
            "highlight_columns": cols,
        })

    reasons.sort(key=lambda r: (-r["severity_rank"], r["name"]))
    return reasons
