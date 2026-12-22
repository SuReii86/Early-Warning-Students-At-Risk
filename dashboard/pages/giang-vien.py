"""Trang Giảng viên (/giang-vien) — Chỉ đọc dữ liệu học vụ.

Luồng 3 bước nối tiếp:
  1. Chọn ngành & tìm kiếm / lọc danh sách sinh viên.
  2. Xem bảng điểm quá trình thực tế + lý do báo động theo mẫu câu (bấm vào
     lý do để làm nổi bật các dòng/ô điểm liên quan để tự đối chiếu).
  3. Chủ động gửi thông báo và đặt lịch gặp (bắt buộc xem trước & xác nhận,
     lưu lịch sử tách biệt hoàn toàn khỏi dữ liệu học tập).

Trang này KHÔNG sửa, xóa hay ghi bất kỳ dữ liệu nào vào bộ dữ liệu gốc.
"""
from __future__ import annotations

import html
import sys
from datetime import datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.lecturer.engine import (  # noqa: E402
    DEFAULT_ARTIFACT_DIR,
    DEFAULT_DATASET_DIR,
    available_majors_for_presentation,
    available_presentations,
    build_course_peer_averages,
    build_prior_term_averages,
    build_student_gradebook,
    compute_scored_snapshot,
    course_modules_for_major,
    evaluate_reasons,
    load_catalog,
    load_dataset_readonly,
    load_templates,
)
from dashboard.lecturer.notifier import (  # noqa: E402
    build_default_email,
    compose_full_body,
    load_notification_history,
    send_notification,
    smtp_configured,
    validate_notification_form,
)

st.set_page_config(
    page_title="Cổng Giảng viên — Theo dõi & Hỗ trợ Sinh viên",
    layout="wide",
    page_icon="🎓",
)

st.markdown(
    """
    <style>
      .gv-banner {
        background: #f0f6ff; border-left: 4px solid #2563eb;
        padding: 0.75rem 1rem; border-radius: 6px; margin-bottom: 1rem;
        font-size: 0.94rem; color: #1e3a5f;
      }
      .gv-badge-high { background:#fee2e2; color:#991b1b; padding:2px 8px; border-radius:999px; font-weight:600; font-size:0.8rem; }
      .gv-badge-medium { background:#fef3c7; color:#92400e; padding:2px 8px; border-radius:999px; font-weight:600; font-size:0.8rem; }
      .gv-badge-low { background:#e0f2fe; color:#075985; padding:2px 8px; border-radius:999px; font-weight:600; font-size:0.8rem; }
      .gv-status-alert { background:#fee2e2; color:#991b1b; padding:4px 10px; border-radius:6px; font-weight:700; display:inline-block; }
      .gv-status-ok { background:#dcfce7; color:#166534; padding:4px 10px; border-radius:6px; font-weight:700; display:inline-block; }
      .gv-table { width:100%; border-collapse:collapse; font-size:0.9rem; margin-top:0.4rem; }
      .gv-table th { background:#f1f5f9; color:#0f172a; text-align:left; padding:8px 10px; border-bottom:2px solid #cbd5e1; }
      .gv-table td { padding:8px 10px; border-bottom:1px solid #e2e8f0; color:#1e293b; }
      .gv-row-hl td { background:#fef9c3 !important; }
      .gv-cell-hl { background:#fde047 !important; font-weight:700; outline:2px solid #ca8a04; }
      .gv-card { border:1px solid #e2e8f0; border-radius:8px; padding:0.75rem 0.9rem; margin-bottom:0.65rem; background:#ffffff; }
      .gv-card-active { border:2px solid #ca8a04; background:#fefce8; }
      .gv-ctx-box { border:1px solid #e2e8f0; border-radius:8px; padding:0.75rem 0.9rem; margin-top:0.8rem; background:#f8fafc; }
      .gv-ctx-hl { border:2px solid #ca8a04; background:#fefce8; }
      .gv-muted { color:#64748b; font-size:0.85rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Bộ nhớ đệm chỉ đọc (read-only cache)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Đang tải dữ liệu học vụ...")
def _get_tables() -> dict[str, pd.DataFrame]:
    return load_dataset_readonly(DEFAULT_DATASET_DIR)


@st.cache_data(show_spinner="Đang chuẩn bị danh sách sinh viên...")
def _get_scored(presentation: str, week: int) -> tuple[pd.DataFrame, float]:
    tables = _get_tables()
    return compute_scored_snapshot(tables, DEFAULT_ARTIFACT_DIR, presentation, week, "boosting")


@st.cache_data(show_spinner=False)
def _get_peer_avgs(presentation: str, week: int) -> dict[str, dict[str, float]]:
    return build_course_peer_averages(_get_tables(), presentation, week)


@st.cache_data(show_spinner=False)
def _get_prior_terms(presentation: str) -> dict[int, tuple[str, float]]:
    return build_prior_term_averages(_get_tables(), presentation)


def _render_gradebook_html(
    gb: pd.DataFrame,
    highlight_ids: set[int],
    highlight_cols: set[str],
) -> str:
    display_cols = [
        "Bài đánh giá",
        "Loại",
        "Hạn nộp (ngày)",
        "Ngày nộp",
        "Trạng thái",
        "Trọng số (%)",
        "Điểm (/100)",
        "TB lớp (/100)",
    ]
    if gb.empty:
        return "<p class='gv-muted'>Chưa có bài đánh giá nào đến hạn trong khoảng thời gian này.</p>"

    ths = "".join(f"<th>{html.escape(c)}</th>" for c in display_cols)
    trs = []
    for _, r in gb.iterrows():
        aid = int(r["id_assessment"])
        row_hl = aid in highlight_ids
        tr_cls = " class='gv-row-hl'" if row_hl else ""
        tds = []
        for c in display_cols:
            raw = r[c]
            if raw is None or (isinstance(raw, float) and np.isnan(raw)):
                txt = "—"
            elif isinstance(raw, float):
                txt = f"{raw:.1f}"
            else:
                txt = str(raw)
            cell_cls = " class='gv-cell-hl'" if (row_hl and c in highlight_cols) else ""
            if c == "Bài đánh giá" and row_hl:
                txt = f"▶ {txt}"
            tds.append(f"<td{cell_cls}>{html.escape(txt)}</td>")
        trs.append(f"<tr{tr_cls}>{''.join(tds)}</tr>")
    return f"<table class='gv-table'><thead><tr>{ths}</tr></thead><tbody>{''.join(trs)}</tbody></table>"


def _fmt_pct(prob: float) -> str:
    return ">99%" if prob >= 1.0 else f"{prob * 100:.0f}%"


def _clear_selection_state(stu_key: str) -> None:
    if st.session_state.get("gv_last_stu_key") != stu_key:
        st.session_state["gv_last_stu_key"] = stu_key
        st.session_state["gv_active_reason_id"] = None
        st.session_state["gv_show_notify_form"] = False
        st.session_state["gv_preview_ready"] = False
        st.session_state.pop("gv_preview_payload", None)


# ---------------------------------------------------------------------------
# Kiểm tra sẵn sàng dữ liệu (fail loud bằng tiếng Việt dễ hiểu)
# ---------------------------------------------------------------------------
st.title("🎓 Cổng Giảng viên — Theo dõi & Hỗ trợ Sinh viên")
st.markdown(
    "<div class='gv-banner'>"
    "<strong>Lưu ý chỉ đọc:</strong> Mức cảnh báo và các lý do bên dưới là thông tin "
    "tham khảo để giảng viên đối chiếu với bảng điểm thực tế và tự quyết định việc liên hệ "
    "hỗ trợ. Đây <strong>không</strong> phải kết luận cuối cùng về sinh viên. "
    "Trang này không sửa, xóa hay làm thay đổi dữ liệu học tập."
    "</div>",
    unsafe_allow_html=True,
)

if not DEFAULT_DATASET_DIR.is_dir() or not (DEFAULT_ARTIFACT_DIR / "models").is_dir():
    st.error("Chưa tìm thấy dữ liệu học vụ hoặc thông tin cảnh báo sẵn sàng để hiển thị.")
    st.stop()

try:
    tables = _get_tables()
    catalog = load_catalog()
    templates = load_templates()
except Exception as exc:
    st.error(f"Không thể tải dữ liệu học vụ: {exc}")
    st.stop()

# ---------------------------------------------------------------------------
# Bước 1 — Chọn ngành và danh sách sinh viên
# ---------------------------------------------------------------------------
st.subheader("1. Chọn ngành và danh sách sinh viên")

pres_list = available_presentations(tables)
default_pres_idx = len(pres_list) - 1  # Mặc định học kỳ mới nhất (2027A)

fc1, fc2, fc3 = st.columns([1.1, 1.0, 2.2])
selected_pres = fc1.selectbox("Học kỳ", pres_list, index=default_pres_idx)
selected_week = fc2.selectbox("Mốc tuần học", [3, 5, 7], index=1, format_func=lambda w: f"Tuần {w}")

majors_info = available_majors_for_presentation(tables, catalog, selected_pres)
if not majors_info:
    st.warning("Học kỳ này chưa có môn học thuộc các ngành trong danh mục tham chiếu.")
    st.stop()

major_labels = [f"{code} — {name} ({n_m} môn)" for code, name, n_m in majors_info]
major_choice_idx = fc3.selectbox(
    "Ngành đào tạo (11 ngành đại trà)",
    range(len(majors_info)),
    format_func=lambda i: major_labels[i],
)
selected_major_code, selected_major_name, _ = majors_info[major_choice_idx]

st.caption(
    "ℹ️ Dữ liệu gốc đã ẩn danh và không lưu riêng cột ngành của từng sinh viên; "
    "danh sách dưới đây tổng hợp các sinh viên đang theo học các môn thuộc chương trình "
    f"đào tạo ngành **{selected_major_name}** trong học kỳ **{selected_pres}**."
)

scored_df, _system_tau = _get_scored(selected_pres, selected_week)
major_mods = course_modules_for_major(tables, catalog, selected_pres, selected_major_code)
major_df = scored_df[scored_df["code_module"].isin(major_mods)].copy()

# Thanh lọc & tìm kiếm
sc1, sc2, sc3 = st.columns([1.8, 1.3, 1.3])
search_text = sc1.text_input(
    "Tìm theo mã sinh viên hoặc mã môn",
    placeholder="Ví dụ: 24520123 hoặc IT003",
    help="Dữ liệu đã ẩn danh để bảo vệ thông tin cá nhân nên không lưu họ tên sinh viên.",
)
status_filter = sc2.selectbox(
    "Lọc theo mức cảnh báo",
    ["Tất cả", "Cần ưu tiên hỗ trợ", "Theo dõi bình thường"],
)
mod_filter = sc3.selectbox(
    "Lọc theo môn học",
    ["Tất cả môn trong ngành"] + major_mods,
    format_func=lambda m: (
        m if m == "Tất cả môn trong ngành"
        else f"{m} — {catalog['courses'].get(m, {}).get('name', m)}"
    ),
)

filtered = major_df.copy()
if mod_filter != "Tất cả môn trong ngành":
    filtered = filtered[filtered["code_module"] == mod_filter]
if status_filter != "Tất cả":
    filtered = filtered[filtered["_status_label"] == status_filter]
if search_text.strip():
    q = search_text.strip().lower()
    filtered = filtered[
        filtered["id_student"].astype(str).str.contains(q, regex=False)
        | filtered["code_module"].astype(str).str.lower().str.contains(q, regex=False)
    ]

# Thống kê nhanh của ngành đã chọn
m1, m2, m3, m4 = st.columns(4)
n_total_m = len(major_df)
n_alert_m = int((major_df["_is_alert"] == 1).sum())
n_ok_m = n_total_m - n_alert_m
m1.metric("Lượt học trong ngành", f"{n_total_m:,}")
m2.metric("Cần ưu tiên hỗ trợ", f"{n_alert_m:,}")
m3.metric("Theo dõi bình thường", f"{n_ok_m:,}")
m4.metric("Kết quả khớp bộ lọc", f"{len(filtered):,}")

if filtered.empty:
    st.info("Không có sinh viên nào khớp điều kiện lọc hiện tại.")
    st.stop()

filtered = filtered.sort_values(["_is_alert", "_prob", "id_student"], ascending=[False, False, True]).reset_index(drop=True)

list_view = pd.DataFrame({
    "Mã sinh viên": filtered["id_student"].astype(str),
    "Mã môn": filtered["code_module"],
    "Tên môn học": filtered["code_module"].map(lambda c: catalog["courses"].get(c, {}).get("name", c)),
    "Mức cảnh báo": filtered["_status_label"],
    "Mức độ lưu ý": filtered["_prob"].map(_fmt_pct),
    "Điểm QT (/100)": filtered["avg_score_weighted"].map(lambda v: "—" if pd.isna(v) else f"{v:.1f}"),
    "Bài quá hạn": filtered["n_missed"].fillna(0).astype(int),
    "Bài nộp trễ": filtered["n_late"].fillna(0).astype(int),
    "Số ngày nghỉ xem bài": filtered["gap_days_last_active"].fillna(0).astype(int),
})
st.dataframe(list_view, hide_index=True, use_container_width=True, height=260)

# Chọn sinh viên xem chi tiết
max_select = min(len(filtered), 300)
if len(filtered) > max_select:
    st.caption(f"Danh sách có {len(filtered):,} mục; đang hiển thị {max_select} mục ưu tiên đầu tiên trong ô chọn.")
options_df = filtered.iloc[:max_select]
sel_options = [
    f"{int(r['id_student'])} · {r['code_module']} — {r['_status_label']} ({_fmt_pct(float(r['_prob']))})"
    for _, r in options_df.iterrows()
]
sel_idx = st.selectbox(
    "Chọn sinh viên để xem bảng điểm và lý do chi tiết",
    range(len(sel_options)),
    format_func=lambda i: sel_options[i],
)
stu_row = options_df.iloc[sel_idx]
id_student = int(stu_row["id_student"])
code_module = str(stu_row["code_module"])
course_name = catalog["courses"].get(code_module, {}).get("name", code_module)
stu_key = f"{selected_pres}|{selected_week}|{code_module}|{id_student}"
_clear_selection_state(stu_key)

# ---------------------------------------------------------------------------
# Bước 2 — Chi tiết sinh viên: bảng điểm thực tế & lý do cảnh báo
# ---------------------------------------------------------------------------
st.markdown("---")
st.subheader(f"2. Hồ sơ học tập — SV {id_student} · {course_name} ({code_module})")

peer_avgs = _get_peer_avgs(selected_pres, selected_week)
prior_term_map = _get_prior_terms(selected_pres)
gradebook = build_student_gradebook(
    tables, peer_avgs, code_module, selected_pres, id_student, selected_week
)
course_snap = scored_df[scored_df["code_module"] == code_module]
reasons = evaluate_reasons(
    stu_row, gradebook, course_snap, prior_term_map, catalog, templates, selected_week
)

# Khối tóm tắt trên đầu
is_alert = int(stu_row["_is_alert"]) == 1
status_html = (
    "<span class='gv-status-alert'>Cần ưu tiên hỗ trợ</span>"
    if is_alert
    else "<span class='gv-status-ok'>Theo dõi bình thường</span>"
)
sum1, sum2, sum3, sum4 = st.columns([1.4, 1.0, 1.0, 1.2])
with sum1:
    st.markdown(f"**Mức cảnh báo:** {status_html}", unsafe_allow_html=True)
    st.caption(f"Mức độ cần lưu ý ước tính đến tuần {selected_week}: **{_fmt_pct(float(stu_row['_prob']))}**")
sum2.metric("Số tín chỉ kỳ này", int(stu_row["studied_credits"]))
sum3.metric("Số lần học lại môn", int(stu_row["num_of_prev_attempts"]))
sum4.metric("Số lý do ghi nhận", len(reasons))

if reasons:
    top3_txt = "\n".join(
        f"- **[{r['severity_label']}] {r['name']}:** {r['text']}"
        for r in reasons[:3]
    )
    st.markdown("**Tóm tắt tối đa 3 lý do nghiêm trọng nhất:**\n" + top3_txt)
else:
    st.success("Chưa ghi nhận điểm bất thường nào cần lưu ý theo các tiêu chí hiện có đến tuần này.")

# Ánh xạ highlight khi giảng viên bấm vào lý do
active_rid = st.session_state.get("gv_active_reason_id")
active_reason = next((r for r in reasons if r["id"] == active_rid), None)
hl_ids = set(active_reason["highlight_assessment_ids"]) if active_reason else set()
hl_cols = set(active_reason["highlight_columns"]) if active_reason else set()
hl_context = bool(
    active_reason and active_reason["highlight_type"] in ("activity", "course_context")
)

col_gb, col_rs = st.columns([1.35, 1.0])

with col_gb:
    st.markdown("#### Bảng điểm các bài đánh giá (đến tuần " + str(selected_week) + ")")
    if active_reason:
        hc1, hc2 = st.columns([3.2, 1.0])
        if hl_ids:
            hc1.info(f"Đang làm nổi bật các bài liên quan đến: **{active_reason['name']}**")
        else:
            hc1.info(f"Lý do **{active_reason['name']}** thuộc mục hoạt động học liệu / tải học tập bên dưới.")
        if hc2.button("Bỏ nổi bật", key="gv_clear_hl"):
            st.session_state["gv_active_reason_id"] = None
            st.rerun()

    st.markdown(
        _render_gradebook_html(gradebook, hl_ids, hl_cols),
        unsafe_allow_html=True,
    )
    st.caption(
        "Ghi chú: Bảng trên chỉ hiển thị các bài đánh giá đã đến hạn và dữ liệu ghi nhận "
        f"đến hết tuần {selected_week} (chưa có điểm thi cuối kỳ)."
    )

    # Khối đối chiếu hoạt động học liệu (để highlight các lý do không nằm ở dòng điểm)
    ctx_cls = "gv-ctx-box gv-ctx-hl" if hl_context else "gv-ctx-box"
    clicks_now = int(round(float(stu_row.get(f"clicks_w{selected_week}", 0) or 0)))
    clicks_prev = float(stu_row.get("mean_prev3_clicks", 0) or 0)
    gap_days = int(round(float(stu_row.get("gap_days_last_active", 0) or 0)))
    n_types = int(round(float(stu_row.get("n_activity_types", 0) or 0)))
    cum_clicks = int(round(float(stu_row.get("cum_clicks", 0) or 0)))
    course_avg_types = course_snap["n_activity_types"].mean() if "n_activity_types" in course_snap else float("nan")
    avg_types_txt = "—" if np.isnan(course_avg_types) else f"{course_avg_types:.1f}"

    st.markdown(
        f"<div class='{ctx_cls}'>"
        f"<strong>Tóm tắt hoạt động học liệu trực tuyến & tải học tập</strong><br/>"
        f"<span class='gv-muted'>"
        f"• Tổng lượt xem học liệu đến tuần {selected_week}: <strong>{cum_clicks:,}</strong> lượt<br/>"
        f"• Lượt xem tuần {selected_week}: <strong>{clicks_now:,}</strong> lượt "
        f"(TB các tuần trước: <strong>{clicks_prev:.1f}</strong> lượt/tuần)<br/>"
        f"• Số ngày gần nhất chưa truy cập: <strong>{gap_days}</strong> ngày<br/>"
        f"• Số loại tài liệu đã mở: <strong>{n_types}</strong> loại (TB lớp: <strong>{avg_types_txt}</strong> loại)<br/>"
        f"• Đăng ký học kỳ này: <strong>{int(stu_row['studied_credits'])}</strong> tín chỉ "
        f"(số lần học lại môn này: <strong>{int(stu_row['num_of_prev_attempts'])}</strong>)"
        f"</span></div>",
        unsafe_allow_html=True,
    )

with col_rs:
    st.markdown("#### Lý do cảnh báo đầy đủ (theo mức độ)")
    if not reasons:
        st.caption("Không có lý do bất thường nào để hiển thị.")
    for r in reasons:
        is_active = r["id"] == active_rid
        card_cls = "gv-card gv-card-active" if is_active else "gv-card"
        b_cls = f"gv-badge-{r['severity']}"
        st.markdown(
            f"<div class='{card_cls}'>"
            f"<span class='{b_cls}'>{html.escape(r['severity_label'])}</span> "
            f"<strong>{html.escape(r['name'])}</strong><br/>"
            f"<div style='margin-top:4px; font-size:0.9rem;'>{html.escape(r['text'])}</div>"
            f"<div class='gv-muted' style='margin-top:5px;'><strong>Gợi ý trao đổi:</strong> "
            f"{html.escape(r['action_hint'])}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
        btn_label = "Đang đối chiếu lý do này" if is_active else "Đối chiếu trên bảng"
        if st.button(btn_label, key=f"gv_hl_{stu_key}_{r['id']}", disabled=is_active):
            st.session_state["gv_active_reason_id"] = r["id"]
            st.rerun()

# ---------------------------------------------------------------------------
# Bước 3 — Thông báo và đặt lịch gặp (giảng viên chủ động xác nhận)
# ---------------------------------------------------------------------------
st.markdown("---")
st.subheader("3. Gửi thông báo & đặt lịch gặp")

if smtp_configured():
    st.success("Máy chủ email (SMTP) đã được cấu hình. Email sẽ được gửi thật khi giảng viên bấm xác nhận.")
else:
    st.warning(
        "Chế độ thử nghiệm (chưa cấu hình máy chủ email SMTP): "
        "khi xác nhận gửi, hệ thống chỉ ghi bản nháp email ra tệp nội bộ và lưu lịch sử riêng — "
        "**chưa gửi email thật đến sinh viên**."
    )

if not st.session_state.get("gv_show_notify_form", False):
    if st.button("✉️ Mở biểu mẫu gửi thông báo & đặt lịch gặp", type="primary"):
        st.session_state["gv_show_notify_form"] = True
        st.session_state["gv_preview_ready"] = False
        st.rerun()
else:
    default_subject, default_body = build_default_email(
        id_student, course_name, code_module, selected_pres, selected_week, reasons
    )
    default_dt = datetime.now() + timedelta(days=2)
    with st.form(key=f"gv_notify_form_{stu_key}"):
        nc1, nc2 = st.columns(2)
        instructor_name = nc1.text_input("Tên giảng viên gửi *", value="")
        recipient_email = nc2.text_input(
            "Email sinh viên (tự nhập) *",
            placeholder="mssv@gm.uit.edu.vn",
        )
        subject = st.text_input("Tiêu đề thông báo *", value=default_subject)
        body = st.text_area("Nội dung thông báo *", value=default_body, height=220)

        dc1, dc2, dc3 = st.columns([1.0, 1.0, 1.6])
        meet_date = dc1.date_input("Ngày hẹn gặp *", value=default_dt.date())
        meet_time = dc2.time_input("Giờ hẹn gặp *", value=time(9, 0))
        location = dc3.text_input("Địa điểm / Hình thức gặp *", placeholder="Phòng B1.xx hoặc link Meet")
        notes = st.text_input("Ghi chú thêm (không bắt buộc)", placeholder="Ví dụ: Em mang theo bài tập thực hành vừa rồi nhé")

        b_prev, b_cancel = st.columns([1.5, 1.0])
        submitted_preview = b_prev.form_submit_button("Xem trước thông báo", type="primary")
        clicked_cancel = b_cancel.form_submit_button("Đóng biểu mẫu")

    if clicked_cancel:
        st.session_state["gv_show_notify_form"] = False
        st.session_state["gv_preview_ready"] = False
        st.session_state.pop("gv_preview_payload", None)
        st.rerun()

    if submitted_preview:
        meeting_dt = datetime.combine(meet_date, meet_time)
        errors = validate_notification_form(
            instructor_name, recipient_email, subject, body, meeting_dt, location
        )
        if errors:
            st.session_state["gv_preview_ready"] = False
            for err in errors:
                st.error(err)
        else:
            st.session_state["gv_preview_ready"] = True
            st.session_state["gv_preview_payload"] = {
                "instructor_name": instructor_name.strip(),
                "recipient_email": recipient_email.strip(),
                "subject": subject.strip(),
                "body": body,
                "meeting_dt": meeting_dt.isoformat(),
                "location": location.strip(),
                "notes": notes.strip(),
                "reason_ids": [r["id"] for r in reasons[:3]],
            }

    if st.session_state.get("gv_preview_ready") and st.session_state.get("gv_preview_payload"):
        pl = st.session_state["gv_preview_payload"]
        meeting_dt = datetime.fromisoformat(pl["meeting_dt"])
        full_preview = compose_full_body(
            pl["body"], meeting_dt, pl["location"], pl["notes"], pl["instructor_name"]
        )
        st.markdown("##### Xem trước trước khi xác nhận gửi")
        st.info(
            f"**Người nhận:** {pl['recipient_email']}\n\n"
            f"**Tiêu đề:** {pl['subject']}\n\n"
            f"**Nội dung đầy đủ:**\n\n{full_preview}"
        )
        if not smtp_configured():
            st.warning("Nhắc lại: đang ở chế độ thử nghiệm — bấm xác nhận sẽ chỉ lưu bản nháp và lịch sử, KHÔNG gửi email thật.")

        cc1, cc2 = st.columns([1.4, 1.0])
        if cc1.button("✅ Xác nhận gửi thông báo", type="primary", key=f"gv_confirm_{stu_key}"):
            try:
                rec = send_notification(
                    instructor_name=pl["instructor_name"],
                    recipient_email=pl["recipient_email"],
                    subject=pl["subject"],
                    body=pl["body"],
                    meeting_dt=meeting_dt,
                    location=pl["location"],
                    notes=pl["notes"],
                    id_student=id_student,
                    code_module=code_module,
                    presentation=selected_pres,
                    week=selected_week,
                    reason_ids=pl["reason_ids"],
                )
                st.session_state["gv_preview_ready"] = False
                st.session_state["gv_show_notify_form"] = False
                st.session_state.pop("gv_preview_payload", None)
                if rec["mode"] == "dev":
                    st.success(
                        f"Đã lưu bản nháp (mã `{rec['notification_id']}`) vào lịch sử riêng. "
                        "Chưa gửi email thật vì chưa cấu hình máy chủ email."
                    )
                else:
                    st.success(f"Đã gửi thông báo qua email (mã `{rec['notification_id']}`).")
            except Exception as exc:
                st.error(f"Không thể gửi thông báo: {exc}")
        if cc2.button("Quay lại chỉnh sửa", key=f"gv_edit_{stu_key}"):
            st.session_state["gv_preview_ready"] = False
            st.rerun()

# Lịch sử thông báo đã gửi (lưu riêng tách khỏi dữ liệu học tập)
history = load_notification_history(id_student=id_student)
with st.expander(f"Lịch sử thông báo & lịch hẹn của sinh viên {id_student} ({len(history)})", expanded=bool(history)):
    if not history:
        st.caption("Chưa có thông báo nào được ghi nhận cho sinh viên này.")
    else:
        hist_df = pd.DataFrame([
            {
                "Thời điểm ghi nhận": h.get("sent_at", ""),
                "Giảng viên": h.get("instructor_name", ""),
                "Môn / Kỳ": f"{h.get('code_module', '')} / {h.get('code_presentation', '')}",
                "Email nhận": h.get("recipient_email_masked", ""),
                "Lịch hẹn": h.get("meeting_at", ""),
                "Địa điểm": h.get("location", ""),
                "Tiêu đề": h.get("subject", ""),
                "Chế độ": "Thử nghiệm (chưa gửi thật)" if h.get("mode") == "dev" else "SMTP (đã gửi)",
            }
            for h in history
        ])
        st.dataframe(hist_df, hide_index=True, use_container_width=True)
