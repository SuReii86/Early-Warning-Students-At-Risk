"""Dashboard cảnh báo sớm sinh viên có nguy cơ — Streamlit.

Chức năng (§8.2, R5):
  1. Nhận một THƯ MỤC dataset bất kỳ theo format OULAD (7 CSV).
  2. Sinh snapshot point-in-time tại tuần 3/5/7 bằng chính pipeline src/features.
  3. Chấm điểm bằng model đã train (bundle .pkl gồm model + calibrator + features).
  4. Hiển thị danh sách cảnh báo: risk + top-k lý do (SHAP) + hành động đề xuất
     + disclaimer. KHÔNG gắn nhãn năng lực, KHÔNG tự động xử phạt.

Chạy:
  .venv/bin/python -m streamlit run dashboard/app.py

Dataset mới không cần có nhãn (final_result): cảnh báo sớm là cho học kỳ
ĐANG diễn ra. Nếu có nhãn, dashboard tính thêm precision/recall ước lượng.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import config as C  # noqa: E402
from src.alerts import ACTIONS, DISCLAIMER, phrase  # noqa: E402
from src.cohort import build_population  # noqa: E402
from src.data_load import (  # noqa: E402
    REQUIRED_COLUMNS,
    describe_source,
    load_student_vle,
)
from src.features import build_snapshot  # noqa: E402

st.set_page_config(page_title="Cảnh báo sớm sinh viên", layout="wide",
                   page_icon="⚠️")

MAX_DAY = 7 * max(C.CUTOFF_WEEKS)  # 49


# ---------------------------------------------------------------------------
# Nạp dữ liệu (cached theo đường dẫn + mtime để không đọc lại mỗi rerun)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Đang nạp 7 bảng dữ liệu...")
def load_tables_from_dir(directory: str) -> dict[str, pd.DataFrame]:
    base = Path(directory)
    tables = {}
    for name in REQUIRED_COLUMNS:
        if name == "studentVle":
            tables[name] = load_student_vle(MAX_DAY, directory=base)
        else:
            from src.data_load import _read_csv
            tables[name] = _read_csv(name, directory=base)
    return tables


@st.cache_data(show_spinner="Đang tính snapshot point-in-time...")
def snapshot_for(directory: str, week: int) -> pd.DataFrame:
    tables = load_tables_from_dir(directory)
    pop = build_population(tables)
    return build_snapshot(week, tables, pop)


@st.cache_resource(show_spinner="Đang nạp model...")
def load_bundle(model_dir: str, model_name: str, week: int):
    path = Path(model_dir) / "models" / f"{model_name}_w{week}.pkl"
    if not path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy model: {path}. Hãy chạy `./run_all.sh` "
            f"(hoặc ML_PROFILE=uit ./run_all.sh) để huấn luyện trước."
        )
    with open(path, "rb") as f:
        return pickle.load(f)


def load_thresholds(model_dir: str) -> dict:
    path = Path(model_dir) / "reports" / "06_locked_thresholds.json"
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f).get("thresholds", {})


def shap_top_reasons(model, feats: list[str], X: np.ndarray, top_k: int):
    """Top-k lý do SHAP cho mỗi dòng; trả về list[list[(feature, value, shap)]].

    Logistic (sklearn Pipeline) không dùng được TreeExplainer → trả về lý do
    từ hệ số tuyến tính trên feature đã impute+scale (giải thích được, không crash).
    """
    from sklearn.pipeline import Pipeline

    if isinstance(model, Pipeline):
        pipe = model
        # transform qua impute+scale rồi dùng coef_
        Xt = pipe.named_steps["impute"].transform(X)
        Xt = pipe.named_steps["scale"].transform(Xt)
        coef = pipe.named_steps["clf"].coef_[0]
        contrib = Xt * coef  # (n, p) đóng góp tuyến tính từng feature
    else:
        import shap
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X)
        if isinstance(sv, list):
            sv = sv[1]
        if getattr(sv, "ndim", 0) == 3:
            sv = sv[:, :, 1]
        contrib = sv

    out = []
    for i in range(contrib.shape[0]):
        c = contrib[i]
        top = np.argsort(-c)[:top_k]
        items = []
        for j in top:
            if c[j] <= 0:
                continue
            items.append((feats[j], float(X[i, j]), float(c[j])))
        out.append(items)
    return out


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("⚙️ Cấu hình")

dataset_dir = st.sidebar.text_input(
    "Thư mục dataset (7 CSV format OULAD)",
    value=str(PROJECT_ROOT / "new_dataset" / "csv"),
)
profile_choice = st.sidebar.selectbox(
    "Bộ model đã train",
    ["UIT (artifacts_uit)", "OULAD (artifacts)"],
)
model_dir = (
    PROJECT_ROOT / "artifacts_uit" if profile_choice.startswith("UIT")
    else PROJECT_ROOT / "artifacts"
)
model_name = st.sidebar.selectbox("Mô hình", ["boosting", "logistic", "time_aware"])
week = st.sidebar.selectbox("Tuần dự đoán (cutoff)", list(C.CUTOFF_WEEKS), index=1)
top_k = st.sidebar.slider("Số lý do hiển thị mỗi cảnh báo", 1, 5, 3)
top_n = st.sidebar.slider("Số cảnh báo hiển thị (xếp theo risk giảm dần)", 10, 500, 50)

thresholds = load_thresholds(str(model_dir))
policy_label = st.sidebar.selectbox(
    "Chính sách ngưỡng",
    ["Xếp hạng (không ngưỡng)", "recall_floor", "precision_floor_050", "apw_budget_10"],
)

st.sidebar.markdown("---")
st.sidebar.caption(
    DISCLAIMER
)

# ---------------------------------------------------------------------------
# 1. Validate dataset
# ---------------------------------------------------------------------------
st.title("⚠️ Hệ thống Cảnh báo Sớm Sinh viên Có Nguy cơ")
st.caption(
    "Đầu ra là **tín hiệu hỗ trợ** cho giảng viên — xác suất rủi ro + lý do + "
    "hành động đề xuất. **Không** phải đánh giá năng lực, **không** dùng để "
    "xử phạt tự động. Quyết định can thiệp thuộc về con người (human-in-the-loop)."
)

if not Path(dataset_dir).is_dir():
    st.error(f"Thư mục không tồn tại: {dataset_dir}")
    st.stop()

audit_df = describe_source(dataset_dir)
bad = audit_df[audit_df["status"] != "OK"]
if not bad.empty:
    st.error("Dataset không hợp lệ — thiếu file hoặc thiếu cột bắt buộc:")
    st.dataframe(audit_df, hide_index=True)
    st.stop()

with st.expander("✅ Kiểm tra schema dataset (7 bảng)", expanded=False):
    st.dataframe(audit_df, hide_index=True)

# ---------------------------------------------------------------------------
# 2. Snapshot + inference
# ---------------------------------------------------------------------------
try:
    snap = snapshot_for(dataset_dir, week)
except Exception as e:  # hiển thị lỗi rõ ràng thay vì stacktrace khó hiểu
    st.error(f"Lỗi khi xây snapshot tuần {week}: {e}")
    st.stop()

try:
    bundle = load_bundle(str(model_dir), model_name, week)
except FileNotFoundError as e:
    st.error(str(e))
    st.stop()

model, calibrator, feats = bundle["model"], bundle["calibrator"], bundle["features"]

# Cảnh báo nếu model được train trên profile/dataset khác với dataset đang nạp:
# dùng nhầm model OULAD cho dữ liệu UIT (hoặc ngược lại) sẽ cho xác suất vô nghĩa.
model_profile = bundle.get("profile")
expected_profile = (
    "uit" if Path(dataset_dir).resolve().name == "csv"
    and "new_dataset" in str(Path(dataset_dir).resolve())
    else ("oulad" if Path(dataset_dir).resolve().name
          .startswith("open+university") else None)
)
if model_profile and expected_profile and model_profile != expected_profile:
    st.warning(
        f"⚠️ Model này được train trên profile **{model_profile}** nhưng dataset "
        f"đang nạp có vẻ thuộc profile **{expected_profile}**. Xác suất đầu ra có "
        f"thể không còn đúng nghĩa (calibration lệch). Hãy chọn lại bộ model phù hợp."
    )

missing_feats = [f for f in feats if f not in snap.columns]
if missing_feats:
    st.warning(
        f"Dataset thiếu {len(missing_feats)} feature mà model được train "
        f"(VD: {missing_feats[:5]}). Chúng sẽ được điền NaN và model tự xử lý "
        f"hướng missing — kết quả có thể kém chính xác hơn so với dữ liệu train."
    )

X = snap.reindex(columns=feats).to_numpy(dtype="float64")  # reindex tránh KeyError
p_cal = calibrator.predict_proba(X)[:, 1]
p_raw = model.predict_proba(X)[:, 1]

snap = snap.reset_index(drop=True)
snap["_risk"] = p_cal

# ---------------------------------------------------------------------------
# 3. Tổng quan
# ---------------------------------------------------------------------------
st.subheader(f"Tổng quan — tuần {week} (cutoff ngày {7 * week})")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Sinh viên trong cohort", f"{len(snap):,}")
c2.metric("Môn × học kỳ", snap.groupby(["code_module", "code_presentation"]).ngroups)
risk_mean = float(snap["_risk"].mean())
c3.metric("Risk trung bình (calibrated)", f"{risk_mean:.3f}")

if policy_label == "Xếp hạng (không ngưỡng)":
    n_alert = top_n
else:
    tau = thresholds.get(f"{model_name}_w{week}", {}).get(policy_label)
    if tau is None:
        st.warning("Không tìm thấy ngưỡng đã khóa cho model/tuần này — chuyển về xếp hạng.")
        n_alert = top_n
    else:
        n_alert = int((snap["_risk"] >= tau).sum())
        st.info(f"Ngưỡng τ đã khóa (từ validation): **{tau:.3f}** → {n_alert:,} cảnh báo")
c4.metric("Số cảnh báo", f"{n_alert:,}")

# Đánh giá nhanh nếu dataset CÓ nhãn (dữ liệu quá khứ đã biết kết quả)
if "final_result" in snap.columns:
    y = snap["final_result"].isin(C.RISK_LABELS).astype(int)
    if policy_label != "Xếp hạng (không ngưỡng)" and n_alert > 0:
        tau = thresholds.get(f"{model_name}_w{week}", {}).get(policy_label)
        yhat = (snap["_risk"] >= tau).astype(int)
        tp = int(((yhat == 1) & (y == 1)).sum())
        fp = int(((yhat == 1) & (y == 0)).sum())
        fn = int(((yhat == 0) & (y == 1)).sum())
        m1, m2, m3 = st.columns(3)
        m1.metric("Recall (ước lượng)", f"{tp / (tp + fn):.3f}" if tp + fn else "n/a")
        m2.metric("Precision (ước lượng)", f"{tp / (tp + fp):.3f}" if tp + fp else "n/a")
        m3.metric("APW / lớp 120 SV", f"{(yhat.mean() * 120):.1f}")

# ---------------------------------------------------------------------------
# 4. Danh sách cảnh báo
# ---------------------------------------------------------------------------
st.subheader("🚨 Danh sách cảnh báo ưu tiên")

# GIỮ NGUYÊN index gốc của snap: X được tính theo thứ tự dòng của snap, nên
# top.index chính là vị trí dòng trong X. reset_index ở đây sẽ làm SHAP lấy
# nhầm dòng của sinh viên khác (bug âm thầm nghiêm trọng).
top = snap.sort_values("_risk", ascending=False).head(n_alert)
reasons = shap_top_reasons(model, feats, X[top.index.to_numpy()], top_k)

rows = []
for i, (_, r) in enumerate(top.iterrows()):
    items = reasons[i]
    reason_txt = " + ".join(phrase(f, v, s) for f, v, s in items) or "tổng hợp nhiều yếu tố"
    risk_val = float(r["_risk"])
    rows.append({
        "id_student": int(r["id_student"]),
        "Môn": r["code_module"],
        "Học kỳ": r["code_presentation"],
        "Risk": ">0.99" if risk_val >= 1.0 else f"{risk_val:.2f}",
        "Lý do chính (SHAP)": reason_txt,
        "Hành động đề xuất": ACTIONS[0],
    })

alerts_df = pd.DataFrame(rows)
st.dataframe(alerts_df, hide_index=True, use_container_width=True, height=420)

# ---------------------------------------------------------------------------
# 5. Chi tiết một sinh viên
# ---------------------------------------------------------------------------
st.subheader("🔍 Chi tiết cảnh báo")
sid_options = top[["id_student", "code_module", "code_presentation"]].apply(
    lambda r: f"{int(r['id_student'])} — {r['code_module']}/{r['code_presentation']}",
    axis=1,
).tolist()
sel_label = st.selectbox("Chọn sinh viên để xem chi tiết", sid_options)
sel_row = top.iloc[sid_options.index(sel_label)]
sel_idx = int(top.index[sid_options.index(sel_label)])
sel_items = shap_top_reasons(model, feats, X[[sel_idx]], top_k=5)[0]

risk_v = float(sel_row["_risk"])
st.markdown(
    f"> **Tuần {week}, sinh viên {int(sel_row['id_student'])} "
    f"({sel_row['code_module']}/{sel_row['code_presentation']}) có "
    f"risk = {'>0.99' if risk_v >= 1.0 else f'{risk_v:.2f}'} "
    f"vì {' + '.join(phrase(f, v, s) for f, v, s in sel_items[:3])} "
    f"→ đề xuất giảng viên kiểm tra, không tự động xử phạt.**"
)

ev_df = pd.DataFrame(
    [{"feature": f, "value": None if np.isnan(v) else round(v, 3),
      "đóng góp SHAP": round(s, 4), "diễn giải": phrase(f, v, s)}
     for f, v, s in sel_items]
)
st.dataframe(ev_df, hide_index=True)

feat_view = snap.loc[[sel_idx],
    [c for c in ("cum_clicks", "cum_active_days", "gap_days_last_active",
                 "trend_slope", "n_late", "n_missed", "avg_score_weighted",
                 "completion_ratio") if c in snap.columns]
]
with st.expander("Giá trị feature thật của sinh viên này (spot-check)"):
    st.dataframe(feat_view, hide_index=True)

st.markdown("---")
st.caption(DISCLAIMER)
