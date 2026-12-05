"""A compact, single-patient ECG demonstration."""
from html import escape
from pathlib import Path
import json

import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="ECG Studio", page_icon=":material/monitor_heart:", layout="wide")
st.markdown(f"<style>{(ROOT / 'ui.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
st.markdown('<div class="demo-header"><span class="demo-logo">∿</span><span>ECG Studio</span><small>Demo phân loại nhịp tim</small></div>', unsafe_allow_html=True)

# Core code is installed only on the trusted host from the private repository.
import importlib.util
if importlib.util.find_spec("ecg_coral_core") is None:
    st.info("Dịch vụ xử lý ECG chưa sẵn sàng. Vui lòng thử lại sau.")
    st.stop()

from demo_flow import DEMO_SECONDS, prepare_patient
from pipeline import load_uploads
from training_jobs import TERMINAL, read_status, run_dir
from training_ui import (open_saved_run, render_training_button,
                         render_run, render_live_timeline, show_details)

# Existing result links still open directly, with no separate detection/train page.
requested = st.query_params.get("run")
if requested and not st.session_state.get("training_run"):
    try:
        open_saved_run(requested)
    except (ValueError, OSError, KeyError, json.JSONDecodeError):
        st.warning("Không tìm thấy lượt chạy này. Bạn có thể nạp một bản ghi mới.")
        st.query_params.pop("run", None)

current = st.session_state.get("training_run")
busy = bool(current and read_status(current)["state"] not in TERMINAL)
record = st.session_state.get("record")
detection = st.session_state.get("detection")
has_patient = record is not None or current is not None


def accept_patient(loaded, files):
    bar = st.progress(0.0, text="Đang tự động phát hiện đỉnh R…")
    try:
        found = prepare_patient(loaded, progress=lambda n: bar.progress(n, text="Đang tự động phát hiện đỉnh R…"))
    finally:
        bar.empty()
    st.session_state.record = loaded
    st.session_state.detection = found
    st.session_state.patient_files = sorted(files, key=lambda name: (not name.lower().endswith(".hea"), name))
    st.session_state.pop("training_run", None)
    st.query_params.pop("run", None)
    st.session_state.patient_notice = f"Đã nạp {loaded.name} · {loaded.duration:g} giây · Đã phát hiện {len(found['peaks'])} đỉnh R."


def patient_inputs():
    with st.form("patient_upload", border=False):
        with st.container(key="upload_controls"):
            a, b, c = st.columns([3, 1, 1], vertical_alignment="bottom")
            uploads = a.file_uploader("Tệp bệnh nhân (.hea + .dat)", type=["hea", "dat"],
                                      accept_multiple_files=True, max_upload_size=600, disabled=busy,
                                      help="Chọn một file .hea và các file .dat được khai báo trong file đó.")
            seconds = b.selectbox("Thời lượng ECG", DEMO_SECONDS, index=1,
                                  format_func=lambda s: "30 giây" if s == 30 else "1 phút",
                                  disabled=busy, key="demo_seconds_dropdown")
            submitted = c.form_submit_button("Nạp dữ liệu", type="primary", width="stretch", disabled=busy)
    if submitted:
        try:
            if not uploads:
                raise ValueError("Chọn file .hea và .dat của một bệnh nhân trước khi nạp.")
            if len({f.name for f in uploads}) != len(uploads):
                raise ValueError("Có tên tệp trùng nhau. Chỉ chọn một bệnh nhân.")
            with st.spinner("Đang đọc ECG…"):
                loaded = load_uploads({f.name: f.getvalue() for f in uploads}, seconds)
            accept_patient(loaded, [f.name for f in uploads])
            st.rerun()
        except (ValueError, OSError) as exc:
            st.error(str(exc))


cfg = json.loads((run_dir(current) / "config.json").read_text(encoding="utf-8")) if current else None
files = (cfg.get("target_files") or [f"{cfg['target_record']}.hea"]) if cfg else st.session_state.get("patient_files", [])
with st.container(key="upload_panel", border=True):
    if files:
        names = escape(" · ".join(files))
        st.markdown(f'<div class="active-file"><span>Tệp đang dùng</span><strong title="{names}">{names}</strong></div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="active-file"><span>Chọn tệp của một bệnh nhân</span></div>', unsafe_allow_html=True)
    patient_inputs()

if not has_patient:
    st.markdown('<div class="demo-empty">Tín hiệu ECG sẽ xuất hiện ở đây sau khi nạp.<br><small>Đỉnh R được phát hiện tự động. Sau đó bấm Train và dự đoán.</small></div>', unsafe_allow_html=True)
    st.stop()

notice = st.session_state.pop("patient_notice", None)
if notice:
    st.toast(notice)

if current:
    name, duration = cfg["target_record"], cfg["target_duration_seconds"]
else:
    name, duration = record.name, record.duration

with st.container(key="patient_toolbar"):
    st.markdown(f'<div class="patient-title"><strong>{escape(name)}</strong><span>{duration:g} giây ECG · Đạo trình II</span></div>', unsafe_allow_html=True)

if current:
    render_run(current)
else:
    render_live_timeline(record, detection)

with st.container(horizontal=True, horizontal_alignment="right", key="details_actions"):
    if st.button("Xem chi tiết", type="primary", disabled=busy):
        show_details(current)
    if record is not None:
        render_training_button(record, detection, disabled=busy, width="content")
