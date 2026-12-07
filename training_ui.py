"""Streamlit controls for the separate CORAL training worker."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from training_jobs import (source_catalog, start_job, read_status, run_dir, cancel_job, TERMINAL,
                           save_waveform, signal_fingerprint)
from prediction_chart import CLASS_COLORS, CLASS_DESCRIPTIONS, beat_regions, class_distribution, prediction_figure
from ecg_timeline import synced_timeline


@st.cache_data(show_spinner=False, max_entries=4)
def catalog_cached(path: str, modified_ns: int) -> dict:
    return source_catalog(path)


@st.cache_data(show_spinner=False, max_entries=3)
def waveform_cached(path: str, modified_ns: int) -> dict:
    with np.load(path, allow_pickle=False) as data:
        return {"signal": data["signal"], "fs": float(data["fs"]), "unit": str(data["unit"]),
                "peaks": data["peaks"], "record": str(data["record"]), "sha256": str(data["sha256"])}


def waveform_for_result(directory, cfg, report):
    path = directory / "waveform.npz"
    if not path.exists():
        # Older runs did not persist a display waveform. Use only the matching live session.
        record = st.session_state.get("record")
        detection = st.session_state.get("detection")
        if record is None or detection is None or record.name != report["target_record"]:
            return None
        if record.fs != cfg.get("target_fs") or abs(record.duration - cfg["target_duration_seconds"]) > .001:
            return None
        lead = next((i for i, n in enumerate(record.leads) if n.strip().upper() == "II"), None)
        if lead is None:
            return None
        digest = signal_fingerprint(record.signal[:, lead], record.fs)
        if cfg.get("target_signal_sha256") and cfg["target_signal_sha256"] != digest:
            return None
        try:
            beat_regions(report["predictions"], record.fs, len(record.signal), detection["peaks"])
        except ValueError:
            return None
        save_waveform(directory, record, detection["peaks"])
    waveform = waveform_cached(str(path), path.stat().st_mtime_ns)
    if waveform["record"] != report["target_record"]:
        return None
    if cfg.get("target_signal_sha256") and waveform["sha256"] != cfg["target_signal_sha256"]:
        return None
    return waveform


@st.fragment
def render_prediction_timeline(directory, cfg, report):
    waveform = waveform_for_result(directory, cfg, report)
    if waveform is None:
        st.info("Lượt cũ chưa lưu tín hiệu. Nạp lại đúng bản ghi để xem ECG.")
        return
    try:
        regions = beat_regions(report["predictions"], waveform["fs"], len(waveform["signal"]), waveform["peaks"])
    except ValueError as exc:
        st.error(f"Không thể ghép nhãn với ECG: {exc}")
        return
    timeline(waveform, directory.name, regions)


@st.fragment
def render_live_timeline(record, detection):
    lead = record.leads.index("II")
    waveform = {"signal": record.signal[:, lead], "fs": record.fs, "unit": record.units[lead],
                "peaks": detection["peaks"]}
    timeline(waveform, f"live_{record.name}_{len(record.signal)}", [])


def timeline(waveform, key, regions):
    with st.container(key="ecg_canvas", border=True):
        a, b, c = st.columns([2.8, .8, 1.05], vertical_alignment="center")
        if regions:
            a.markdown('<div class="beat-legend">' + ''.join(
                f'<span class="legend-item" tabindex="0" aria-describedby="legend-{label}">'
                f'<i style="background:{color}"></i>{label}'
                f'<span class="legend-tooltip" role="tooltip" id="legend-{label}">'
                f'<b>Nhóm {label}</b>{CLASS_DESCRIPTIONS[label]}</span></span>'
                for label, color in CLASS_COLORS.items()) + '</div>', unsafe_allow_html=True)
        else:
            a.markdown('<div class="beat-legend"><span><i style="background:#087f8c"></i>Đỉnh R</span>'
                       '<small>Chưa gán nhãn nhóm nhịp</small></div>', unsafe_allow_html=True)
        span = b.selectbox("Cửa sổ", [5, 10, 20, 30], index=1,
                           format_func=lambda n: f"{n} giây", key=f"span_{key}",
                           label_visibility="collapsed")
        duration = len(waveform["signal"]) / waveform["fs"]
        max_start = max(0., duration - span)
        start_key = f"start_{key}"
        if start_key not in st.session_state:
            st.session_state[start_key] = 0.
        st.session_state[start_key] = min(max_start, max(0., st.session_state[start_key]))
        with c.popover("Tùy chọn", icon=":material/tune:", width="stretch"):
            labels = st.checkbox("Hiện nhãn trên nhịp", value=True, key=f"labels_{key}")
            if regions:
                def jump():
                    index = st.session_state[f"beat_{key}"]
                    st.session_state[start_key] = min(max_start, max(0.,
                        regions[index]["sample"] / waveform["fs"] - span / 2))
                    command_key = f"timeline_command_{key}"
                    st.session_state[command_key] = st.session_state.get(command_key, 0) + 1
                st.selectbox("Đi đến nhịp", list(range(len(regions))),
                             format_func=lambda i: f"Nhịp {regions[i]['beat']} · {regions[i]['prediction']} · "
                                                   f"{regions[i]['sample'] / waveform['fs']:.2f} s",
                             key=f"beat_{key}", on_change=jump)
            st.caption("Màu nền ngăn cách vùng hiển thị quanh đỉnh R; không phải cửa sổ đầu vào mô hình.")
        start = st.session_state[start_key]
        fig = prediction_figure(waveform["signal"], waveform["fs"], regions, float(start), span,
                                waveform["unit"], labels, full_context=True)
        if not regions:
            import plotly.graph_objects as go
            peaks = waveform["peaks"]
            fig.add_trace(go.Scatter(x=peaks / waveform["fs"], y=waveform["signal"][peaks],
                                    mode="markers", marker=dict(color="#087f8c", size=6),
                                    name="Đỉnh R", hovertemplate="Đỉnh R · %{x:.3f} s<extra></extra>"))
        synced_timeline(fig, duration, span, key=key, start_key=start_key)
        st.caption("Kéo ngang để xem tín hiệu · Nhấp đúp để trở về cửa sổ đã chọn")


@st.fragment(run_every=2)
def poll_training(run_id):
    status = read_status(run_id)
    if status["state"] in TERMINAL:
        # Rebuild the app once; completed charts are outside this polling fragment.
        st.rerun(scope="app")
    st.progress(float(status.get("progress", 0)), text=status["message"])
    st.caption(f"Đã chạy {status.get('elapsed_seconds', 0):.0f} giây")
    if st.button("Dừng train", key="cancel_train"):
        cancel_job(run_id)
        st.caption("Đã gửi yêu cầu dừng sau lô hiện tại.")


def render_run(run_id):
    directory = run_dir(run_id)
    cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    status = read_status(run_id)
    if status["state"] == "completed":
        report = json.loads((directory / "result.json").read_text(encoding="utf-8"))
        st.caption(f"Đã dự đoán {report['target_beats']} nhịp · Kết quả sau thích nghi CORAL")
        render_prediction_timeline(directory, cfg, report)
    else:
        if status["state"] not in TERMINAL:
            poll_training(run_id)
        else:
            st.error(status["message"]) if status["state"] == "failed" else st.info("Lượt train đã dừng.")
        record, detection = st.session_state.get("record"), st.session_state.get("detection")
        if record is not None and detection is not None:
            render_live_timeline(record, detection)


def render_training_button(record, detection, disabled=False, width="stretch"):
    ready = all(importlib.util.find_spec(name) is not None for name in ("torch", "pywt", "filelock"))
    enough = detection is not None and len(detection["peaks"]) >= 16
    label = "Chạy lại" if st.session_state.get("view_stage") == "result" else "Huấn luyện & dự đoán"
    if st.button(label, icon=":material/play_arrow:", type="primary", width=width,
                 disabled=disabled or not ready or not enough):
        show_training_config(record, detection)
    if not enough:
        st.caption("Cần ít nhất 16 đỉnh R. Thử nạp 1 phút ECG.")
    elif not ready:
        st.caption("Máy chủ chưa cài thư viện train.")


@st.dialog("Cấu hình xử lý ECG", width="large", position="center")
def show_training_config(record, detection):
    from demo_flow import TRAIN_CONFIG
    defaults = {**TRAIN_CONFIG, "rr_enabled": True, "coral_enabled": True}
    st.caption(f"{record.name} · {record.duration:g} giây · {len(detection['peaks'])} đỉnh R")
    a, b, c = st.columns(3)
    epochs = a.number_input("Số epoch", 1, 1000, defaults["epochs"], key="config_epochs")
    batch = b.selectbox("Batch size", [8, 16, 32, 64], index=2, key="config_batch")
    steps = c.number_input("Lô tối đa / epoch", 1, 4096, defaults["steps_per_epoch"], key="config_steps")
    with st.expander("Tham số nâng cao"):
        a, b, c = st.columns(3)
        device = a.selectbox("Thiết bị", ["auto", "cuda", "cpu"],
                             format_func=lambda s: {"auto": "Tự động", "cuda": "GPU NVIDIA", "cpu": "CPU"}[s],
                             key="config_device")
        lr = b.number_input("Learning rate", .000001, .01, defaults["lr"], step=.000001,
                            format="%.6f", key="config_lr")
        coral = c.number_input("Trọng số CORAL tối đa", 0., 1., defaults["coral_weight"],
                               step=.005, format="%.3f", key="config_coral", disabled=not defaults["coral_enabled"])
        a, b = st.columns(2)
        source = a.number_input("Nhịp train / người nguồn", 16, 512, 64, step=16, key="config_source_cap")
        val = b.number_input("Nhịp kiểm định / người nguồn", 16, 512, 32, step=16, key="config_val_cap")
        a, b = st.columns(2)
        warmup = a.number_input("Epoch học nguồn trước CORAL", 0, 999, 5,
                                key="config_warmup", disabled=not defaults["coral_enabled"])
        ramp = b.number_input("Epoch tăng dần CORAL", 0, 1000, 10,
                              key="config_ramp", disabled=not defaults["coral_enabled"])
    st.markdown(f'<div class="run-summary"><span>RR chuẩn hóa <b>{"Bật" if defaults["rr_enabled"] else "Tắt"}</b></span>'
                f'<span>Deep CORAL <b>{"Bật" if defaults["coral_enabled"] else "Tắt"}</b></span>'
                f'<span>Tối đa <b>{epochs * steps:,} lô</b></span></div>', unsafe_allow_html=True)
    st.caption("Huấn luyện mô hình mới: học nguồn có nhãn, sau đó CORAL với ECG đích không nhãn. Trọng số chỉ giữ trong RAM.")
    if st.button("Bắt đầu", type="primary", icon=":material/play_arrow:", width="stretch"):
        config = {**defaults, "epochs": int(epochs), "batch_size": int(batch),
                  "steps_per_epoch": int(steps), "device": device, "lr": float(lr),
                  "coral_weight": float(coral) if defaults["coral_enabled"] else 0.,
                  "source_per_patient": int(source), "validation_per_patient": int(val),
                  "coral_warmup_epochs": int(warmup), "coral_ramp_epochs": int(ramp)}
        try:
            import os
            current = st.session_state.get("training_run")
            if current and read_status(current)["state"] not in TERMINAL:
                st.warning("Lượt train hiện tại vẫn đang chạy.")
                return
            path = Path(os.environ.get("ECG_SOURCE_ARCHIVE", os.environ.get("ECG_P2_ARCHIVE", str(Path.home() / "Downloads" / "results.zip"))))
            catalog = catalog_cached(str(path), path.stat().st_mtime_ns)
            config["target_files"] = st.session_state.get("patient_files", [])
            run_id = start_job(record, detection, catalog, config)
            st.session_state.training_run = run_id
            st.query_params["run"] = run_id
            st.rerun(scope="app")
        except (OSError, ValueError) as exc:
            st.error(f"Không thể bắt đầu train: {exc}")



def open_saved_run(run_id):
    directory = run_dir(run_id)
    cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    if not (directory / "status.json").exists() or not cfg.get("target_record"):
        raise ValueError("Lượt chạy không hợp lệ.")
    st.session_state.training_run = run_id
    st.session_state.pop("record", None)
    st.session_state.pop("detection", None)
    st.session_state.pop("patient_files", None)
    st.query_params["run"] = run_id


def restore_record(run_id, cfg, report=None):
    """Restore display ECG from the same run; never generate a substitute signal."""
    from pipeline import ECGRecord, peak_table
    waveform = waveform_for_result(run_dir(run_id), cfg, report or {"target_record": cfg["target_record"], "predictions": []})
    if waveform is None:
        return
    if signal_fingerprint(waveform["signal"], waveform["fs"]) != waveform["sha256"]:
        raise ValueError("Tín hiệu lưu không khớp checksum của lượt train.")
    values = np.asarray(waveform["signal"], dtype=np.float32)
    st.session_state.record = ECGRecord(waveform["record"], values[:, None], waveform["fs"], ["II"], [waveform["unit"]], len(values))
    st.session_state.detection = {"peaks": waveform["peaks"], "table": peak_table(waveform["peaks"], waveform["fs"]),
                                  "leads": cfg.get("r_detector_leads", ["II"]), "votes": cfg.get("r_detector_votes", 1)}
    st.session_state.patient_files = cfg.get("target_files", [])


@st.dialog("Chi tiết kết quả", width="large", position="center")
def show_details(run_id=None):
    record, detection = st.session_state.get("record"), st.session_state.get("detection")
    directory = run_dir(run_id) if run_id else None
    report = None
    if directory and (directory / "result.json").exists():
        report = json.loads((directory / "result.json").read_text(encoding="utf-8"))
    if record is None or detection is None:
        st.info("Nạp lại bản ghi để xem tín hiệu và các nhịp.")
        return
    st.caption(f"{record.name} · {record.duration:g} giây ECG · Đạo trình II")
    summary, beats, training = st.tabs(["Tổng quan", "Danh sách nhịp", "Lượt chạy"])
    with summary:
        a, b, c = st.columns(3)
        a.metric("Nhịp được phân loại" if report else "Đỉnh R", report["target_beats"] if report else len(detection["peaks"]))
        b.metric("Epoch được chọn" if report else "Thời lượng", report["best_epoch"] if report else f"{record.duration:g} giây")
        c.metric("Thời gian xử lý" if report else "Đạo trình", f"{report['elapsed_seconds']:.1f} s" if report else "II")
        if report:
            distribution = pd.DataFrame(class_distribution(report["predictions"])).rename(columns={"label": "Nhóm nhịp", "count": "Số nhịp", "percentage": "Tỷ lệ (%)"})
            st.dataframe(distribution, hide_index=True, width="stretch")
        st.caption("Phân bố nhãn và xác suất softmax không phải độ chính xác đã xác nhận trên bệnh nhân tải lên.")
    with beats:
        if report:
            frame = pd.DataFrame(report["predictions"])[["beat", "time_s", "prediction", "probability", "sample"]].rename(columns={"beat": "Nhịp", "sample": "Vị trí mẫu", "time_s": "Thời gian (s)", "prediction": "Nhóm nhịp", "probability": "Xác suất softmax"})
        else:
            frame = detection["table"].rename(columns={"beat": "Nhịp", "r_sample": "Vị trí mẫu", "sample": "Vị trí mẫu", "time_s": "Thời gian (s)", "rr_ms": "RR (ms)", "bpm": "Nhịp/phút"})
        st.dataframe(frame, hide_index=True, width="stretch")
        st.download_button("Tải bảng nhịp CSV", frame.to_csv(index=False).encode("utf-8-sig"), file_name=f"{record.name}_beats.csv", mime="text/csv", icon=":material/download:")
    with training:
        if report:
            st.write(f"Macro F1 trên kiểm định nguồn: {report['best_source_f1']:.2f}% tại mô hình được chọn.")
            st.caption("Điểm trên kiểm định nguồn không phải điểm đánh giá bệnh nhân tải lên. Mỗi lượt khởi tạo mới và giữ trọng số trong RAM.")
            st.dataframe(pd.DataFrame(report["history"]), hide_index=True, width="stretch")
            with st.expander("Toàn bộ cấu hình"):
                st.json(report["config"])
            st.download_button("Tải báo cáo JSON", json.dumps(report, ensure_ascii=False, indent=2), file_name=f"{record.name}_report.json", mime="application/json", icon=":material/download:")
        else:
            st.caption("Chưa có kết quả hoàn tất trên bản ghi này.")
            if directory and (directory / "worker.log").exists():
                st.code((directory / "worker.log").read_text(encoding="utf-8", errors="replace")[-6000:])
