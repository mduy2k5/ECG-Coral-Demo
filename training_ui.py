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
from prediction_chart import CLASS_COLORS, beat_regions, prediction_figure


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
        with st.container(key="chart_toolbar"):
            a, b = st.columns([3, 2], vertical_alignment="center")
        if regions:
            a.markdown('<div class="beat-legend">' + ''.join(
                f'<span><i style="background:{color}"></i>{label}</span>' for label, color in CLASS_COLORS.items()) + '</div>', unsafe_allow_html=True)
        else:
            a.caption("Đỉnh R đã sẵn sàng · Bấm Train và dự đoán để tô màu nhịp")
        with b.popover("Tùy chọn xem", width="stretch"):
            labels = st.checkbox("Hiện nhãn trên từng nhịp", value=True, key=f"labels_{key}")
            if regions:
                def jump():
                    index = st.session_state[f"beat_{key}"]
                    span = st.session_state.get(f"span_{key}", 10)
                    duration = len(waveform["signal"]) / waveform["fs"]
                    st.session_state[f"start_{key}"] = min(max(0., duration - span), max(0., regions[index]["sample"] / waveform["fs"] - span / 2))
                st.selectbox("Đi đến nhịp", list(range(len(regions))),
                             format_func=lambda i: f"Nhịp {regions[i]['beat']} · {regions[i]['prediction']} · {regions[i]['sample'] / waveform['fs']:.2f} s",
                             key=f"beat_{key}", on_change=jump)
        duration = len(waveform["signal"]) / waveform["fs"]
        with st.container(key="timeline_controls"):
            a, b = st.columns([1, 4], vertical_alignment="bottom")
            span = a.selectbox("Cửa sổ", [5, 10, 20, 30], index=1, format_func=lambda n: f"{n} giây", key=f"span_{key}")
            max_start = max(0., duration - span)
            start_key = f"start_{key}"
            if start_key not in st.session_state:
                st.session_state[start_key] = min(max_start, max(0., regions[0]["sample"] / waveform["fs"] - 1)) if regions else 0.
            st.session_state[start_key] = min(max_start, max(0., st.session_state[start_key]))
            start = b.slider("Di chuyển trên ECG", 0., float(max_start), step=.1, key=start_key, format="%.1f s") if max_start else 0.
        fig = prediction_figure(waveform["signal"], waveform["fs"], regions, float(start), span,
                                waveform["unit"], labels, full_context=True)
        if not regions:
            import plotly.graph_objects as go
            peaks = waveform["peaks"]
            fig.add_trace(go.Scatter(x=peaks / waveform["fs"], y=waveform["signal"][peaks], mode="markers",
                                    marker=dict(color="#087F8C", size=6), name="Đỉnh R",
                                    hovertemplate="Đỉnh R · %{x:.3f} s<extra></extra>"))
        st.plotly_chart(fig, width="stretch", key=f"ecg_{key}",
                        config={"displaylogo": False, "displayModeBar": False, "scrollZoom": False, "doubleClick": "reset"})
        st.caption("Giữ chuột và kéo ngang để xem ECG · Nhấp đúp để về cửa sổ đã chọn")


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
    if st.button("Train và dự đoán", type="primary", width=width, disabled=disabled or not ready or not enough):
        show_training_config(record, detection)
    if not enough:
        st.caption("Cần ít nhất 16 đỉnh R. Thử nạp 1 phút ECG.")
    elif not ready:
        st.caption("Máy chủ chưa cài thư viện train.")


@st.dialog("Cấu hình huấn luyện", width="large", position="center")
def show_training_config(record, detection):
    import os
    from demo_flow import TRAIN_CONFIG
    st.caption(f"{record.name} · {record.duration:g} giây ECG · {len(detection['peaks'])} đỉnh R")
    st.markdown("**Huấn luyện mới theo bệnh nhân đích**")
    st.caption("Khởi tạo ngẫu nhiên cho mỗi lượt. Học từ nguồn có nhãn, sau đó căn chỉnh CORAL với ECG đích không nhãn. Giữ mô hình tốt nhất trong RAM theo kiểm định nguồn để dự đoán; không lưu checkpoint.")
    a, b, c = st.columns(3)
    epochs = a.number_input("Số epoch", 1, 1000, TRAIN_CONFIG["epochs"], key="config_epochs",
                            help="Số vòng huấn luyện từ đầu. Phải lớn hơn số epoch học nguồn trước CORAL.")
    batch = b.selectbox("Batch size", [8, 16, 32, 64], index=2, key="config_batch",
                        help="Giảm nếu GPU thiếu bộ nhớ.")
    steps = c.number_input("Lô tối đa mỗi epoch", 1, 4096, TRAIN_CONFIG["steps_per_epoch"], key="config_steps",
                           help="Giới hạn số lần cập nhật trong mỗi epoch. Tăng giá trị này sẽ chạy lâu hơn.")
    with st.expander("Thiết lập nâng cao"):
        a, b, c = st.columns(3)
        device = a.selectbox("Thiết bị", ["auto", "cuda", "cpu"], key="config_device",
                             format_func=lambda x: {"auto": "Tự chọn GPU / CPU", "cuda": "GPU NVIDIA", "cpu": "CPU"}[x])
        lr = b.number_input("Learning rate", .000001, .01, TRAIN_CONFIG["lr"], step=.000001,
                             format="%.6f", key="config_lr")
        coral = c.number_input("Trọng số CORAL tối đa", .001, 1., TRAIN_CONFIG["coral_weight"], step=.005,
                                format="%.3f", key="config_coral")
        a, b = st.columns(2)
        source_cap = a.number_input("Nhịp train / bệnh nhân nguồn", 16, 512,
                                     TRAIN_CONFIG["source_per_patient"], step=16, key="config_source_cap")
        val_cap = b.number_input("Nhịp kiểm định / bệnh nhân nguồn", 16, 512,
                                  TRAIN_CONFIG["validation_per_patient"], step=16, key="config_val_cap")
        a, b = st.columns(2)
        warmup = a.number_input("Epoch học nguồn trước CORAL", 0, 999,
                                TRAIN_CONFIG["coral_warmup_epochs"], key="config_warmup")
        ramp = b.number_input("Epoch tăng dần CORAL", 0, 1000,
                              TRAIN_CONFIG["coral_ramp_epochs"], key="config_ramp")
        st.caption("BatchNorm học trên nguồn trong warm-up và khóa thống kê khi bật CORAL. Cache deploy có tối đa 64 nhịp mỗi bệnh nhân nguồn.")
    st.caption("Cấu hình khởi điểm để train từ đầu; cần tự kiểm tra thời gian và chất lượng. Thời lượng 30 giây / 1 phút là độ dài ECG đích.")
    st.caption(f"Tối đa {epochs * steps} lô cập nhật · Batch {batch} · Ưu tiên GPU khi chọn Tự động. Thời gian thực tế phụ thuộc máy và dữ liệu.")
    config = {**TRAIN_CONFIG, "epochs": int(epochs), "batch_size": int(batch), "steps_per_epoch": int(steps),
              "device": device, "lr": float(lr), "coral_weight": float(coral),
              "source_per_patient": int(source_cap), "validation_per_patient": int(val_cap),
              "coral_warmup_epochs": int(warmup), "coral_ramp_epochs": int(ramp),
              "target_files": st.session_state.get("patient_files", [])}
    if st.button("Bắt đầu train", type="primary", width="stretch", key="confirm_training"):
        try:
            current = st.session_state.get("training_run")
            if current and read_status(current)["state"] not in TERMINAL:
                st.warning("Lượt train hiện tại vẫn đang chạy.")
                return
            path = Path(os.environ.get("ECG_SOURCE_ARCHIVE", os.environ.get("ECG_P2_ARCHIVE", str(Path.home() / "Downloads" / "results.zip"))))
            catalog = catalog_cached(str(path), path.stat().st_mtime_ns)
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


@st.dialog("Chi tiết bản ghi", width="large")
def show_details(run_id=None):
    record, detection = st.session_state.get("record"), st.session_state.get("detection")
    report = cfg = None
    directory = run_dir(run_id) if run_id else None
    if directory:
        cfg = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if (directory / "result.json").exists():
            report = json.loads((directory / "result.json").read_text(encoding="utf-8"))
    summary, beats, training = st.tabs(["Tổng quan", "Bảng nhịp", "Huấn luyện"])
    with summary:
        if report:
            a, b, c = st.columns(3)
            a.metric("Nhịp được phân loại", report["target_beats"])
            b.metric("Epoch được chọn", report["best_epoch"])
            recovered = bool(report.get("recovery"))
            c.metric("Thời gian khôi phục" if recovered else "Thời gian xử lý", f"{report['elapsed_seconds']:.1f} s")
            if recovered:
                st.caption("Dự đoán được khôi phục từ checkpoint đã train; thời gian chỉ tính lần khôi phục.")
            counts = pd.Series([r["prediction"] for r in report["predictions"]]).value_counts().reindex(CLASS_COLORS, fill_value=0)
            st.dataframe(pd.DataFrame({"Nhóm nhịp": counts.index, "Số nhịp": counts.values}), hide_index=True, width="stretch")
            st.caption("Màu nền nằm giữa hai đỉnh R liên tiếp, chỉ để minh họa. Đoạn chưa có nhãn giữ màu xám.")
        elif detection:
            table = detection["table"]
            rr = table.rr_ms.dropna()
            a, b = st.columns(2)
            a.metric("Đỉnh R", len(detection["peaks"]))
            b.metric("Nhịp tim từ RR trung vị", f"{60000 / rr.median():.1f} bpm" if len(rr) else "—")
            st.caption(f"Phát hiện R trong {detection['elapsed']:.2f} s · {len(detection['leads'])} đạo trình · {detection['votes']} phiếu đồng thuận")
        st.caption("Không có nhãn tham chiếu nên không tính Accuracy/F1 trên bệnh nhân tải lên. Xác suất softmax chưa được hiệu chỉnh.")
    with beats:
        if report:
            frame = pd.DataFrame(report["predictions"])
            st.dataframe(frame, hide_index=True, width="stretch", column_config={"beat": "Nhịp", "sample": "Mẫu", "time_s": "Thời gian (s)", "prediction": "Nhóm nhịp", "probability": "Xác suất"})
            st.download_button("Tải dự đoán CSV", frame.to_csv(index=False).encode("utf-8-sig"), file_name=f"{report['target_record']}_predictions.csv", mime="text/csv")
        elif detection:
            st.dataframe(detection["table"], hide_index=True, width="stretch")
        else:
            st.info("Chưa có dữ liệu nhịp.")
    with training:
        if report:
            st.write(f"Macro F1 trên kiểm định nguồn tại mô hình được chọn: {report['best_source_f1']:.2f}%.")
            st.caption("Khởi tạo ngẫu nhiên, huấn luyện nguồn có nhãn + CORAL đích không nhãn." if report.get("initialization") == "random" else "Kết quả giao thức cũ; cần tạo lượt mới để train từ đầu.")
            st.caption("Đây là điểm trên tập con bệnh nhân nguồn, không phải điểm đánh giá bệnh nhân vừa tải lên.")
            st.dataframe(pd.DataFrame(report["history"]), hide_index=True, width="stretch")
            st.json(report["config"])
            st.download_button("Tải báo cáo JSON", json.dumps(report, ensure_ascii=False, indent=2), file_name=f"{report['target_record']}_adaptation.json", mime="application/json")

        else:
            st.caption("Nạp ECG và bấm Train và dự đoán. Dữ liệu đích không dùng nhãn; mô hình tốt nhất được giữ trong RAM theo kiểm định nguồn.")
            if directory and (directory / "worker.log").exists():
                st.code((directory / "worker.log").read_text(encoding="utf-8", errors="replace")[-6000:])
