"""ECG timeline with disjoint, class-colored display regions around R peaks."""
from __future__ import annotations

from collections import Counter
import numpy as np
import plotly.graph_objects as go

CLASS_COLORS = {"N": "#059669", "S": "#2563EB", "V": "#DC2626", "F": "#9333EA", "Q": "#D97706"}
CLASS_NAMES = {"N": "Nhóm N", "S": "Nhóm S", "V": "Nhóm V", "F": "Nhóm F", "Q": "Nhóm Q"}
CLASS_DESCRIPTIONS = {
    "N": "Nhịp bình thường và một số dạng rối loạn dẫn truyền.",
    "S": "Nhóm nhịp trên thất.",
    "V": "Nhóm nhịp thất.",
    "F": "Nhịp dung hợp giữa nhịp thất và nhịp bình thường.",
    "Q": "Nhịp tạo nhịp hoặc không phân loại được, theo ánh xạ của đề tài.",
}


def class_distribution(predictions):
    """Count displayed labels; percentages describe the record, not accuracy."""
    counts = Counter(row["prediction"] for row in predictions)
    total = len(predictions)
    return [{"label": label, "count": counts[label],
             "percentage": counts[label] / total * 100 if total else 0.0}
            for label in CLASS_COLORS]


def beat_regions(predictions: list[dict], fs: float, sample_count: int,
                 detected_peaks=None) -> list[dict]:
    """Use midpoints between detected R peaks; do not color omitted edge beats."""
    if fs <= 0 or sample_count <= 0:
        raise ValueError("Tần số lấy mẫu và độ dài tín hiệu phải dương.")
    rows = sorted(predictions, key=lambda r: r["sample"])
    if not rows:
        return []
    samples = np.array([r["sample"] for r in rows], dtype=int)
    if np.any(np.diff(samples) <= 0) or samples[0] < 0 or samples[-1] >= sample_count:
        raise ValueError("Vị trí nhịp phải tăng nghiêm ngặt và nằm trong tín hiệu.")
    peaks = np.unique(np.asarray(detected_peaks if detected_peaks is not None else samples, dtype=int))
    if not len(peaks) or peaks[0] < 0 or peaks[-1] >= sample_count:
        raise ValueError("Vị trí đỉnh R không hợp lệ.")
    fallback = float(np.median(np.diff(peaks))) if len(peaks) > 1 else .8 * fs
    regions = []
    assigned = set()
    for row in rows:
        if row["prediction"] not in CLASS_COLORS:
            raise ValueError("Nhãn dự đoán cần thuộc N/S/V/F/Q.")
        sample = int(row["sample"])
        pos = int(np.searchsorted(peaks, sample))
        candidates = [i for i in [pos - 1, pos] if 0 <= i < len(peaks)]
        index = min(candidates, key=lambda i: abs(int(peaks[i]) - sample))
        # Resampling to 1000 Hz and back can shift a sample by one index.
        if abs(int(peaks[index]) - sample) > 2:
            raise ValueError("Dự đoán và đỉnh R không cùng bản ghi.")
        if index in assigned:
            raise ValueError("Có nhiều dự đoán cho cùng một đỉnh R.")
        assigned.add(index)
        left = (peaks[index - 1] + peaks[index]) / 2 if index else peaks[index] - fallback / 2
        right = (peaks[index] + peaks[index + 1]) / 2 if index + 1 < len(peaks) else peaks[index] + fallback / 2
        regions.append({**row, "left_s": max(0.0, float(left / fs)),
                         "right_s": min(sample_count / fs, float(right / fs))})
    return regions


def overview_indices(signal, max_points=160000):
    """Bound plot size while retaining each bucket's extrema, including narrow QRS."""
    if len(signal) <= max_points:
        return np.arange(len(signal))
    width = int(np.ceil(len(signal) / (max_points // 2)))
    count = len(signal) // width
    buckets = signal[:count * width].reshape(count, width)
    offsets = np.arange(count) * width
    indices = np.concatenate((offsets + buckets.argmin(axis=1), offsets + buckets.argmax(axis=1),
                              np.arange(count * width, len(signal)), [0, len(signal) - 1]))
    return np.unique(indices)


def prediction_figure(signal, fs: float, regions: list[dict], start_s: float, span_s: float,
                      unit: str = "mV", show_labels: bool = True, full_context: bool = False) -> go.Figure:
    signal = np.asarray(signal)
    end_s = min(len(signal) / fs, start_s + span_s)
    start, end = max(0, int(start_s * fs)), min(len(signal), int(end_s * fs))
    if start >= end:
        raise ValueError("Cửa sổ hiển thị không có tín hiệu.")
    if full_context:
        # Keep the complete record available for client-side panning. Retain exact
        # R samples and region boundaries alongside the extrema overview.
        start, end = 0, len(signal)
        anchors = [int(r["sample"]) for r in regions]
        anchors += [int(t * fs) for r in regions for t in (r["left_s"], r["right_s"])]
        indices = np.unique(np.concatenate((overview_indices(signal), np.clip(np.asarray(anchors, dtype=int), 0, end - 1))))
    else:
        indices = np.arange(start, end, max(1, (end - start) // 16000))
    fig = go.Figure(go.Scattergl(x=indices / fs, y=signal[indices], mode="lines",
                                name="ECG II / chưa phân loại", line=dict(color="#78899F", width=1.4),
                                hovertemplate="%{x:.3f} s · %{y:.3f} " + unit + "<extra>ECG II</extra>"))
    visible = regions if full_context else [r for r in regions if r["right_s"] > start_s and r["left_s"] < end_s]
    shapes = []
    for row in visible:
        shapes.append(dict(type="rect", xref="x", yref="paper", x0=row["left_s"] if full_context else max(start_s, row["left_s"]),
                           x1=row["right_s"] if full_context else min(end_s, row["right_s"]), y0=0, y1=1,
                           fillcolor=CLASS_COLORS[row["prediction"]], opacity=.13, line_width=0, layer="below"))
    for label, color in CLASS_COLORS.items():
        class_rows = [r for r in visible if r["prediction"] == label]
        xs, ys = [], []
        for row in class_rows:
            a, b = max(start, int(np.floor(row["left_s"] * fs))), min(end, int(np.ceil(row["right_s"] * fs)) + 1)
            ii = indices[np.searchsorted(indices, a):np.searchsorted(indices, b)] if full_context else np.arange(a, b, max(1, (b - a) // 2000))
            xs.extend((ii / fs).tolist() + [None])
            ys.extend(signal[ii].tolist() + [None])
        if xs:
            fig.add_trace(go.Scattergl(x=xs, y=ys, mode="lines", showlegend=False,
                                       line=dict(color=color, width=1.8), hoverinfo="skip"))
        markers = [r for r in class_rows if start <= r["sample"] < end]
        fig.add_trace(go.Scatter(x=[r["sample"] / fs for r in markers],
                                 y=[float(signal[r["sample"]]) for r in markers],
                                 mode="markers+text" if show_labels else "markers",
                                 text=[label] * len(markers), textposition="top center",
                                 textfont=dict(color=color, size=14, family="Segoe UI Semibold, Arial, sans-serif"), name=label,
                                 marker=dict(color=color, size=9, line=dict(color="white", width=1.5)),
                                 customdata=[[r["beat"], r["prediction"], r.get("probability", 0)] for r in markers],
                                 hovertemplate="Nhịp %{customdata[0]} · Nhóm %{customdata[1]}<br>Thời điểm: %{x:.3f} s<br>"
                                               + "Xác suất softmax"
                                               + ": %{customdata[2]:.1%}<extra></extra>"))
    low, high = float(signal[start:end].min()), float(signal[start:end].max())
    amplitude = max(high - low, .1)
    fig.update_layout(shapes=shapes, height=340, margin=dict(l=58,r=14,t=28,b=42),
                      paper_bgcolor="white", plot_bgcolor="white", hovermode="closest",
                      dragmode="pan",
                      showlegend=False,
                      legend=dict(orientation="h", y=1.18, x=0, title_text="Nhóm nhịp"),
                      font=dict(family="Segoe UI, Arial, sans-serif", color="#52647D", size=13),
                      hoverlabel=dict(bgcolor="white", font_size=13, bordercolor="#D5DFEB"),
                      xaxis=dict(title=dict(text="Thời gian (s)", font_size=13, standoff=10),
                                 range=[start_s,end_s], gridcolor="#E7EDF5", zeroline=False,
                                 tickfont_size=12, tickformat=".1f", dtick=1 if span_s <= 10 else 2 if span_s <= 20 else 5,
                                 minallowed=0, maxallowed=len(signal) / fs),
                      yaxis=dict(title=dict(text=f"ECG II ({unit})", font_size=13, standoff=10),
                                 tickfont_size=12, tickformat=".1f", gridcolor="#E7EDF5", zeroline=False,
                                 range=[low - amplitude * .08, high + amplitude * .22], fixedrange=True),
                      uirevision=f"{start_s}:{span_s}")
    return fig
