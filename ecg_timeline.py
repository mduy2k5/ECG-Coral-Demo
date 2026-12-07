"""ECG chart and time slider sharing one client-side viewport."""
from pathlib import Path
import json
import math

import streamlit as st
import streamlit.components.v1 as components

_TIMELINE = components.declare_component(
    "ecg_timeline", path=str(Path(__file__).parent / "ecg_timeline_component")
)


def clamp_start(value, duration, span):
    """Keep a fixed-width viewport inside the record."""
    if not math.isfinite(float(value)):
        return 0.0
    return min(max(0.0, float(duration) - float(span)), max(0.0, float(value)))


def synced_timeline(fig, duration, span, *, key, start_key):
    component_key = f"timeline_{key}"
    command_key = f"timeline_command_{key}"
    command = st.session_state.setdefault(command_key, 0)
    start = clamp_start(st.session_state[start_key], duration, span)
    def update_position():
        event = st.session_state.get(component_key)
        if not isinstance(event, dict):
            return
        value = event.get("start")
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            st.session_state[start_key] = clamp_start(value, duration, span)

    return _TIMELINE(
        figure=json.loads(fig.to_json()),
        duration=float(duration),
        span=float(span),
        start=float(start),
        command=command,
        key=component_key,
        default=None,
        on_change=update_position,
        tab_index=0,
    )
