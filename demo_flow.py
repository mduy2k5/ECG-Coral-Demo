"""Single-patient preparation and fixed demo defaults, independent of the UI."""
import time

from pipeline import LIMB_LEADS, detect_record, peak_table

DEMO_SECONDS = (30, 60)
TRAIN_CONFIG = {"epochs": 30, "batch_size": 32, "device": "auto", "lr": .0001,
                "coral_weight": .05, "steps_per_epoch": 64, "source_per_patient": 64,
                "validation_per_patient": 32, "seed": 2026, "split_seed": 42,
                "coral_warmup_epochs": 5, "coral_ramp_epochs": 10, "ema_alpha": .9,
                "scheduler_step": 5, "scheduler_gamma": .9}


def prepare_patient(record, progress=None):
    if record.duration > 60 + 1 / record.fs:
        raise ValueError("Demo chỉ dùng 30 giây hoặc 1 phút ECG. Hãy nạp lại đoạn ngắn hơn.")
    if "II" not in record.leads:
        raise ValueError("Bản ghi cần có đạo trình II để huấn luyện và dự đoán.")
    leads = [lead for lead in LIMB_LEADS if lead in record.leads]
    votes = min(3, len(leads))
    started = time.perf_counter()
    peaks = detect_record(record, leads, votes, progress=progress)
    return {"peaks": peaks, "leads": leads, "votes": votes,
            "elapsed": time.perf_counter() - started, "table": peak_table(peaks, record.fs)}
