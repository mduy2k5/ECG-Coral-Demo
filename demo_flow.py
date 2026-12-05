"""Single-patient preparation and fixed demo defaults, independent of the UI."""
import time

from pipeline import LIMB_LEADS, detect_record, peak_table

DEMO_SECONDS = (30, 60)
TRAIN_CONFIG = {"epochs": 3, "batch_size": 32, "device": "auto", "lr": .00001,
                "coral_weight": .05, "steps_per_epoch": 8, "source_per_patient": 64,
                "validation_per_patient": 32, "seed": 2026}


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


def checkpoint_for_patient(catalog, name):
    eligible = []
    for label, item in catalog["checkpoints"].items():
        split = item["metadata"]["split"]
        if name.lower() not in {r.lower() for r in split["train_records"] + split["val_records"]}:
            eligible.append(label)
    if not eligible:
        raise ValueError("Không có checkpoint giữ riêng bệnh nhân này khỏi dữ liệu nguồn.")
    return next((label for label in eligible if catalog["checkpoints"][label]["metadata"]["split"].get("test_record", "").lower() == name.lower()), eligible[0])
