"""Adapter to the separately installed private processing package."""
from ecg_coral_core.training_jobs import (
    archive_catalog, start_job, read_status, run_dir, cancel_job, TERMINAL, save_waveform, signal_fingerprint
)
