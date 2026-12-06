"""Adapter to the separately installed private training core."""
from ecg_coral_core.training_jobs import (
    source_catalog, split_sources, validate_training_config, TRAIN_PROTOCOL,
    start_job, read_status, run_dir, cancel_job, TERMINAL, save_waveform, signal_fingerprint
)
