"""Device-specific EEG processing pipelines."""
from __future__ import annotations

from canine_eeg.pipelines.registry import match_pipeline, process_task_for_pipeline

__all__ = ["match_pipeline", "process_task_for_pipeline"]
