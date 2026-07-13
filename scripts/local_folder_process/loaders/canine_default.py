"""Delegate to canine_eeg.load.load_eeg_file for built-in formats (edf, hdf5, txt, xdf, ...)."""
from __future__ import annotations

from pathlib import Path

from canine_eeg.load import EEGData, load_eeg_file

# Extensions handled natively by canine_eeg.load (excluding brainvision — use dedicated loader).
CANINE_EXTENSIONS = frozenset({
    "edf", "bdf", "hdf5", "h5", "txt", "xdf", "set", "fif", "cnt", "gdf",
})


def load_canine_default(path: Path, device: dict | None = None) -> EEGData | None:
    return load_eeg_file(path, device)
