"""ASCII-only output filenames derived from raw recording names."""
from __future__ import annotations

import re
from pathlib import Path

_INVALID_ASCII = re.compile(r"[^A-Za-z0-9._-]+")


def ascii_file_stem(filename: str) -> str:
    """Return a safe ASCII stem from a raw attachment or path (no Chinese)."""
    stem = Path(filename).stem.strip()
    if not stem:
        return "recording"
    cleaned = _INVALID_ASCII.sub("_", stem)
    cleaned = re.sub(r"_+", "_", cleaned).strip("._")
    return cleaned or "recording"


def gtech_loaded_name(raw_filename: str) -> str:
    return f"{ascii_file_stem(raw_filename)}_loaded.mat"


def gtech_clean_name(raw_filename: str) -> str:
    return f"{ascii_file_stem(raw_filename)}_clean.mat"


def gtech_segment_name(raw_filename: str, group: str | None = None) -> str:
    stem = ascii_file_stem(raw_filename)
    if group and str(group) not in ("", "all", "unknown"):
        safe_group = _INVALID_ASCII.sub("_", str(group)).strip("._") or "group"
        return f"{stem}_{safe_group}_segment.mat"
    return f"{stem}_segment.mat"
