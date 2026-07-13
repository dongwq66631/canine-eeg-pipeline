"""Pluggable EEG loaders — import this module to register all built-in loaders."""
from __future__ import annotations

from pathlib import Path

from canine_eeg.load import EEGData

from .base import LoaderEntry, load_eeg, list_loaders, register_loader, resolve_loader
from .brainvision import load_brainvision
from .canine_default import CANINE_EXTENSIONS, load_canine_default

register_loader(
    LoaderEntry(
        priority=10,
        name="brainvision",
        primary_extensions=frozenset({"vhdr"}),
        sidecar_extensions=frozenset({"eeg", "vmrk", "erd", "dmark"}),
        load=load_brainvision,
    )
)
register_loader(
    LoaderEntry(
        priority=20,
        name="canine_default",
        primary_extensions=CANINE_EXTENSIONS,
        load=load_canine_default,
    )
)

__all__ = [
    "LoaderEntry",
    "discover_entry_files",
    "load_eeg",
    "list_loaders",
    "register_loader",
    "resolve_loader",
]


def discover_entry_files(root: Path, *, recursive: bool = False) -> list[Path]:
    """
    Return primary entry files only (skip sidecar extensions like .eeg/.vmrk).
    One stem is processed once even when multiple sidecars exist.
    """
    from .base import all_sidecar_extensions

    sidecars = all_sidecar_extensions()
    primary_exts: set[str] = set()
    for entry in list_loaders():
        primary_exts.update(entry.primary_extensions)

    paths: list[Path] = []
    iterator = root.rglob("*") if recursive else root.glob("*")
    for path in sorted(iterator):
        if not path.is_file():
            continue
        ext = path.suffix.lower().lstrip(".")
        if ext in sidecars:
            continue
        if ext not in primary_exts:
            continue
        if resolve_loader(path) is None:
            continue
        paths.append(path)
    return paths
