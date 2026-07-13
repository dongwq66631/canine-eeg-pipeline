"""Loader registry primitives — extend by registering new LoaderEntry instances."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from canine_eeg.load import EEGData

LoadFn = Callable[[Path, dict | None], EEGData | None]


@dataclass(order=True)
class LoaderEntry:
    """One file-format loader. Lower priority value = tried earlier."""

    priority: int
    name: str
    primary_extensions: frozenset[str]
    sidecar_extensions: frozenset[str] = field(default_factory=frozenset)
    load: LoadFn = field(compare=False, default=lambda _p, _d: None)


_REGISTRY: list[LoaderEntry] = []


def register_loader(entry: LoaderEntry) -> None:
    """Register or replace a loader by name."""
    global _REGISTRY
    _REGISTRY = [e for e in _REGISTRY if e.name != entry.name]
    _REGISTRY.append(entry)
    _REGISTRY.sort()


def list_loaders() -> list[LoaderEntry]:
    return list(_REGISTRY)


def all_sidecar_extensions() -> frozenset[str]:
    sidecars: set[str] = set()
    for entry in _REGISTRY:
        sidecars.update(entry.sidecar_extensions)
    return frozenset(sidecars)


def resolve_loader(path: Path, preferred_order: list[str] | None = None) -> LoaderEntry | None:
    ext = path.suffix.lower().lstrip(".")
    by_name = {e.name: e for e in _REGISTRY}
    if preferred_order:
        for name in preferred_order:
            entry = by_name.get(name)
            if entry and ext in entry.primary_extensions:
                return entry
    for entry in _REGISTRY:
        if ext in entry.primary_extensions:
            return entry
    return None


def load_eeg(path: Path, device: dict | None = None, *, loader_order: list[str] | None = None, loader_kwargs: dict | None = None) -> EEGData | None:
    entry = resolve_loader(path, loader_order)
    if entry is None:
        return None
    if entry.name == "brainvision" and loader_kwargs:
        skip = loader_kwargs.get("skip_channels")
        if skip:
            from .brainvision import load_brainvision
            return load_brainvision(path, device, skip_channels=frozenset(s.lower() for s in skip))
    return entry.load(path, device)
