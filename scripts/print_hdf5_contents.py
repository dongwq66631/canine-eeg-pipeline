#!/usr/bin/env python3
"""Print HDF5 file structure and dataset contents."""
from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np


def print_dataset(name: str, ds: h5py.Dataset, max_str: int = 3000, max_rows: int = 30) -> None:
    print(f"  [{name}]")
    print(f"    shape={ds.shape}, dtype={ds.dtype}, size={ds.size}")
    if ds.dtype.kind == "S" or (ds.size <= 2 and ds.ndim <= 1):
        try:
            val = ds[()]
            if isinstance(val, bytes):
                text = val.decode("utf-8", errors="replace")
                print(f"    text length={len(text)}:")
                for line in text[:max_str].splitlines():
                    print(f"      {line}")
                if len(text) > max_str:
                    print(f"      ... [truncated, total {len(text)} chars]")
            elif isinstance(val, np.ndarray) and val.dtype.kind == "S":
                for i, item in enumerate(val.flat[:5]):
                    t = item.decode("utf-8", errors="replace") if isinstance(item, bytes) else str(item)
                    print(f"    [{i}] (len={len(t)}):")
                    for line in t[:800].splitlines()[:15]:
                        print(f"      {line}")
            else:
                print(f"    value: {val}")
        except Exception as e:
            print(f"    read error: {e}")
    else:
        arr = np.asarray(ds[()])
        if arr.size:
            print(f"    min={arr.min()}, max={arr.max()}, mean={arr.mean():.4f}")
        if arr.ndim == 0:
            print(f"    scalar: {arr}")
        elif arr.ndim == 1:
            n = min(len(arr), max_rows)
            print(f"    data[:{n}]: {arr[:n]}")
            if len(arr) > max_rows:
                print(f"    ... ({len(arr) - max_rows} more)")
        else:
            rows = min(arr.shape[0], max_rows)
            for i in range(rows):
                print(f"    row[{i}]: {arr[i]}")
            if arr.shape[0] > max_rows:
                print(f"    ... ({arr.shape[0] - max_rows} more rows)")


def main() -> int:
    paths = sys.argv[1:] or [
        r"d:\下载\edge\20260612shengyin22026.06.12_14.41.57.hdf5",
        r"d:\下载\edge\20260612shengyin32026.06.12_14.46.12.hdf5",
    ]
    for p in paths:
        fpath = Path(p)
        print("=" * 80)
        print("FILE:", fpath)
        print("exists:", fpath.exists())
        if not fpath.exists():
            continue
        print("size_bytes:", fpath.stat().st_size)
        with h5py.File(fpath, "r") as f:
            print("root groups:", list(f.keys()))
            print("has RawData/Samples:", "RawData/Samples" in f)
            f.visititems(lambda name, obj: print_dataset(name, obj) if isinstance(obj, h5py.Dataset) else None)
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
