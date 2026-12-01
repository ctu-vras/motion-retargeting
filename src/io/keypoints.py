"""Shared utilities for reading and querying keypoint CSV data."""

from __future__ import annotations

import re
from typing import Iterable, List, Optional, Set

import numpy as np
import pandas as pd


def _kp_pattern(prefix: str = "BODY_25:") -> re.Pattern[str]:
    escaped = re.escape(prefix) if prefix else ""
    prefix_group = f"(?:{escaped})?" if escaped else ""
    return re.compile(rf"^{prefix_group}(?P<name>[^_]+)_(?P<axis>[xyz])$")


def strip_prefix(name: str, prefix: str = "kp:") -> str:
    if prefix and name.startswith(prefix):
        return name[len(prefix):]
    if ":" in name:
        return name.split(":", 1)[-1]
    return name


def extract_keypoint_names(
    columns: Iterable[str],
    prefix: str = "BODY_25:",
) -> List[str]:
    """Return sorted keypoint base names that have complete x, y, z columns."""
    pat = _kp_pattern(prefix)
    axes_by_name: dict[str, set[str]] = {}
    for col in columns:
        m = pat.match(str(col))
        if m:
            axes_by_name.setdefault(m.group("name"), set()).add(m.group("axis"))
    return sorted(nm for nm, axes in axes_by_name.items() if {"x", "y", "z"}.issubset(axes))


def active_keypoints_in_df(
    df: pd.DataFrame,
    prefix: str = "BODY_25:",
) -> Set[str]:
    """Return keypoint base names that have at least one finite (x, y, z) row."""
    present: Set[str] = set()
    for name in extract_keypoint_names(df.columns, prefix=prefix):
        cols = _resolve_xyz_cols(df.columns, name, prefix=prefix)
        if cols is None:
            continue
        sub = df[cols].apply(pd.to_numeric, errors="coerce")
        if sub.notna().all(axis=1).any():
            present.add(name)
    return present


def _resolve_xyz_cols(
    columns: Iterable[str],
    kp_name: str,
    prefix: str = "BODY_25:",
    case_insensitive: bool = False,
) -> Optional[List[str]]:
    base = strip_prefix(kp_name, prefix=prefix)
    col_set = set(columns)
    candidates = [
        [f"{base}_x", f"{base}_y", f"{base}_z"],
        [f"{prefix}{base}_x", f"{prefix}{base}_y", f"{prefix}{base}_z"] if prefix else [],
    ]
    for cols in candidates:
        if cols and all(c in col_set for c in cols):
            return cols

    if case_insensitive:
        colmap = {str(c).lower(): str(c) for c in columns}
        for cols in candidates:
            if not cols:
                continue
            mapped = [colmap.get(c.lower()) for c in cols]
            if all(m is not None for m in mapped):
                return [m for m in mapped if m is not None]
    return None


def extract_xyz_array(
    df: pd.DataFrame,
    kp_name: str,
    prefix: str = "BODY_25:",
) -> np.ndarray:
    """Return (T, 3) float array for keypoint `kp_name` from `df`."""
    cols = _resolve_xyz_cols(df.columns, kp_name, prefix=prefix, case_insensitive=True)
    if cols is None:
        base = strip_prefix(kp_name, prefix=prefix)
        raise KeyError(f"Missing keypoint columns for {kp_name}: expected {base}_x/y/z")
    return df[cols].to_numpy(dtype=float, copy=True)


def row_xyz(
    row: pd.Series,
    kp_name: str,
    prefix: str = "BODY_25:",
) -> np.ndarray:
    """Extract [x, y, z] for `kp_name` from a DataFrame row, or NaNs if missing."""
    base = strip_prefix(kp_name, prefix=prefix)
    for key_base in (base, f"{prefix}{base}" if prefix else base):
        vals = (row.get(f"{key_base}_x"), row.get(f"{key_base}_y"), row.get(f"{key_base}_z"))
        if all(v is not None for v in vals):
            return np.array([float(vals[0]), float(vals[1]), float(vals[2])], dtype=float)
    return np.array([np.nan, np.nan, np.nan], dtype=float)


def median_pair_distance(
    df: pd.DataFrame,
    kp_a: str,
    kp_b: str,
    prefix: str = "BODY_25:",
    strict: bool = True,
) -> float:
    """Compute NaN-robust median 3D distance between `kp_a` and `kp_b`."""
    try:
        arr_a = extract_xyz_array(df, kp_a, prefix=prefix)
        arr_b = extract_xyz_array(df, kp_b, prefix=prefix)
    except KeyError:
        if strict:
            raise
        return float("nan")

    valid = np.isfinite(arr_a).all(axis=1) & np.isfinite(arr_b).all(axis=1)
    if not np.any(valid):
        if strict:
            raise ValueError(f"No valid rows for distance between {kp_a} and {kp_b}.")
        return float("nan")

    dists = np.linalg.norm(arr_b[valid] - arr_a[valid], axis=1)
    return float(np.nanmedian(dists)) if dists.size > 0 else float("nan")
