#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Standardize BODY_25 keypoints in a CSV to MIMo size at a given age by scaling
so that ||Neck - MidHip|| matches the MIMo distance measured for that age.

- Input CSV keeps *exact* format/columns (e.g., time, Nose_x, Nose_y, Nose_z, ...).
- Output CSV preserves identical column names and order, only values are scaled.
- Works with 2D (no *_z columns) or 3D (has *_z columns).
- Default scale factor = (MIMo distance at age) / (median Neck-MidHip distance across valid frames).

Usage:
  python standardize_by_age_body25_csv.py \
      --scene assets/scenes/v1/calibration.xml \
      --age 7 \
      --keypoints-in data/body25_in.csv \
      --keypoints-out data/body25_out.csv \
      --scale-mode global \
      --pivot MidHip
"""

import argparse
import os
from typing import Dict, List, Tuple, Iterable

import numpy as np
import pandas as pd

# Project-specific deps (same as your calibration flow)
from src.envs.growth import MIMoGrowthEnv
from mimoGrowth.growth import adjust_mimo_to_age
from mimoGrowth.scene import delete_growth_scene


# ------------------------ Core measurement ------------------------ #

def measure_mimo_neck_midhip(scene_xml_path: str, age_months: float) -> float:
    """Measure MIMo ||Neck - MidHip|| (meters) at a given age."""
    scene_path = adjust_mimo_to_age(float(age_months), os.path.abspath(scene_xml_path))
    try:
        env = MIMoGrowthEnv(scene_path)
        _obs, _info = env.reset()  # noqa: F841
        p_midhip = env.data.site('BODY_25:MidHip').xpos
        p_neck   = env.data.site('BODY_25:Neck').xpos
        dist = float(np.linalg.norm(p_neck - p_midhip))
    finally:
        try:
            env.close()
        except Exception:
            pass
        delete_growth_scene(scene_path)
    return dist


# ------------------------ CSV structure helpers ------------------------ #

def detect_dim(columns: Iterable[str]) -> int:
    """Detect if keypoints are 2D (x,y) or 3D (x,y,z) by presence of 'Neck_z'."""
    has_z = any(c.endswith("_z") for c in columns)
    return 3 if has_z else 2

def base_names_from_columns(columns: List[str], dim: int) -> List[str]:
    """
    Given columns like Nose_x, Nose_y, (Nose_z), returns unique basenames ["Nose", ...].
    Non-coordinate columns (e.g., 'time') are ignored.
    """
    bases = []
    suffixes = {"_x", "_y"} | ({"_z"} if dim == 3 else set())
    for c in columns:
        for s in list(suffixes):
            if c.endswith(s):
                base = c[: -len(s)]
                if base not in bases:
                    bases.append(base)
                break
    return bases

def vector_from_row(row: pd.Series, base: str, dim: int) -> np.ndarray:
    """Extract [x,y,(z)] for a given base name from a row. Returns np.array of shape (dim,)."""
    cols = [f"{base}_x", f"{base}_y"] + ([f"{base}_z"] if dim == 3 else [])
    vals = row[cols].to_numpy(dtype=float)
    return vals

def put_vector_into_row(row: pd.Series, base: str, vec: np.ndarray) -> None:
    """Write [x,y,(z)] back into the row for a given base."""
    row[f"{base}_x"] = vec[0]
    row[f"{base}_y"] = vec[1]
    if vec.shape[0] == 3:
        row[f"{base}_z"] = vec[2]


# ------------------------ Scaling logic ------------------------ #

def compute_frame_distance(row: pd.Series, dim: int) -> float:
    """Compute per-frame ||Neck - MidHip||; returns np.nan if incomplete."""
    needed = [f"Neck_x", f"Neck_y", f"MidHip_x", f"MidHip_y"]
    if dim == 3:
        needed += [f"Neck_z", f"MidHip_z"]
    if any(pd.isna(row.get(c, np.nan)) for c in needed):
        return np.nan
    neck = vector_from_row(row, "Neck", dim)
    hip  = vector_from_row(row, "MidHip", dim)
    return float(np.linalg.norm(neck - hip))

def compute_global_scale(df: pd.DataFrame, dim: int, target_dist: float) -> float:
    """Median-based global scale for stability (avoids per-frame jitter)."""
    dists = df.apply(lambda r: compute_frame_distance(r, dim), axis=1).to_numpy()
    dists = dists[~np.isnan(dists)]
    if dists.size == 0:
        raise ValueError("No valid Neck/MidHip pairs found in input CSV to compute scale.")
    median_dist = float(np.median(dists))
    if median_dist <= 1e-12:
        raise ValueError("Median Neck-MidHip distance is ~0; cannot scale.")
    return float(target_dist / median_dist)

def scale_row_about_pivot(row: pd.Series, dim: int, scale: float, pivot_base: str,
                          bases: List[str]) -> pd.Series:
    """Scale all coordinate vectors in a row about the pivot point of that row."""
    # --- check pivot availability (FIX: no any(...), use plain boolean logic) ---
    pivot_x = row.get(f"{pivot_base}_x", np.nan)
    pivot_y = row.get(f"{pivot_base}_y", np.nan)
    pivot_z = row.get(f"{pivot_base}_z", np.nan) if dim == 3 else None

    if pd.isna(pivot_x) or pd.isna(pivot_y) or (dim == 3 and pd.isna(pivot_z)):
        # Pivot missing -> skip scaling for this row
        return row

    # Build pivot vector
    if dim == 3:
        pivot = np.array([pivot_x, pivot_y, pivot_z], dtype=float)
    else:
        pivot = np.array([pivot_x, pivot_y], dtype=float)

    # Scale each keypoint about the pivot
    for base in bases:
        # Skip if any coord missing
        coords = [row.get(f"{base}_x", np.nan), row.get(f"{base}_y", np.nan)]
        if dim == 3:
            coords.append(row.get(f"{base}_z", np.nan))
        if any(pd.isna(v) for v in coords):
            continue

        p = vector_from_row(row, base, dim)
        if np.any(np.isnan(p)):
            continue

        p_scaled = pivot + scale * (p - pivot)
        put_vector_into_row(row, base, p_scaled)

    return row

# ------------------------ Main pipeline ------------------------ #

def standardize_csv_to_age(
    csv_in: str,
    csv_out: str,
    scene_xml_path: str,
    age_months: float,
    scale_mode: str = "global",   # "global" or "perframe"
    pivot: str = "MidHip",
) -> Tuple[float, float]:
    """
    Reads CSV, computes target distance from MIMo at age, scales keypoints,
    and writes CSV with identical columns/ordering.

    Returns:
      (target_dist, scale_used_if_global_or_nan_when_perframe)
    """
    df = pd.read_csv(csv_in)

    dim = detect_dim(df.columns)
    # Ensure required columns exist
    required = [f"Neck_x", f"Neck_y", f"MidHip_x", f"MidHip_y"]
    if dim == 3:
        required += [f"Neck_z", f"MidHip_z"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"Input CSV missing required column: {c}")

    # Base names (keypoint names)
    bases = base_names_from_columns(list(df.columns), dim)

    # 1) target distance from MIMo
    target_dist = measure_mimo_neck_midhip(scene_xml_path, age_months)

    # 2) compute scale
    if scale_mode == "global":
        scale = compute_global_scale(df, dim, target_dist)
        # 3) apply scaling per row about that row's pivot
        df_scaled = df.apply(lambda r: scale_row_about_pivot(r, dim, scale, pivot, bases), axis=1)
        df_scaled.to_csv(csv_out, index=False)
        return target_dist, scale

    elif scale_mode == "perframe":
        def perframe(row: pd.Series) -> pd.Series:
            d = compute_frame_distance(row, dim)
            if np.isnan(d) or d <= 1e-12:
                return row
            s = float(target_dist / d)
            return scale_row_about_pivot(row, dim, s, pivot, bases)

        df_scaled = df.apply(perframe, axis=1)
        df_scaled.to_csv(csv_out, index=False)
        return target_dist, float("nan")

    else:
        raise ValueError("scale_mode must be 'global' or 'perframe'.")


# ------------------------ CLI ------------------------ #

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, type=str,
                    help="Path to base MJCF scene (e.g., assets/scenes/v1/calibration.xml)")
    ap.add_argument("--age", required=True, type=float,
                    help="Infant/MIMo age in months (e.g., 7)")
    ap.add_argument("--input", required=True, type=str,
                    help="Input CSV with BODY_25 columns (e.g., .../body25_standard_short.csv)")
    ap.add_argument("--output", required=True, type=str,
                    help="Output CSV path (same columns, scaled values)")
    ap.add_argument("--scale-mode", choices=["global", "perframe"], default="global",
                    help="Global median-based scale (stable, default) or per-frame scale (jittery)")
    ap.add_argument("--pivot", default="MidHip", type=str,
                    help="Keypoint name used as scaling pivot (default: MidHip)")
    args = ap.parse_args()

    target_dist, scale = standardize_csv_to_age(
        csv_in=args.input,
        csv_out=args.output,
        scene_xml_path=args.scene,
        age_months=args.age,
        scale_mode=args.scale_mode,
        pivot=args.pivot,
    )

    print(f"MIMo Neck<->MidHip at age {args.age:.2f} months: {target_dist:.6f} m")
    if args.scale_mode == "global":
        print(f"Applied global scale factor: {scale:.6f}")
    else:
        print("Applied per-frame scale factors (varied by frame).")


if __name__ == "__main__":
    main()
