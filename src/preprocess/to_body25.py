#!/usr/bin/env python3
"""
Converts any input data csv into the appropriate BODY_25 format for retargeting.

- Input:
    * CSV with arbitrary column names.
    * YAML config.
- Output:
    * CSV with columns: time | <kp>_x | <kp>_y | <kp>_z for the BODY_25 keypoints.
    * Same CSV with values in canonical space: hip_mid at [0,-1,0] and shoulder_mid at [0,0,0].
- Behavior:
    * Uses direct_mapping when columns exist.
    * Uses interpolate_mapping as linear blends if sources exist.
    * Leaves missing values as NaN (empty in CSV).
    * Does NOT drop rows or inpaint/interpolate over time.
"""

from __future__ import annotations
import argparse
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import yaml
import os
import json

from ..utils import BODY_25, BODY_25_PAIRS

def _get_series(df: pd.DataFrame, name: Optional[str], T: int) -> np.ndarray:
    """Return a float array from df[name]; NaNs if name missing/None."""
    if not name:
        return np.full(T, np.nan, dtype=float)
    if name not in df.columns:
        return np.full(T, np.nan, dtype=float)
    # Coerce to float; non-numeric will become NaN
    return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)

# Helper: rotation matrix that rotates vector a onto b
def _rot_align(a: np.ndarray, b: np.ndarray, eps=1e-12) -> np.ndarray:
    """
    Returns a 3x3 rotation matrix R such that R @ a ≈ b.
    If a or b is near-zero, returns identity.
    """
    an = np.linalg.norm(a)
    bn = np.linalg.norm(b)
    if an < eps or bn < eps:
        return np.eye(3)
    a = a / an
    b = b / bn
    v = np.cross(a, b)
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    s = np.linalg.norm(v)

    if s < eps:
        # a and b are parallel or anti-parallel
        if c > 0.0:
            return np.eye(3)
        # 180° rotation around any axis orthogonal to a
        # Find an orthogonal vector
        ortho = np.array([1.0, 0.0, 0.0])
        if abs(a[0]) > 0.9:
            ortho = np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, ortho)
        axis /= (np.linalg.norm(axis) + eps)
        K = np.array([[0, -axis[2], axis[1]],
                        [axis[2], 0, -axis[0]],
                        [-axis[1], axis[0], 0]], dtype=float)
        return -np.eye(3) + 2 * np.outer(axis, axis)
    # Rodrigues’ formula
    K = np.array([[0, -v[2], v[1]],
                    [v[2], 0, -v[0]],
                    [-v[1], v[0], 0]], dtype=float)
    R = np.eye(3) + K + K @ K * ((1 - c) / (s**2 + eps))
    return R

def _canonicalize(df: pd.DataFrame,
                  hip_mid_target: np.ndarray = np.array([0.0, -1.0, 0.0]),
                  shoulder_mid_target: np.ndarray = np.array([0.0, 0.0, 0.0]),
                  eps: float = 1e-12) -> pd.DataFrame:
    """
    Canonicalize coordinates so that, for each frame (row):
      - shoulder_mid maps to [0, 0, 0]
      - hip_mid maps to [0, -1, 0]
    via a per-frame similarity transform (translation, uniform scale, rotation).

    Assumptions:
      - DataFrame has columns named like '<kp>_x', '<kp>_y', '<kp>_z' for a set of keypoints.
      - 'time' column (if present) is preserved and not transformed.
      - If required reference coords are NaN in a frame, that frame is left unchanged.

    Returns:
      A NEW DataFrame with transformed coordinates; original is not modified.
    """

    # Make a copy to avoid mutating caller data
    out = df.copy()

    # Collect all keypoint base names from the *_x columns
    kp_names = sorted({c[:-2] for c in out.columns if c.endswith("_x")})

    # Ensure reference columns exist; if not, just return unchanged
    ref_cols = ["Neck_x", "Neck_y", "Neck_z",  
                "MidHip_x", "MidHip_y", "MidHip_z"]
    if not all(col in out.columns for col in ref_cols):
        return out

    target = hip_mid_target - shoulder_mid_target

    # Iterate frames (rows)
    for idx in range(len(out)):
        sx = out.at[idx, "Neck_x"]
        sy = out.at[idx, "Neck_y"]
        sz = out.at[idx, "Neck_z"]
        hx = out.at[idx, "MidHip_x"]
        hy = out.at[idx, "MidHip_y"]
        hz = out.at[idx, "MidHip_z"]

        # If refs are missing, skip this frame
        if not np.isfinite([sx, sy, sz, hx, hy, hz]).all():
            continue

        # Compute target vector from shoulder to hip
        target = hip_mid_target - shoulder_mid_target

        # Compute data vector from shoulder to hip
        shoulder_mid = np.array([sx, sy, sz], dtype=float)
        hip_mid = np.array([hx, hy, hz], dtype=float)
        v = hip_mid - shoulder_mid

        # Scale and rotate everything w.r.t. v -> target
        dist = float(np.linalg.norm(v))
        if dist < eps:
            # Degenerate frame; nothing to do
            continue

        # Uniform scale so ||v|| = 1
        scale = 1.0 / dist

        # Rotation to align v to target [0, -1, 0]
        R = _rot_align(v, target)

        # Apply transform to every kp present in this row
        for kp in kp_names:
            x_col, y_col, z_col = f"{kp}_x", f"{kp}_y", f"{kp}_z"
            if x_col not in out.columns or y_col not in out.columns or z_col not in out.columns:
                continue
            x, y, z = out.at[idx, x_col], out.at[idx, y_col], out.at[idx, z_col]
            if not np.isfinite([x, y, z]).all():
                # Leave missing points unchanged
                continue
            p = np.array([x, y, z], dtype=float)
            p = (p - (shoulder_mid-shoulder_mid_target)) * scale
            p = R @ p
            out.at[idx, x_col] = p[0]
            out.at[idx, y_col] = p[1]
            out.at[idx, z_col] = p[2]

    return out

def _standardize(df: pd.DataFrame,
               kp_a: str = "MidHip",
               kp_b: str = "Neck",
               start_rot_target: np.ndarray = np.array([0.0, 1.0, 0.0]),
               eps: float = 1e-12) -> pd.DataFrame:
    """
    Standardize coordinates so that, for each frame (row) the distance between
    kp_a and kp_b is equal to the median distance between them.

    Assumptions:
      - DataFrame has columns named like '<kp>_x', '<kp>_y', '<kp>_z' for a set of keypoints.
      - 'time' column (if present) is preserved and not transformed.

    Returns:
      A NEW DataFrame with transformed coordinates; original is not modified.
    """

    # Make a copy to avoid mutating caller data
    out = df.copy()

    # Collect all keypoint base names from the *_x columns
    kp_names = sorted({c[:-2] for c in out.columns if c.endswith("_x")})


    # Compute distance between kp_a and kp_b in every frame
    if not all(f"{k}_{ax}" in out.columns for k in [kp_a, kp_b] for ax in ["x","y","z"]):
        raise ValueError(f"Missing coordinates for {kp_a} or {kp_b}")

    diff = out[[f"{kp_a}_x", f"{kp_a}_y", f"{kp_a}_z"]].values - \
           out[[f"{kp_b}_x", f"{kp_b}_y", f"{kp_b}_z"]].values
    dists = np.linalg.norm(diff, axis=1)

    # Compute median distance
    median_dist = np.nanmedian(dists)
    if not np.isfinite(median_dist) or median_dist < eps:
        raise ValueError(f"Invalid median distance ({median_dist}) between {kp_a} and {kp_b}")

    # Iterate frames (rows)
    for idx in range(len(out)):
        sx = out.at[idx, f"{kp_a}_x"]
        sy = out.at[idx, f"{kp_a}_y"]
        sz = out.at[idx, f"{kp_a}_z"]
        hx = out.at[idx, f"{kp_b}_x"]
        hy = out.at[idx, f"{kp_b}_y"]
        hz = out.at[idx, f"{kp_b}_z"]

        # If refs are missing, skip this frame
        if not np.isfinite([sx, sy, sz, hx, hy, hz]).all():
            continue

        # Extract distance from original vector
        kp_a_orig = np.array([sx, sy, sz], dtype=float)
        kp_b_orig = np.array([hx, hy, hz], dtype=float)
        orig_vec = kp_b_orig - kp_a_orig
        orig_dist = float(np.linalg.norm(orig_vec))
        center = (kp_a_orig + kp_b_orig) / 2
        
        if orig_dist < eps:
            # Degenerate frame; nothing to do
            continue

        # Uniform scale so ||v|| = 1
        scale = median_dist / orig_dist

        # Rotation only from the first frame
        if idx == 0:
            R = _rot_align(orig_vec, start_rot_target)

        # Apply transform to every kp present in this row
        for kp in kp_names:
            x_col, y_col, z_col = f"{kp}_x", f"{kp}_y", f"{kp}_z"
            if x_col not in out.columns or y_col not in out.columns or z_col not in out.columns:
                continue
            x, y, z = out.at[idx, x_col], out.at[idx, y_col], out.at[idx, z_col]
            if not np.isfinite([x, y, z]).all():
                # Leave missing points unchanged
                continue
            p = np.array([x, y, z], dtype=float)
            p = center + (p - center) * scale
            p = R @ p
            out.at[idx, x_col] = p[0]
            out.at[idx, y_col] = p[1]
            out.at[idx, z_col] = p[2]

    return out

def _median_bone_lengths(df: pd.DataFrame, pairs: list[tuple[str, str]]) -> dict:
    """
    Compute median distances for each (A,B) pair across all frames, NaN-robust.
    Only uses rows where all needed columns are finite. If no valid rows, stores NaN.
    """
    med = {}
    for a, b in pairs:
        cols_a = [f"{a}_x", f"{a}_y", f"{a}_z"]
        cols_b = [f"{b}_x", f"{b}_y", f"{b}_z"]
        if not all(c in df.columns for c in (cols_a + cols_b)):
            med[f"{a}-{b}"] = float("nan")
            continue

        A = df[cols_a].to_numpy(float, copy=False)
        B = df[cols_b].to_numpy(float, copy=False)

        finite_rows = np.isfinite(A).all(axis=1) & np.isfinite(B).all(axis=1)
        if not finite_rows.any():
            med[f"{a}-{b}"] = float("nan")   # no valid samples; no warning
            continue

        d = np.linalg.norm(A[finite_rows] - B[finite_rows], axis=1)
        if d.size == 0:
            med[f"{a}-{b}"] = float("nan")
        else:
            med[f"{a}-{b}"] = float(np.median(d))
    return med

def _save_skeleton_json(df: pd.DataFrame, out_path: str, pairs: list[tuple[str, str]], units: str = "meters"):
    bones = _median_bone_lengths(df, pairs)
    payload = {
        "meta": {
            "units": units,
            "num_frames": int(len(df)),
            "columns_version": "BODY_25_xyz",
            "missing_pairs": [k for k, v in bones.items() if not np.isfinite(v)],
        },
        "median_bone_lengths": bones,
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

def convert_to_body_25(input_name: str, config_yaml: str, output_name: str,
                       start_frame: Optional[int] = None, end_frame: Optional[int] = None,
                       skeleton_dir: Optional[str] = None) -> None:

    
    # Load config
    with open(config_yaml, "r") as f:
        cfg = yaml.safe_load(f) or {}

    # Load CSV
    try:
        df = pd.read_csv(f'{input_name}')
    except FileNotFoundError:
        print(f"Could not find input CSV: {input_name}")
        return

    if start_frame is not None or end_frame is not None:
        start = start_frame or 0
        end = end_frame or len(df)
        df = df.iloc[start:end].reset_index(drop=True)

    T = len(df)

    # --- Handle ignores (columns/rows) ---
    # Columns: numeric indices starting at 0
    ignore_columns = cfg.get("ignore_columns", []) or []
    if ignore_columns:
        # Keep only columns not in ignore list
        keep_mask = [i for i in range(df.shape[1]) if i not in ignore_columns]
        df = df.iloc[:, keep_mask]

    # Rows: the config example uses "ignore rows" (with a space).
    ignore_rows = cfg.get("ignore_rows", cfg.get("ignore rows", [])) or []
    if ignore_rows:
        df = df.drop(index=ignore_rows).reset_index(drop=True)
        T = len(df)

    # --- Timebase (constant timestep from config) ---
    dt = float(cfg.get("timestep", 0.0333))
    timestep = np.arange(T, dtype=float) * dt

    # --- Global scale (units -> meters) ---
    units_to_meters = float(cfg.get("units_to_meters", 1.0))

    # --- Direct mapping ---
    direct_map: Dict[str, Dict[str, str]] = cfg.get("direct_mapping", {}) or {}

    # Prepare per-kp xyz arrays (initialized to NaN)
    kp_xyz: Dict[str, Dict[str, np.ndarray]] = {
        kp: {"x": np.full(T, np.nan), "y": np.full(T, np.nan), "z": np.full(T, np.nan)}
        for kp in BODY_25
    }

    # Fill from direct_mapping where possible
    for kp, spec in direct_map.items():
        if kp not in kp_xyz:
            # If config mentions a kp that's not in BODY_25 list, skip silently
            continue
        x = _get_series(df, spec.get("x"), T)
        y = _get_series(df, spec.get("y"), T)
        z = _get_series(df, spec.get("z"), T)
        # Scale to meters
        kp_xyz[kp]["x"] = x * units_to_meters
        kp_xyz[kp]["y"] = y * units_to_meters
        kp_xyz[kp]["z"] = z * units_to_meters

    # --- Interpolate mapping (linear blend): p = (1-r)*a + r*b ---
    interp_map: Dict[str, Dict[str, object]] = cfg.get("interpolate_mapping", {}) or {}
    for kp, spec in interp_map.items():
        if kp not in kp_xyz:
            continue
        a_name = spec.get("a")
        b_name = spec.get("b")
        r = float(spec.get("ratio", 0.5))

        # Only proceed if sources exist in kp_xyz; otherwise leave NaNs
        if a_name in kp_xyz and b_name in kp_xyz:
            for ax in ("x", "y", "z"):
                a = kp_xyz[a_name][ax]
                b = kp_xyz[b_name][ax]
                # blend with NaN-aware rule: if either is NaN, result is NaN
                out = (1.0 - r) * a + r * b
                mask = np.isfinite(a) & np.isfinite(b)
                # Where either source is NaN, keep NaN
                tmp = np.full(T, np.nan, dtype=float)
                tmp[mask] = out[mask]
                kp_xyz[kp][ax] = tmp
        # if sources are missing, we just leave kp as NaNs

    # --- Assemble output DataFrame in canonical column order ---
    out_cols: List[str] = ["time"]
    out_data: Dict[str, np.ndarray] = {"time": timestep}

    for kp in BODY_25:
        out_data[f"{kp}_x"] = kp_xyz[kp]["x"]
        out_data[f"{kp}_y"] = kp_xyz[kp]["y"]
        out_data[f"{kp}_z"] = kp_xyz[kp]["z"]
        out_cols.extend([f"{kp}_x", f"{kp}_y", f"{kp}_z"])

    out_df = pd.DataFrame(out_data, columns=out_cols)
    out_df.to_csv(f'{output_name}', index=False)
    print(f"Saved BODY_25 file → {output_name}")

    if skeleton_dir:
        base = os.path.splitext(os.path.basename(output_name))[0]
        _save_skeleton_json(out_df, os.path.join(skeleton_dir, f"original.json"), BODY_25_PAIRS)

    # --- Canonicalize ---  # MidHip at [0,-1,0] and Neck at [0,0,0]
    canonical_df = _canonicalize(out_df)
    canonical_df.to_csv(f'{output_name[:-4]}_canonical.csv', index=False)
    print(f"Saved canonical BODY_25 file → {output_name[:-4]}_canonical.csv")

    if skeleton_dir:
        base = os.path.splitext(os.path.basename(output_name))[0]
        _save_skeleton_json(canonical_df, os.path.join(skeleton_dir, f"canonical.json"), BODY_25_PAIRS)

    # --- Standardize ---   # All frames with equal distance between MidHip and Neck
    standard_df = _standardize(out_df)
    standard_df.to_csv(f'{output_name[:-4]}_standard.csv', index=False)
    print(f"Saved standard BODY_25 file → {output_name[:-4]}_standard.csv")

    if skeleton_dir:
        base = os.path.splitext(os.path.basename(output_name))[0]
        _save_skeleton_json(standard_df, os.path.join(skeleton_dir, f"standard.json"), BODY_25_PAIRS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to input CSV") 
    ap.add_argument("--config", required=True, help="Path to YAML config")
    ap.add_argument("--output", required=True, help="Path to output BODY_25 CSV")
    ap.add_argument("--skeleton-dir", required=False, default=None,
                help="If set, write skeleton JSONs with median bone lengths here.")
    ap.add_argument("--start-frame", type=int, default=None,
                help="First frame (inclusive) to use from input CSV")
    ap.add_argument("--end-frame", type=int, default=None,
                help="Last frame (exclusive) to use from input CSV")
    args = ap.parse_args()
    convert_to_body_25(args.input, args.config, args.output,
                       skeleton_dir=args.skeleton_dir,
                       start_frame=args.start_frame,
                       end_frame=args.end_frame)


if __name__ == "__main__":
    main()