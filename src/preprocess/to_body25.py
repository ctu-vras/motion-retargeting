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
import mujoco

from ..utils import BODY_25, BODY_25_PAIRS, BODY_25_SKELETON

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
                 robot_path: str = None,
                 eps: float = 1e-12) -> pd.DataFrame:
    """
    Standardize skeleton segment lengths based on BODY_25_SKELETON.

    For each segment ((kp1, kp2), anchor_name) in BODY_25_SKELETON:
      - Compute the median distance between kp1 and kp2 over the *original* data.
      - For each frame:
          * Use directions from the original data for that frame.
          * Place keypoints in a NEW dataframe so that:
              - The distance between kp1 and kp2 equals the median distance.
              - The orientation of the segment (from anchor) matches the original.
              - Anchors are taken from the standardized positions if they have
                already been updated by a previous segment in the list; otherwise
                fall back to their original coordinates.

    If anchor_name is:
      - a keypoint name: that keypoint is treated as the anchor, and the other
        endpoint is moved along the original direction to match the median length.
      - None: the anchor is the midpoint between kp1 and kp2 (from original
        positions), and BOTH endpoints are placed symmetrically around it with
        half the median length, preserving the original direction.

    Notes:
      - Operates only on columns "<kp>_x", "<kp>_y", "<kp>_z".
      - Does NOT touch non-coordinate columns (e.g. 'time').
      - Frames with missing data for a segment are skipped for that segment.
    """

    # Work on a copy; original df is used as immutable reference.
    out = df.copy()
    orig = df  # just a clearer alias

    # Helper to check kp columns
    def _has_kp(kp: str) -> bool:
        return all(f"{kp}_{ax}" in orig.columns for ax in ("x", "y", "z"))

    # ---- 1) Precompute median lengths per segment from ORIGINAL data ----
    median_len = {}  # ((kp1, kp2)) -> float

    if robot_path:

        model = mujoco.MjModel.from_xml_path(robot_path)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        for (kp1, kp2), _ in BODY_25_SKELETON:

            site_name1 = f"BODY_25:{kp1}"
            site_name2 = f"BODY_25:{kp2}"

            id1 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name1)
            id2 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, site_name2)

            if id1 == -1 or id2 == -1:
                # Silently skip if a site isn't found
                continue

            pos1 = data.site_xpos[id1]
            pos2 = data.site_xpos[id2]

            length = float(np.linalg.norm(pos1 - pos2))

            if length > eps:
                median_len[(kp1, kp2)] = length

    else:

        for (kp1, kp2), _anchor in BODY_25_SKELETON:
            if not (_has_kp(kp1) and _has_kp(kp2)):
                continue

            p1 = orig[[f"{kp1}_x", f"{kp1}_y", f"{kp1}_z"]].to_numpy(dtype=float)
            p2 = orig[[f"{kp2}_x", f"{kp2}_y", f"{kp2}_z"]].to_numpy(dtype=float)

            d = np.linalg.norm(p2 - p1, axis=1)
            d = d[np.isfinite(d)]
            if d.size == 0:
                continue

            m = float(np.nanmedian(d))
            if np.isfinite(m) and m > eps:
                median_len[(kp1, kp2)] = m

    # ---- 2) Apply standardization frame-by-frame, in skeleton order ----
    T = len(orig)

    for t in range(T):
        # For each segment, adjust endpoints in 'out' based on:
        # - original positions at frame t for direction
        # - standardized anchor position from 'out' if available
        for (kp1, kp2), anchor_name in BODY_25_SKELETON:
            key = (kp1, kp2)
            if key not in median_len:
                continue
            L = median_len[key]

            # Skip if missing original data for this frame
            if not (_has_kp(kp1) and _has_kp(kp2)):
                continue

            p1o = orig.loc[t, [f"{kp1}_x", f"{kp1}_y", f"{kp1}_z"]].to_numpy(dtype=float)
            p2o = orig.loc[t, [f"{kp2}_x", f"{kp2}_y", f"{kp2}_z"]].to_numpy(dtype=float)
            if not (np.isfinite(p1o).all() and np.isfinite(p2o).all()):
                continue

            # Decide anchor behavior
            if anchor_name is None:
                # Anchor at original midpoint, move BOTH endpoints
                v = p2o - p1o
                norm = np.linalg.norm(v)
                if norm < eps:
                    continue
                u = v / norm
                center = 0.5 * (p1o + p2o)
                half = 0.5 * L

                p1n = center - u * half
                p2n = center + u * half

                # Write standardized positions into 'out'
                out.at[t, f"{kp1}_x"] = p1n[0]
                out.at[t, f"{kp1}_y"] = p1n[1]
                out.at[t, f"{kp1}_z"] = p1n[2]

                out.at[t, f"{kp2}_x"] = p2n[0]
                out.at[t, f"{kp2}_y"] = p2n[1]
                out.at[t, f"{kp2}_z"] = p2n[2]

            else:
                # One endpoint is anchored at 'anchor_name'; the other is moved
                if not _has_kp(anchor_name):
                    continue

                # Original anchor + moving endpoint for direction
                pa_o = orig.loc[t, [f"{anchor_name}_x", f"{anchor_name}_y", f"{anchor_name}_z"]].to_numpy(dtype=float)

                # Standardized anchor position (if already updated), else original
                pa_n = out.loc[t, [f"{anchor_name}_x", f"{anchor_name}_y", f"{anchor_name}_z"]].to_numpy(dtype=float)
                if not np.isfinite(pa_n).all():
                    pa_n = pa_o

                # Determine which keypoint is the moving endpoint
                if anchor_name == kp1:
                    # anchor = kp1, move kp2
                    pm_o = p2o
                    move_kp = kp2
                elif anchor_name == kp2:
                    # anchor = kp2, move kp1
                    pm_o = p1o
                    move_kp = kp1
                else:
                    # anchor is a third point; move BOTH endpoints relative to it?
                    # To keep semantics simple: we treat vector from anchor to each endpoint
                    # independently and normalize each to maintain their original directions
                    # scaled to match pairwise length only if possible.
                    # But given your skeleton, anchor is always one of kp1/kp2.
                    continue

                v = pm_o - pa_o
                norm = np.linalg.norm(v)
                if norm < eps:
                    continue
                u = v / norm

                pm_n = pa_n + u * L

                # Write standardized moving endpoint
                out.at[t, f"{move_kp}_x"] = pm_n[0]
                out.at[t, f"{move_kp}_y"] = pm_n[1]
                out.at[t, f"{move_kp}_z"] = pm_n[2]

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
                       robot_path: str = None,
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

    if start_frame is not None:
        start = start_frame
    else:
        start = 0
    if end_frame is not None and end_frame > start:
        end = end_frame
    else:
        end = len(df)
    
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
    standard_df = _standardize(out_df, robot_path)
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
    ap.add_argument("--robot_path", type=str, default=None,
                help="The path to the humanoid robot.")
    args = ap.parse_args()
    convert_to_body_25(args.input, args.config, args.output,
                       skeleton_dir=args.skeleton_dir,
                       start_frame=args.start_frame,
                       end_frame=args.end_frame,
                       robot_path=args.robot_path)


if __name__ == "__main__":
    main()