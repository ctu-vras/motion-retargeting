#!/usr/bin/env python3
"""
Converts any input data CSV into the standardized BODY_25 format for retargeting.

- Input:
    * CSV with arbitrary column names.
    * PipelineConfig or YAML config path.
- Output:
    * CSV with columns: time | <kp>_x | <kp>_y | <kp>_z for the BODY_25 keypoints.
    * Standardized CSV (*_standard.csv) enforcing constant median segment lengths.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
import yaml

from src.config import PipelineConfig, load_config
from src.utils import BODY_25, BODY_25_PAIRS, BODY_25_SKELETON


def _get_series(df: pd.DataFrame, name: Optional[str], T: int) -> np.ndarray:
    """Return a float array from df[name]; NaNs if name missing/None."""
    if not name or name not in df.columns:
        return np.full(T, np.nan, dtype=float)
    return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)

    
def _standardize(df: pd.DataFrame,
                 eps: float = 1e-12) -> pd.DataFrame:
    """
    Standardize skeleton segment lengths based on BODY_25_SKELETON.

    For each segment ((kp1, kp2), anchor_name) in BODY_25_SKELETON:
      - Compute the median distance between kp1 and kp2 over the *original* data.
      - For each frame:
          * Use directions from the original data for that frame.
          * Place keypoints in a new dataframe so that:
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
    out = df.copy()
    orig = df

    # Helper to check kp columns
    def _has_kp(kp: str) -> bool:
        return all(f"{kp}_{ax}" in orig.columns for ax in ("x", "y", "z"))

    # ---- 1) Precompute median lengths per segment from ORIGINAL data ----
    median_len = {}  # ((kp1, kp2)) -> float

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
            med[f"{a}-{b}"] = float("nan") 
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

def convert_to_body_25(
    input_name: str,
    config: Union[str, PipelineConfig],
    output_name: str,
    start_frame: Optional[int] = None,
    end_frame: Optional[int] = None,
    skeleton_dir: Optional[str] = None,
) -> None:
    cfg = load_config(config) if isinstance(config, str) else config

    try:
        df = pd.read_csv(input_name)
    except FileNotFoundError:
        print(f"Could not find input CSV: {input_name}")
        return

    start = start_frame if start_frame is not None else 0
    end = end_frame if (end_frame is not None and end_frame > start) else len(df)

    df = df.iloc[start:end].reset_index(drop=True)
    T = len(df)

    # --- Handle ignores (columns/rows) ---
    if cfg.ignore_columns:
        keep_mask = [i for i in range(df.shape[1]) if i not in cfg.ignore_columns]
        df = df.iloc[:, keep_mask]

    if cfg.ignore_rows:
        df = df.drop(index=cfg.ignore_rows).reset_index(drop=True)
        T = len(df)

    # --- Timebase (constant timestep from config) ---
    timestep = np.arange(T, dtype=float) * cfg.timestep

    # --- Global scale (units -> meters) ---
    units_to_meters = cfg.units_to_meters

    # --- Direct mapping ---
    direct_map = cfg.direct_mapping

    # Prepare per-kp xyz arrays (initialized to NaN)
    kp_xyz: Dict[str, Dict[str, np.ndarray]] = {
        kp: {"x": np.full(T, np.nan), "y": np.full(T, np.nan), "z": np.full(T, np.nan)}
        for kp in BODY_25
    }

    # Fill from direct_mapping where possible
    for kp, spec in direct_map.items():
        if kp not in kp_xyz:
            continue
        x = _get_series(df, spec.get("x"), T)
        y = _get_series(df, spec.get("y"), T)
        z = _get_series(df, spec.get("z"), T)
        kp_xyz[kp]["x"] = x * units_to_meters
        kp_xyz[kp]["y"] = y * units_to_meters
        kp_xyz[kp]["z"] = z * units_to_meters

    # --- Interpolate mapping (linear blend): p = (1-r)*a + r*b ---
    interp_map = cfg.interpolate_mapping
    for kp, spec in interp_map.items():
        if kp not in kp_xyz:
            continue
        a_name = spec.get("a")
        b_name = spec.get("b")
        r = float(spec.get("ratio", 0.5))

        if a_name in kp_xyz and b_name in kp_xyz:
            for ax in ("x", "y", "z"):
                a = kp_xyz[a_name][ax]
                b = kp_xyz[b_name][ax]
                out = (1.0 - r) * a + r * b
                mask = np.isfinite(a) & np.isfinite(b)
                tmp = np.full(T, np.nan, dtype=float)
                tmp[mask] = out[mask]
                kp_xyz[kp][ax] = tmp

    # --- Assemble output DataFrame in canonical column order ---
    out_cols: List[str] = ["time"]
    out_data: Dict[str, np.ndarray] = {"time": timestep}

    for kp in BODY_25:
        out_data[f"{kp}_x"] = kp_xyz[kp]["x"]
        out_data[f"{kp}_y"] = kp_xyz[kp]["y"]
        out_data[f"{kp}_z"] = kp_xyz[kp]["z"]
        out_cols.extend([f"{kp}_x", f"{kp}_y", f"{kp}_z"])

    os.makedirs(os.path.dirname(output_name) or ".", exist_ok=True)
    out_df = pd.DataFrame(out_data, columns=out_cols)
    out_df.to_csv(output_name, index=False)

    if skeleton_dir:
        _save_skeleton_json(out_df, os.path.join(skeleton_dir, "original.json"), BODY_25_PAIRS)

    # --- Standardize ---   # Enforce constant median segment lengths across frames
    stem = os.path.splitext(output_name)[0]
    standard_df = _standardize(out_df)
    standard_df.to_csv(f"{stem}_standard.csv", index=False)

    if skeleton_dir:
        _save_skeleton_json(standard_df, os.path.join(skeleton_dir, "standard.json"), BODY_25_PAIRS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to input CSV")
    ap.add_argument("--config", required=True, help="Path to YAML config")
    ap.add_argument("--output", required=True, help="Path to output BODY_25 CSV")
    ap.add_argument(
        "--skeleton-dir",
        required=False,
        default=None,
        help="If set, write skeleton JSONs with median bone lengths here.",
    )
    ap.add_argument(
        "--start-frame",
        type=int,
        default=None,
        help="First frame (inclusive) to use from input CSV",
    )
    ap.add_argument(
        "--end-frame",
        type=int,
        default=None,
        help="Last frame (exclusive) to use from input CSV",
    )
    args = ap.parse_args()
    convert_to_body_25(
        args.input,
        args.config,
        args.output,
        skeleton_dir=args.skeleton_dir,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
    )


if __name__ == "__main__":
    main()