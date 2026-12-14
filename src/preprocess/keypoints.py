#!/usr/bin/env python3
"""
Converts any input data CSV into the configured keypoint format for retargeting.

- Input:
    * CSV with arbitrary column names.
    * PipelineConfig or YAML config path (specifying `format`, mappings, etc.).
- Output:
    * CSV with columns: time | <kp>_x | <kp>_y | <kp>_z for the format's keypoints.
    * Standardized CSV (*_standard.csv) enforcing constant median segment lengths.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.config import PipelineConfig, load_config
from src.io.keypoints import median_pair_distance

logger = logging.getLogger(__name__)


def _get_series(df: pd.DataFrame, name: Optional[str], T: int) -> np.ndarray:
    """Return a float array from df[name]; NaNs if name missing/None."""
    if not name or name not in df.columns:
        return np.full(T, np.nan, dtype=float)
    return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)


def _standardize(
    df: pd.DataFrame,
    skeleton: List[Tuple[Tuple[str, str], Optional[str]]],
    eps: float = 1e-12,
) -> pd.DataFrame:
    """Standardize skeleton segment lengths to dataset medians while preserving directions."""
    out = df.copy()
    if not skeleton:
        return out
    orig = df

    def _has_kp(kp: str) -> bool:
        return all(f"{kp}_{ax}" in orig.columns for ax in ("x", "y", "z"))

    median_len: Dict[Tuple[str, str], float] = {}
    for (kp1, kp2), _anchor in skeleton:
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

    T = len(orig)
    for t in range(T):
        for (kp1, kp2), anchor_name in skeleton:
            key = (kp1, kp2)
            if key not in median_len or not (_has_kp(kp1) and _has_kp(kp2)):
                continue
            L = median_len[key]

            p1o = orig.loc[t, [f"{kp1}_x", f"{kp1}_y", f"{kp1}_z"]].to_numpy(dtype=float)
            p2o = orig.loc[t, [f"{kp2}_x", f"{kp2}_y", f"{kp2}_z"]].to_numpy(dtype=float)
            if not (np.isfinite(p1o).all() and np.isfinite(p2o).all()):
                continue

            if anchor_name is None:
                v = p2o - p1o
                norm = np.linalg.norm(v)
                if norm < eps:
                    continue
                u = v / norm
                center = 0.5 * (p1o + p2o)
                half = 0.5 * L
                p1n = center - u * half
                p2n = center + u * half
                for ax_idx, ax in enumerate(("x", "y", "z")):
                    out.at[t, f"{kp1}_{ax}"] = p1n[ax_idx]
                    out.at[t, f"{kp2}_{ax}"] = p2n[ax_idx]
            else:
                if not _has_kp(anchor_name):
                    continue
                pa_o = orig.loc[t, [f"{anchor_name}_x", f"{anchor_name}_y", f"{anchor_name}_z"]].to_numpy(dtype=float)
                pa_n = out.loc[t, [f"{anchor_name}_x", f"{anchor_name}_y", f"{anchor_name}_z"]].to_numpy(dtype=float)
                if not np.isfinite(pa_n).all():
                    pa_n = pa_o

                if anchor_name == kp1:
                    pm_o, move_kp = p2o, kp2
                elif anchor_name == kp2:
                    pm_o, move_kp = p1o, kp1
                else:
                    continue

                v = pm_o - pa_o
                norm = np.linalg.norm(v)
                if norm < eps:
                    continue
                pm_n = pa_n + (v / norm) * L
                for ax_idx, ax in enumerate(("x", "y", "z")):
                    out.at[t, f"{move_kp}_{ax}"] = pm_n[ax_idx]

    return out


def _median_bone_lengths(
    df: pd.DataFrame,
    pairs: List[Tuple[str, str]],
    prefix: str,
) -> Dict[str, float]:
    """Compute median distances for each (A, B) pair across all frames, NaN-robust."""
    return {
        f"{a}-{b}": median_pair_distance(df, a, b, prefix=prefix, strict=False)
        for a, b in pairs
    }


def _save_skeleton_json(
    df: pd.DataFrame,
    out_path: str,
    pairs: List[Tuple[str, str]],
    format_name: str,
    prefix: str,
    units: str = "meters",
) -> None:
    bones = _median_bone_lengths(df, pairs, prefix=prefix)
    payload = {
        "meta": {
            "units": units,
            "num_frames": int(len(df)),
            "format": format_name,
            "missing_pairs": [k for k, v in bones.items() if not np.isfinite(v)],
        },
        "median_bone_lengths": bones,
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def preprocess_keypoints(
    input_name: str,
    config: Union[str, PipelineConfig],
    output_name: str,
    start_frame: Optional[int] = None,
    end_frame: Optional[int] = None,
    skeleton_dir: Optional[str] = None,
) -> None:
    """Map raw CSV keypoints into the configured FormatSpec and write standardized outputs."""
    cfg = load_config(config) if isinstance(config, str) else config
    fmt = cfg.format_spec

    try:
        df = pd.read_csv(input_name)
    except FileNotFoundError:
        logger.error("Input CSV not found: %s", input_name)
        raise

    start = start_frame if start_frame is not None else 0
    end = end_frame if (end_frame is not None and end_frame > start) else len(df)
    df = df.iloc[start:end].reset_index(drop=True)
    T = len(df)

    if cfg.ignore_columns:
        keep_mask = [i for i in range(df.shape[1]) if i not in cfg.ignore_columns]
        df = df.iloc[:, keep_mask]

    if cfg.ignore_rows:
        df = df.drop(index=cfg.ignore_rows).reset_index(drop=True)
        T = len(df)

    timestep = np.arange(T, dtype=float) * cfg.timestep
    units_to_meters = cfg.units_to_meters

    kp_xyz: Dict[str, Dict[str, np.ndarray]] = {
        kp: {"x": np.full(T, np.nan), "y": np.full(T, np.nan), "z": np.full(T, np.nan)}
        for kp in fmt.keypoints
    }

    column_map = fmt.input_column_map()
    for kp, spec in column_map.items():
        if kp not in kp_xyz:
            continue
        for ax in ("x", "y", "z"):
            kp_xyz[kp][ax] = _get_series(df, spec.get(ax), T) * units_to_meters

    for kp, spec in fmt.interpolate_mapping.items():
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

    out_cols: List[str] = ["time"]
    out_data: Dict[str, np.ndarray] = {"time": timestep}
    for kp in fmt.keypoints:
        for ax in ("x", "y", "z"):
            col = f"{kp}_{ax}"
            out_data[col] = kp_xyz[kp][ax]
            out_cols.append(col)

    os.makedirs(os.path.dirname(output_name) or ".", exist_ok=True)
    out_df = pd.DataFrame(out_data, columns=out_cols)
    out_df.to_csv(output_name, index=False)

    if skeleton_dir:
        _save_skeleton_json(
            out_df,
            os.path.join(skeleton_dir, "original.json"),
            fmt.pairs,
            format_name=fmt.name,
            prefix=fmt.site_prefix,
        )

    stem = os.path.splitext(output_name)[0]
    standard_df = _standardize(out_df, fmt.skeleton_tuples)
    standard_path = f"{stem}_standard.csv"
    standard_df.to_csv(standard_path, index=False)
    logger.debug("Preprocessed %d frames (%d keypoints) -> %s", T, len(fmt.keypoints), standard_path)

    if skeleton_dir:
        _save_skeleton_json(
            standard_df,
            os.path.join(skeleton_dir, "standard.json"),
            fmt.pairs,
            format_name=fmt.name,
            prefix=fmt.site_prefix,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to input CSV")
    ap.add_argument("--config", required=True, help="Path to YAML config")
    ap.add_argument("--output", required=True, help="Path to output standardized CSV")
    ap.add_argument("--skeleton-dir", required=False, default=None)
    ap.add_argument("--start-frame", type=int, default=None)
    ap.add_argument("--end-frame", type=int, default=None)
    args = ap.parse_args()
    preprocess_keypoints(
        args.input,
        args.config,
        args.output,
        skeleton_dir=args.skeleton_dir,
        start_frame=args.start_frame,
        end_frame=args.end_frame,
    )


if __name__ == "__main__":
    main()
