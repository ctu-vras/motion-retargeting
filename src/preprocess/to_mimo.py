#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Initialize MIMo at a given age, measure Neck<->MidHip distance, and (optionally)
standardize BODY_25 keypoints to match that distance.

Usage examples:
  # 1) Just measure distance for a given age
  python standardize_by_age.py \
      --scene assets/scenes/v1/calibration.xml \
      --age 7

  # 2) Standardize keypoints in keypoints.json and write to out.json
  python standardize_by_age.py \
      --scene assets/scenes/v1/calibration.xml \
      --age 7 \
      --keypoints-in data/baby_kp.json \
      --keypoints-out data/baby_kp_std.json \
      --pivot MidHip
"""

import argparse
import json
import os
from typing import Dict, List

import numpy as np

# Project-specific deps (same as your existing calibration flow)
from src.envs.growth import MIMoGrowthEnv
from mimoGrowth.growth import adjust_mimo_to_age
from mimoGrowth.scene import delete_growth_scene


# ------------------------ Core measurement ------------------------ #

def measure_neck_midhip(scene_xml_path: str, age_months: int | float) -> float:
    """
    Build a growth-adjusted MIMo scene for the given age and return the
    Euclidean distance between BODY_25:MidHip and BODY_25:Neck (in meters).
    """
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


# ------------------------ Standardization ------------------------ #

def _as_array(v) -> np.ndarray:
    a = np.asarray(v, dtype=float)
    if a.ndim != 1 or a.shape[0] not in (2, 3):
        raise ValueError(f"Keypoint must be 2D or 3D vector, got shape {a.shape}")
    return a

def standardize_keypoints_to_age(
    keypoints_xyz: Dict[str, List[float] | np.ndarray],
    age_months: int | float,
    scene_xml_path: str,
    pivot: str = "MidHip",
) -> Dict[str, np.ndarray]:
    """
    Scale BODY_25 keypoints so that ‖Neck - MidHip‖ equals the MIMo distance
    at `age_months`. Works for 2D or 3D coordinates.

    Args:
      keypoints_xyz: dict "BODY_25 name" -> [x,y,(z)]
      age_months: infant/MIMo age
      scene_xml_path: base MJCF scene used for growth
      pivot: name of keypoint to keep fixed while scaling (default: MidHip)

    Returns:
      New dict with same keys, scaled coordinates as np.ndarray.
    """
    if "MidHip" not in keypoints_xyz or "Neck" not in keypoints_xyz:
        raise KeyError("Keypoints must include 'MidHip' and 'Neck' entries.")

    p_midhip = _as_array(keypoints_xyz["MidHip"])
    p_neck   = _as_array(keypoints_xyz["Neck"])

    if p_midhip.shape[0] != p_neck.shape[0]:
        raise ValueError("MidHip and Neck dimensionality must match (both 2D or both 3D).")

    input_dist = float(np.linalg.norm(p_neck - p_midhip))
    if input_dist <= 1e-12:
        # Degenerate input; return a copy without scaling
        return {k: _as_array(v).copy() for k, v in keypoints_xyz.items()}

    target_dist = measure_neck_midhip(scene_xml_path, age_months)
    scale = float(target_dist / input_dist)

    pivot_pt = _as_array(keypoints_xyz.get(pivot, keypoints_xyz["MidHip"]))
    out = {}
    for name, p in keypoints_xyz.items():
        p = _as_array(p)
        if p.shape[0] != pivot_pt.shape[0]:
            raise ValueError(f"Dim mismatch for '{name}': expected {pivot_pt.shape[0]}D.")
        out[name] = pivot_pt + scale * (p - pivot_pt)
    return out


# ------------------------ I/O helpers & CLI ------------------------ #

def load_keypoints_json(path: str) -> Dict[str, np.ndarray]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {k: _as_array(v) for k, v in raw.items()}

def save_keypoints_json(path: str, kp: Dict[str, np.ndarray]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    serializable = {k: v.tolist() for k, v in kp.items()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, type=str,
                    help="Path to base MJCF scene (e.g., assets/scenes/v1/calibration.xml)")
    ap.add_argument("--age", required=True, type=float,
                    help="Infant/MIMo age in months (e.g., 7)")
    ap.add_argument("--keypoints-in", type=str,
                    help="(Optional) JSON with BODY_25 keypoints to standardize")
    ap.add_argument("--keypoints-out", type=str,
                    help="(Optional) Where to write standardized keypoints JSON")
    ap.add_argument("--pivot", type=str, default="MidHip",
                    help="Keypoint name used as scaling pivot (default: MidHip)")
    args = ap.parse_args()

    dist = measure_neck_midhip(args.scene, args.age)
    print(f"MIMo Neck<->MidHip distance at age {args.age:.2f} months: {dist:.6f} m")

    if args.keypoints_in and args.keypoints_out:
        kp = load_keypoints_json(args.keypoints_in)
        kp_std = standardize_keypoints_to_age(kp, args.age, args.scene, pivot=args.pivot)
        save_keypoints_json(args.keypoints_out, kp_std)
        print(f"[OK] standardized keypoints written to: {args.keypoints_out}")

if __name__ == "__main__":
    main()
