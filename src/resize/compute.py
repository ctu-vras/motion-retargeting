import json
import math
from typing import Dict, Any, Tuple, List
import numpy as np
import pandas as pd
import os
import shutil

from mimoGrowth.growth import adjust_mimo_to_age
from mimoGrowth.scene import delete_growth_scene

def _extract_xyz(df: pd.DataFrame, kp_name: str) -> np.ndarray:
    """
    CSV columns should be like: <KP>_x, <KP>_y, <KP>_z.
    kp_name can be "BODY_25:LElbow" or "LElbow".
    Returns (T,3) array with NaNs where unavailable.
    """
    base = kp_name.split(":", 1)[-1]
    cols = [f"{base}_x", f"{base}_y", f"{base}_z"]
    if not all(c in df.columns for c in cols):
        # tolerate alternative lower/upper-case keys by trying case-insensitive lookup
        colmap = {c.lower(): c for c in df.columns}
        trycols = [colmap.get(c.lower(), None) for c in cols]
        if not all(tc is not None for tc in trycols):
            raise KeyError(f"Missing keypoint columns for {kp_name}: expected {cols}")
        cols = trycols
    xyz = df[cols].to_numpy(dtype=float, copy=True)
    return xyz


def _median_distance(df: pd.DataFrame, kp_a: str, kp_b: str) -> float:
    A = _extract_xyz(df, kp_a)
    B = _extract_xyz(df, kp_b)
    valid = np.isfinite(A).all(axis=1) & np.isfinite(B).all(axis=1)
    if not np.any(valid):
        raise ValueError(f"No valid rows for distance between {kp_a} and {kp_b}.")
    d = np.linalg.norm(B[valid] - A[valid], axis=1)
    return float(np.nanmedian(d))


def compute_sizes_from_calibration(
    calibration_path: str,
    body25_path: str,
    output_path: str,
    pairs: List[str] | None = None
) -> Dict[str, Any]:
    """
    Using calibration fits (distance = a*size + b) and a BODY_25 CSV,
    compute per-target:
      - median keypoint distance (meters)
      - target 'size' value to set (the calibrated size coordinate)
      - per-geom ratio to apply: new_size / original_size, aligned with 'geom_idxs'
      - a ready-to-apply list of (geom_name, idx, new_value)

    Writes all of it to out_json_path and returns the dict.
    """
    # 1) Load
    df = pd.read_csv(body25_path)
    with open(calibration_path, "r", encoding="utf-8") as f:
        calibration = json.load(f)
    
    custom_sizes: Dict[str, Any] = {}

    for key in calibration.keys():
        calib = calibration[key]
        geom_original_sizes = calib["geom_original_sizes"].values()
        geom_names = calib["geom_names"]
        geom_idxs = calib["geom_idxs"]
        fits = calib["fit"]
        kp_a = calib["kp_a"]
        kp_b = calib["kp_b"]

        # Compute median distance from data
        dist_med = _median_distance(df, kp_a, kp_b)

        # Get size ratio from calibration
        size_ratio = fits["a"] * dist_med + fits["b"]

        # Compute geom sizes and store in custom sizes dictionary
        geom_sizes = {}
        for gidxs, gname, gorig in zip(geom_idxs, geom_names, geom_original_sizes):

            geom_sizes[gname] = gorig * size_ratio
            custom_sizes[gname,gidxs] = geom_sizes[gname]  

    # Convert the custom_sizes dictionary to json_safe format
    json_safe_data = {}
    for key, value in custom_sizes.items():
        # Example: ('head', 0) becomes "head:0"
        string_key = ":".join(map(str, key))
        json_safe_data[string_key] = value

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(json_safe_data, f, indent=4)

    return custom_sizes

def resize_scene(base_age: float, scene_xml_path: str, custom_sizes: Dict[str, Any],
                 output_scene: str):
    os.makedirs(os.path.dirname(output_scene) or ".", exist_ok=True)
    new_scene = adjust_mimo_to_age(
        base_age,
        os.path.abspath(scene_xml_path),
        custom_sizes
    )
    shutil.copyfile(new_scene, output_scene)
    delete_growth_scene(new_scene)

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1", choices=["v1","v2"])
    ap.add_argument("--age", type=float, default=6.0, help="Age for base MIMo") 
    ap.add_argument("--output_sizes", type=str, default="data/test/resized/sizes.json")
    ap.add_argument("--output_scene", type=str, default="data/test/scenes/resized.xml")
    ap.add_argument("--calibration", type=str, default=None, help="List of pairs to resize")
    ap.add_argument("--body25", type=str, default=None, help="CSV with BODY_25 keypoint data")

    args = ap.parse_args()

    custom_sizes = compute_sizes_from_calibration(
        calibration_path=args.calibration,
        body25_path=args.body25,
        output_path=args.output_sizes,
        
    )

    # Save the scene with the custom sizes
    resize_scene(
        base_age=args.age,
        scene_xml_path=f"assets/scenes/{args.version}/calibration.xml", 
        custom_sizes=custom_sizes,
        output_scene=args.output_scene
    )