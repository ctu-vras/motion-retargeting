import pandas as pd
import numpy as np
import yaml
import os
import shutil
import argparse
from typing import Dict, List, Tuple, Optional

from src.utils import _load_csv, _load_yaml
from libs.MIMo.mimoGrowth.growth import adjust_mimo_to_age

#!/usr/bin/env python3
"""
Resizes the MIMo simulator based on the median data keypoints.

- Input:
    * CSV with BODY_25 keypoints.
    * YAML config.
    * Optional: SMIL model of the baby
- Output:
    * XML file with MIMo's model.
- Behavior:
    * Reads age from config to set MIMo's initial body.
    * Extracts body part sizes from median keypoint distances.
    * If SMIL model is provided, computes missing body sizes from it.
    * Applies custom growth to MIMo's body.
"""

def main(csv_path: str, cfg_path: str, out_xml_path: str):
    cfg = _load_yaml(cfg_path)

    # Set the age of MIMo and the path to the MuJoCo scene.
    scene = "libs/MIMo/mimoEnv/assets/reach_scene.xml"
    age: float = cfg.get("age", 6.0)

    '''
    # Provide custom geom sizes.
    custom = {
        # ("left_larm", 1): 0.07,  # Increase the lower arm length.
    }

    # Create a duplicate of your scene that includes MIMo with the specified age.
    growth_scene = adjust_mimo_to_age(age, scene, custom)
    '''
    growth_scene = adjust_mimo_to_age(age, scene)

    # Copy the scene to the output path
    os.makedirs(os.path.dirname(out_xml_path), exist_ok=True)
    shutil.copyfile(growth_scene, out_xml_path)

    print(f"Saved MIMo model to {out_xml_path}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Resize MIMo based on the median data keypoints")
    ap.add_argument("--input", required=True, help="Path to canonicalized BODY_25 CSV")
    ap.add_argument("--config", required=True, help="Path to YAML config")
    ap.add_argument("--output", required=True, help="Path to output MIMo XML")
    args = ap.parse_args()
    main(args.input, args.config, args.output)