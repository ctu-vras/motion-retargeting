import pandas as pd
import numpy as np
import yaml

from typing import Dict, List, Tuple, Optional

from mimoEnv.envs.mimo_env import MIMoEnv

# --- Define BDOY_25 keypoints ---
BODY_25: List[str] = [
    "LEar", "REar", "LEye", "REye", "Nose", 
    "Neck", "LShoulder", "RShoulder", "LElbow", "RElbow", "LWrist", "RWrist",
    "LHip", "RHip", "MidHip", "LKnee", "RKnee", "LAnkle", "RAnkle",
    "LHeel", "RHeel", "LBigToe", "RBigToe", "LSmallToe", "RSmallToe",
]  # 25 items

# --- Define BODY_25 keypoint pairs for visualizations ---
BODY_25_PAIRS: List[Tuple[str,str]] = [
    ("LEar","LEye"), ("LEye","Nose"), ("REar","REye"), ("REye","Nose"),
    ("Nose","Neck"), ("LShoulder","Neck"), ("RShoulder","Neck"), ("Neck","MidHip"),
    ("LShoulder","LElbow"), ("LElbow","LWrist"), ("RShoulder","RElbow"), ("RElbow","RWrist"),
    ("LHip","MidHip"), ("RHip","MidHip"),
    ("LHip","LKnee"), ("LKnee","LAnkle"), ("RHip","RKnee"), ("RKnee","RAnkle"),
    ("LAnkle","LHeel"), ("LAnkle","LBigToe"), ("LAnkle","LSmallToe"),
    ("RAnkle","RHeel"), ("RAnkle","RBigToe"), ("RAnkle","RSmallToe")
]


# ---------- IO helpers ----------

def _load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # normalize column names (strip spaces)
    df.columns = [c.strip() for c in df.columns]
    return df

def _load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}
