import pandas as pd
import numpy as np
import yaml

from typing import Dict, List, Tuple, Optional

# --- Define BDOY_25 keypoints ---
BODY_25: List[str] = [
    "ear_left", "ear_right", "eye_left", "eye_right", "nose",
    "neck", "shoulder_left", "shoulder_right", "shoulder_mid",
    "elbow_left", "elbow_right", "wrist_left", "wrist_right", "hand_left", "hand_right",
    "spine", "hip_left", "hip_right", "hip_mid",
    "knee_left", "knee_right", "ankle_left", "ankle_right", "foot_left", "foot_right",
]  # 25 items

# --- Define BODY_25 keypoint pairs for visualizations ---
BODY_25_PAIRS: List[Tuple[str,str]] = [
    ("ear_left","eye_left"), ("eye_left","nose"),
    ("ear_right","eye_right"), ("eye_right","nose"),
    ("nose","neck"), ("neck","shoulder_mid"),
    ("shoulder_left","shoulder_mid"), ("shoulder_right","shoulder_mid"),
    ("shoulder_left","elbow_left"), ("elbow_left","wrist_left"), ("wrist_left","hand_left"),
    ("shoulder_right","elbow_right"), ("elbow_right","wrist_right"), ("wrist_right","hand_right"),
    ("shoulder_mid","spine"), ("spine","hip_mid"),
    ("hip_left","hip_mid"), ("hip_right","hip_mid"),
    ("hip_left","knee_left"), ("knee_left","ankle_left"), ("ankle_left","foot_left"),
    ("hip_right","knee_right"), ("knee_right","ankle_right"), ("ankle_right","foot_right"),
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

