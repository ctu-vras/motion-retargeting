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

# --- Define BODY_25 skeleton ---
BODY_25_SKELETON: List[Tuple[Tuple[str,str],str]] = [
    (("Neck","MidHip"), "MidHip"),
    (("Nose","Neck"), "Neck"),
    (("LEar","Nose"), "Nose"),  
    (("LEye","Nose"), "Nose"),
    (("REar","Nose"), "Nose"),
    (("REye","Nose"), "Nose"),
    (("LShoulder","Neck"), "Neck"),
    (("LShoulder","LElbow"), "LShoulder"),
    (("LElbow","LWrist"), "LElbow"),
    (("RShoulder","Neck"), "Neck"),
    (("RShoulder","RElbow"), "RShoulder"),
    (("RElbow","RWrist"), "RElbow"),
    (("LHip","MidHip"), "MidHip"),
    (("LHip","LKnee"), "LHip"),
    (("LKnee","LAnkle"), "LKnee"),
    (("LAnkle","LHeel"), "LAnkle"),
    (("LAnkle","LBigToe"), "LAnkle"),
    (("LAnkle","LSmallToe"), "LAnkle"),
    (("RHip","MidHip"), "MidHip"),
    (("RHip","RKnee"), "RHip"),
    (("RKnee","RAnkle"), "RKnee"),
    (("RAnkle","RHeel"), "Rankle"),
    (("RAnkle","RBigToe"), "Rankle"),
    (("RAnkle","RSmallToe"), "Rankle"),
]

MIMO_GEOMS_TO_TOUCH_REGIONS: Dict[str, str] = {
    'lb' : 'LowerTorso',
    'geom:left_upper_leg1' : 'LeftLeg',
    'geom:left_lower_leg1' : 'LeftLeg',
    'geom:left_lower_leg2' : 'LeftLeg',
    'geom:left_foot1' : 'LeftLeg',
    'geom:left_foot2' : 'LeftLeg',
    'geom:left_foot3' : 'LeftLeg',
    'geom:left_toes1' : 'LeftLeg',
    'geom:left_toes2' : 'LeftLeg',
    'geom:right_upper_leg1' : 'RightLeg',
    'geom:right_lower_leg1' : 'RightLeg',
    'geom:right_lower_leg2' : 'RightLeg',
    'geom:right_foot1' : 'RightLeg',
    'geom:right_foot2' : 'RightLeg',
    'geom:right_foot3' : 'RightLeg',
    'geom:right_toes1' : 'RightLeg',
    'geom:right_toes2' : 'RightLeg',
    'cb' : 'LowerTorso',
    'ub1' : 'UpperTorso',
    'ub2' : 'UpperTorso',
    'neck' : 'Head',
    'head' : 'Head',
    'geom:right_eye1' : 'Head',
    'geom:left_eye1' : 'Head',
    'ub3' : 'UpperTorso',
    'left_uarm1' : 'LeftArm',
    'left_larm' : 'LeftArm',
    'geom:left_hand1' : 'LeftArm',
    'geom:left_hand2' : 'LeftArm',
    'geom:left_fingers1' : 'LeftArm',
    'geom:left_fingers2' : 'LeftArm',
    'right_uarm1' : 'RightArm',
    'right_larm' : 'RightArm',
    'geom:right_hand1' : 'RightArm',
    'geom:right_hand2' : 'RightArm',
    'geom:right_fingers1' : 'RightArm',
    'geom:right_fingers2' : 'RightArm',
}

# ---------- IO helpers ----------

def _load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # normalize column names (strip spaces)
    df.columns = [c.strip() for c in df.columns]
    return df

def _load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}
