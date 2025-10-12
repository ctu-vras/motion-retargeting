import json
import io
import copy
import numpy as np
import xml.etree.ElementTree as ET
import mujoco
import yaml
import os
import shutil
import argparse
from tqdm import tqdm

from mimoEnv.envs.mimo_env import MIMoEnv
from mimoGrowth.growth import adjust_mimo_to_age
from mimoGrowth.scene import delete_growth_scene

targets = [
    {
        "name": "eye_eye",
        "kp_a": "BODY_25:LEye",
        "kp_b": "BODY_25:REye",
        "geoms": [("head",0)],
    },
    {
        "name": "shoulder_shoulder",
        "kp_a": "BODY_25:LShoulder",
        "kp_b": "BODY_25:RShoulder",
        "geoms": [("ub1",1), ("ub2",1), ("ub3",1),],
    },
    {
        "name": "shoulder_elbow",
        "kp_a": "BODY_25:LShoulder",
        "kp_b": "BODY_25:LElbow",
        "geoms": [("left_uarm1",1)],
    },
    {
        "name": "elbow_wrist",
        "kp_a": "BODY_25:LElbow",
        "kp_b": "BODY_25:LWrist",
        "geoms": [("left_larm",1)],
    },
    {
        "name": "neck_hip",
        "kp_a": "BODY_25:Neck",
        "kp_b": "BODY_25:MidHip",
        "geoms": [("lb",0), ("cb",0), ("ub1",0), ("ub2",0), ("ub3",0),],
    },
    {
        "name": "hip_hip",
        "kp_a": "BODY_25:LHip",
        "kp_b": "BODY_25:RHip",
        "geoms": [("lb",1), ("cb",1), ("ub1",0)],
    },
    {
        "name": "hip_knee",
        "kp_a": "BODY_25:LHip",
        "kp_b": "BODY_25:LKnee",
        "geoms": [("geom:left_upper_leg1",1)],
    },
    {
        "name": "knee_ankle",
        "kp_a": "BODY_25:LHip",
        "kp_b": "BODY_25:LKnee",
        "geoms": [("geom:left_lower_leg1",1),("geom:left_lower_leg2",1)],
    },
]

# ---------- Simulation environment ----------

class MIMoGrowthEnv(MIMoEnv):
    def __init__(self, scene):
        super().__init__(scene, age=None)
    def is_failure(self, achieved_goal, desired_goal):
        return False
    def is_truncated(self):
        return False
    def sample_goal(self):
        return np.zeros((0,))
    def get_achieved_goal(self):
        return np.zeros((0,))
    def reset_model(self):
        self.set_state(self.init_qpos, self.init_qvel)
        return self._get_obs()


# ---------- MJCF geom helpers ----------

def _geom_size(geom_el: ET.Element, idx: int) -> float | None:
    """Return target geom size"""
    parts = [float(x) for x in geom_el.attrib["size"].split()]
    return float(parts[idx])

def _set_geom_axis_length(geom_el: ET.Element, new_len: float) -> None:
    """
    Set axial length to new_len
    """
    new_len = max(float(new_len), 1e-9)
    parts = [float(x) for x in geom_el.attrib["size"].split()]
    if len(parts) >= 2:
        parts[1] = new_len / 2.0
        geom_el.set("size", " ".join(f"{x:.8g}" for x in parts))


# ---------- Core fitting routine ----------

def fit_distance_to_geom_size(
    scene_xml_path: str,
    base_age: float,
    targets: list[dict],
    size_range: tuple[float, float],
    n_samples: int,
    out_json_path: str,
):
    """
    Fit linear relation between keypoint (site) distance and geom size.

    Args:
      scene_xml_path: path to base MJCF scene (XML).
      base_age: age to use for base MIMo.
      targets: list of dicts, each like:
        {
          "name": "upper_arm_l",                   # identifier in output
          "kp_a": "BODY_25_LShoulder",             # site name A
          "kp_b": "BODY_25_LElbow",                # site name B
          "geoms": ["geom_upper_arm_l"],           # one or more geom names to resize together
        }
      size_range: (lo, hi) in multiplicative scale.
      n_samples: number of size values to sweep.
      out_json_path: where to write the JSON with fit params + samples.

    Output JSON schema (per target):
      {
        "samples": [{"size": s, "distance": d}, ...],
        "fit": {"a": a, "b": b, "r2": r2},                     # distance ≈ a*size + b
        "inverse_fit": {"a": ai, "b": bi, "r2": r2_inv},       # size ≈ ai*distance + bi
        "geom_original_lengths": {"geom_name": L0, ...}
      }
    """

    # Create base scene with target age
    growth_scene = adjust_mimo_to_age(base_age, scene_xml_path)
    base_xml_path = f'assets/calibration/base.xml'
    shutil.copyfile(growth_scene, base_xml_path)
    delete_growth_scene(growth_scene)

    # Load base scene and keep tree
    base_tree = ET.parse(base_xml_path)
    base_root = base_tree.getroot()

    # Cache original sizes
    base_sizes = {}
    for g in base_root.findall(".//geom"):
        name = g.get("name")
        if (not name):
            continue
        size = g.get("size")
        for i, s in enumerate(size.split()):
            base_sizes[name,i] = float(s) 
    
    results = {}

    for tgt in tqdm(targets):
        name = tgt["name"]
        kp_a = tgt["kp_a"]
        kp_b = tgt["kp_b"]
        geoms = list(tgt["geoms"])
        geom_names = [g[0] for g in geoms]
        geom_idxs = [g[1] for g in geoms]

        # Prepare per-target base sizes
        geom_base_sizes = {g: base_sizes.get((g,i), None) for g,i in zip(geom_names, geom_idxs)}
        if any(L0 is None or L0 <= 0 for L0 in geom_base_sizes.values()):
            raise ValueError(f"[{name}] scale mode needs valid original lengths for all geoms: {geom_base_sizes}")

        lo, hi = map(float, size_range)
        sample_ratios = np.linspace(lo, hi, int(n_samples))
        sample_dists = np.zeros_like(sample_ratios)

        for num,ratio in enumerate(sample_ratios):
                        
            custom_sizes = {}
            for (geom_name, idx) in zip(geom_names, geom_idxs):
                custom_sizes[(geom_name, idx)] = geom_base_sizes[geom_name] * ratio
            
            new_scene = adjust_mimo_to_age(
                base_age,
                os.path.abspath(scene_xml_path),
                custom_sizes
            )

            env = MIMoGrowthEnv(new_scene)
            obs,info = env.reset()
            sample_dists[num] = np.linalg.norm(
                env.data.site(kp_a).xpos - env.data.site(kp_b).xpos
            )

            env.close()
            del env
            delete_growth_scene(new_scene)

        a, b = np.polyfit(sample_dists, sample_ratios, 1)
        pred_ratios = a * sample_dists + b
        r2 = 1.0 - np.sum((sample_ratios - pred_ratios) ** 2) / np.sum((sample_ratios - np.mean(sample_ratios)) ** 2 + 1e-12)

        results[name] = {
            #"samples": [{"ratio": float(s), "distance": float(d)} for s, d in zip(sample_ratios, sample_dists)],
            "fit": {"a": float(a), "b": float(b), "r2": float(r2)},
            "geom_original_sizes": {g: (None if L0 is None else float(L0)) for g, L0 in geom_base_sizes.items()},
            "geom_names": geom_names,
            "geom_idxs": geom_idxs,
            "kp_a": kp_a,
            "kp_b": kp_b,
            #"range": [float(lo), float(hi)],
        }

    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[OK] wrote fit parameters → {out_json_path}")

if __name__ == "__main__":

    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1", choices=["v1","v2"])
    ap.add_argument("--age", type=str, default=6.0, help="Age for base MIMo") 
    ap.add_argument("--output", type=str, default="assets/calibration/calibration.json")
    args = ap.parse_args()

    fit_distance_to_geom_size(
        scene_xml_path="assets/scenes/calibration_v1.xml", 
        base_age=3.0,
        targets=targets,
        size_range=(0.5, 2),      # relative to default MIMo of that age
        n_samples=5,
        out_json_path="assets/calibration/v1.json",
    )
