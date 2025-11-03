import os
import re
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
import mujoco
from mujoco import viewer
import imageio.v2 as imageio  # for GIF/MP4 writing

from src.envs.retarget import MIMoRetargetEnv as Env
from libs.MIMo.mimoEnv import utils as env_utils
from src.utils import MIMO_GEOMS_TO_TOUCH_REGIONS

# ---------- helpers (same naming as before) ----------

def _build_mocap_index_map(model):
    name_to_idx = {}
    for bid in range(model.nbody):
        midx = model.body_mocapid[bid]
        if midx >= 0:
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
            name_to_idx[name] = int(midx)
    return name_to_idx

def _row_xyz(row, short_name: str):
    # Accept "MidHip_x" or "BODY_25:MidHip_x"
    a = (row.get(f"{short_name}_x"), row.get(f"{short_name}_y"), row.get(f"{short_name}_z"))
    if a[0] is not None and a[1] is not None and a[2] is not None:
        return np.array([float(a[0]), float(a[1]), float(a[2])], dtype=float)
    b = (row.get(f"BODY_25:{short_name}_x"), row.get(f"BODY_25:{short_name}_y"), row.get(f"BODY_25:{short_name}_z"))
    if b[0] is not None and b[1] is not None and b[2] is not None:
        return np.array([float(b[0]), float(b[1]), float(b[2])], dtype=float)
    return np.array([np.nan, np.nan, np.nan], dtype=float)

def _norm(v, eps=1e-12):
    n = float(np.linalg.norm(v))
    return (v / (n + eps)).astype(float), n

def _quat_from_axes(ex, ey, ez):
    R = np.stack([ex, ey, ez], axis=1).astype(np.float64)  # columns are axes
    m9 = R.reshape(9).copy()
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, m9)
    return q

def _default_orientation_specs():
    return {
        "MidHip":       {"primary": ("MidHip","Neck"), "secondary": ("RShoulder","LShoulder")},
        "Neck":  {"primary": ("MidHip","Neck"), "secondary": ("RShoulder","LShoulder")},
        "LShoulder":    {"primary": ("LShoulder","LElbow"),   "secondary": ("LShoulder","RShoulder")},
        "LElbow":       {"primary": ("LElbow","LWrist"),      "secondary": ("LShoulder","LElbow")},
        "LWrist":       {"primary": ("LElbow","LWrist"),      "secondary": ("LShoulder","LElbow")},
        "RShoulder":    {"primary": ("RShoulder","RElbow"),   "secondary": ("RShoulder","LShoulder")},
        "RElbow":       {"primary": ("RElbow","RWrist"),      "secondary": ("RShoulder","RElbow")},
        "RWrist":       {"primary": ("RElbow","RWrist"),      "secondary": ("RElbow","RShoulder")},
        "LHip":         {"primary": ("LHip","LKnee"),         "secondary": ("RHip","LHip")},
        "LKnee":        {"primary": ("LKnee","LAnkle"),       "secondary": ("LHip","LKnee")},
        "LAnkle":       {"primary": ("LKnee","LAnkle"),       "secondary": ("MidHip","Neck")},
        "RHip":         {"primary": ("RHip","RKnee"),         "secondary": ("LHip","RHip")},
        "RKnee":        {"primary": ("RKnee","RAnkle"),       "secondary": ("RHip","RKnee")},
        "RAnkle":       {"primary": ("RKnee","RAnkle"),       "secondary": ("MidHip","MidShoulder")},
        "LEye":         {"primary": ("LEye","REye"),        "secondary": ("Neck","MidHip")},
        "REye":         {"primary": ("REye","LEye"),        "secondary": ("Neck","MidHip")},
    }

def _quat_from_specs(row, name, specs):
    spec = specs.get(name)
    if spec is None:
        return None
    a, b = spec["primary"]; c, d = spec["secondary"]
    pa = _row_xyz(row, a); pb = _row_xyz(row, b)
    pc = _row_xyz(row, c); pd = _row_xyz(row, d)
    if not (np.isfinite(pa).all() and np.isfinite(pb).all() and np.isfinite(pc).all() and np.isfinite(pd).all()):
        return None
    ex, n1 = _norm(pb - pa); sec, n2 = _norm(pd - pc)
    if n1 == 0.0 or n2 == 0.0: return None
    ez, nz = _norm(np.cross(ex, sec))
    if nz == 0.0: return None
    ey, _ = _norm(np.cross(ez, ex))
    return _quat_from_axes(ex, ey, ez)

# ---------- driver + renderer ----------

def retarget(
    scene_xml_path: str,
    csv_path: str,
    out_path: str | None = None,      # None → on-screen passive viewer; else write GIF/MP4
    fps: float = 30.0,
    use_orientation: bool = True,
    ignore_kps: list[str] | None = None,
    steps_per_frame: int = 1,
    steps_init: int = 10,
    realtime: bool = False,           # only used in viewer mode
):
    """
    Drive welded+baked mocaps from a BODY_25 CSV and visualize.
    - If out_path is None: opens a passive viewer and plays (call v.sync()).
    - If out_path is not None: offscreen render to GIF/MP4 (requires imageio; MP4 needs imageio-ffmpeg).
    """
    # init env (mocaps already aligned from XML)
    env = Env(os.path.abspath(scene_xml_path))
    env.reset()
    model, data = env.model, env.data

    # build mocap targets from model
    mocap_name_to_idx = _build_mocap_index_map(model)
    targets = []
    for mname, midx in mocap_name_to_idx.items():
        if not mname.startswith("mocap_"):
            continue
        short = mname.split("BODY_25:")[-1]
        if (ignore_kps is None) or (short not in ignore_kps):
            targets.append((short, midx))
    targets.sort()
    if not targets:
        print("[warn] no mocap bodies with prefix 'mocap_' found.")
        env.close()
        return

    # data
    df = pd.read_csv(csv_path)
    dt = 1.0 / float(max(1.0, fps))
    specs = _default_orientation_specs() if use_orientation else {}

    # Find BODY_25 basenames that have x/y/z in the input (e.g., "MidHip", "LShoulder", …)
    _pat = re.compile(r'^(?:(?:BODY_25:)?)(?P<name>[^_]+)_(?P<axis>[xyz])$')
    _bases = {}
    for c in df.columns:
        m = _pat.match(str(c))
        if not m: 
            continue
        nm = m.group("name")
        _bases.setdefault(nm, set()).add(m.group("axis"))
    body25_names = sorted([nm for nm, axes in _bases.items() if {"x","y","z"}.issubset(axes)])

    # Precompute site ids in the model (skip missing)
    site_ids = {}
    for nm in body25_names:
        full = f"BODY_25:{nm}"
        try:
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, full)
            site_ids[nm] = sid
        except Exception:
            # site doesn't exist in this model; skip it at runtime
            pass

    # Prepare collection
    tracked_rows = []   # list of dicts → DataFrame at the end

    # TODO remove! Detect self-touches with hands
    right_hand_geoms = env_utils.get_geoms_for_body(model, env_utils.get_body_id(model, body_name="right_hand"))
    right_hand_geoms = np.array(right_hand_geoms)
    left_hand_geoms = env_utils.get_geoms_for_body(model, env_utils.get_body_id(model, body_name="left_hand"))
    left_hand_geoms = np.array(left_hand_geoms)
    mimo_bodies = env_utils.get_child_bodies(model, env_utils.get_body_id(model, body_name="hip"))
    mimo_geoms = np.concatenate([np.array(env_utils.get_geoms_for_body(model, body_id)) for body_id in mimo_bodies])
    mimo_geoms = mimo_geoms.astype(int)
    _self_touch_right_hand = np.zeros((len(df),7))
    _self_touch_left_hand = np.zeros((len(df),7))
    touch_regions = np.array(['LeftLeg', 'RightLeg', 'LeftArm', 'RightArm', 'LowerTorso', 'UpperTorso', 'Head'])

    for row_idx, row in tqdm(df.iterrows()):
        for short, midx in targets:
            p = _row_xyz(row, short)
            if np.isfinite(p).all():
                data.mocap_pos[midx] = p
            if use_orientation:
                q = _quat_from_specs(row, short, specs)
                if q is not None:
                    data.mocap_quat[midx] = q

        if row_idx == 0:
            for _ in range(max(1, int(steps_init))):
                mujoco.mj_step(model, data)
        else:
            for _ in range(max(1, int(steps_per_frame))):
                mujoco.mj_step(model, data)

        # TODO remove! Detect self-touches with hands
        contacts = data.contact
        for idx in range(len(contacts.geom1)):
            # Check if hand in contact
            if contacts.geom1[idx] in right_hand_geoms:
                other_geom = contacts.geom2[idx]
                # Check if other geom is in mimo's body and is new contact
                if (other_geom in mimo_geoms) and (other_geom not in _self_touch_right_hand):
                    # Add to list of contacts
                    other_geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other_geom)
                    touched_region = MIMO_GEOMS_TO_TOUCH_REGIONS[other_geom_name]
                    _self_touch_right_hand[row_idx,np.where(touched_region==touch_regions)[0][0]] = 1
            elif contacts.geom2[idx] in right_hand_geoms:
                other_geom = contacts.geom1[idx]
                if (other_geom in mimo_geoms) and (other_geom not in _self_touch_right_hand):
                    other_geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other_geom)
                    touched_region = MIMO_GEOMS_TO_TOUCH_REGIONS[other_geom_name]
                    _self_touch_right_hand[row_idx,np.where(touched_region==touch_regions)[0][0]] = 1
            elif contacts.geom1[idx] in left_hand_geoms:
                other_geom = contacts.geom2[idx]
                if (other_geom in mimo_geoms) and (other_geom not in _self_touch_left_hand):
                    other_geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other_geom)
                    touched_region = MIMO_GEOMS_TO_TOUCH_REGIONS[other_geom_name]
                    _self_touch_left_hand[row_idx,np.where(touched_region==touch_regions)[0][0]] = 1
            elif contacts.geom2[idx] in left_hand_geoms:
                other_geom = contacts.geom1[idx]
                if (other_geom in mimo_geoms) and (other_geom not in _self_touch_left_hand):
                    other_geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, other_geom)
                    touched_region = MIMO_GEOMS_TO_TOUCH_REGIONS[other_geom_name]
                    
                    #TODO remove
                    print(other_geom)
                    print(other_geom_name)
                    print(touched_region)
                    print(np.where(touched_region==touch_regions))
                    
                    _self_touch_left_hand[row_idx,np.where(touched_region==touch_regions)[0][0]] = 1

        
    left_touches_df = pd.DataFrame(_self_touch_left_hand, columns=touch_regions, index=df.index)
    right_touches_df = pd.DataFrame(_self_touch_right_hand, columns=touch_regions, index=df.index)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    left_touches_df.to_csv(out_path.replace(".csv","_left.csv"), index=False)
    right_touches_df.to_csv(out_path.replace(".csv","_right.csv"), index=False)
    print(f"[OK] wrote touches → {out_path}")        

    env.close()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Drive motion from CSV.")
    ap.add_argument("--scene", required=True, help="Path to base MJCF scene (XML).")
    ap.add_argument("--data", required=True, help="Path to CSV with motion data.")
    ap.add_argument("--output", help="Path to output video.")
    ap.add_argument("--ignore_kps", nargs="*", help="Names of keypoints to ignore.")
    ap.add_argument("--fps", type=float, default=30.0, help="Frames per second")
    ap.add_argument("--steps_per_frame", type=int, default=1, help="How many physics steps per frame.")
    ap.add_argument("--steps_init", type=int, default=10, help="How many physics steps at .")
    args = ap.parse_args()

    retarget(
        scene_xml_path=args.scene,
        csv_path=args.data,
        out_path=args.output,
        fps=args.fps,          
        use_orientation=False,       # recommended for welded rigs
        ignore_kps=None,            # e.g. ["LEar", "REar"] 
        realtime=True,              # set True to pace wall-clock
        steps_per_frame=args.steps_per_frame,          # raise (e.g. 2–5) if the sim is stiff
        steps_init=args.steps_init,          # raise (e.g. 2–5) if the sim is stiff
    )
