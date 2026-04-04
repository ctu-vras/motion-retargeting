import os
import re
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
import mujoco
from mujoco import viewer
import imageio.v2 as imageio

from src.envs.retarget import MIMoRetargetEnv as Env

def _build_mocap_index_map(model):
    name_to_idx = {}
    for bid in range(model.nbody):
        midx = model.body_mocapid[bid]
        if midx >= 0:
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
            name_to_idx[name] = int(midx)
    return name_to_idx

def _row_xyz(row, short_name: str):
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
    R = np.stack([ex, ey, ez], axis=1).astype(np.float64)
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

def retarget(
    scene_xml_path: str,
    csv_path: str,
    out_path: str | None = None,     
    fps: float = 30.0,
    use_orientation: bool = True,
    ignore_kps: list[str] | None = None,
    steps_per_frame: int = 1,
    steps_init: int = 10,
    realtime: bool = False,          
):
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
        print("No mocap bodies with prefix 'mocap_' found.")
        env.close()
        return

    # data
    df = pd.read_csv(csv_path)
    dt = 1.0 / float(max(1.0, fps))
    specs = _default_orientation_specs() if use_orientation else {}

    _pat = re.compile(r'^(?:(?:BODY_25:)?)(?P<name>[^_]+)_(?P<axis>[xyz])$')
    _bases = {}
    for c in df.columns:
        m = _pat.match(str(c))
        if not m: 
            continue
        nm = m.group("name")
        _bases.setdefault(nm, set()).add(m.group("axis"))
    body25_names = sorted([nm for nm, axes in _bases.items() if {"x","y","z"}.issubset(axes)])

    site_ids = {}
    for nm in body25_names:
        full = f"BODY_25:{nm}"
        try:
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, full)
            site_ids[nm] = sid
        except Exception:
            # site doesn't exist in this model; skip it at runtime
            pass

    tracked_rows = []
    tracked_qpos = np.zeros((len(df),len(data.qpos)))

    for row_idx, row in tqdm(df.iterrows()):
        for short, midx in targets:
            p = _row_xyz(row, short)
            if np.isfinite(p).all():
                data.mocap_pos[midx] = p
            if use_orientation:
                q = _quat_from_specs(row, short, specs)
                if q is not None:
                    data.mocap_quat[midx] = q

        qpos = data.qpos.copy()
        if row_idx == 0:
            for _ in range(max(1, int(steps_init))):
                mujoco.mj_step(model, data)
                if not np.any(np.abs(data.qpos - qpos) > 0.01):
                    break
        else:
            for _ in range(max(1, int(steps_per_frame))):
                mujoco.mj_step(model, data)
                if not np.any(np.abs(data.qpos - qpos) > 0.01):
                    break
        qpos = data.qpos.copy()
                
        
        row_out = {}
        for nm in body25_names:
            colx = (f"{nm}_x")
            coly = (f"{nm}_y")
            colz = (f"{nm}_z")

            sid = site_ids.get(nm, None)
            if sid is None:
                row_out[colx] = np.nan; row_out[coly] = np.nan; row_out[colz] = np.nan
                continue

            pos = data.site_xpos[sid]
            row_out[colx] = float(pos[0]); row_out[coly] = float(pos[1]); row_out[colz] = float(pos[2])

        tracked_rows.append(row_out)
        tracked_qpos[row_idx] = data.qpos.copy()

    # Save tracked keypoints in the same format as the input data
    tracked_df = pd.DataFrame(tracked_rows)
    tracked_df["time"] = df["time"].values

    ordered_cols = [c for c in df.columns if c in tracked_df.columns]
    remaining    = [c for c in tracked_df.columns if c not in ordered_cols]
    tracked_df = tracked_df[ordered_cols + remaining]

    os.makedirs(os.path.dirname(f"{out_path}/keypoints.csv"), exist_ok=True) 
    tracked_df.to_csv(f"{out_path}/keypoints.csv", index=False)

    np.savetxt(f"{out_path}/qpos.csv", tracked_qpos, delimiter=',')

    env.close()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Drive motion from CSV.")
    ap.add_argument("--scene", required=True, help="Path to base MJCF scene (XML).")
    ap.add_argument("--data", required=True, help="Path to CSV with motion data.")
    ap.add_argument("--output", required=True, help="Path to store csvs")
    ap.add_argument("--ignore_kps", nargs="*", help="Names of keypoints to ignore.")
    ap.add_argument("--fps", type=float, default=30.0, help="Frames per second")
    ap.add_argument("--steps_per_frame", type=int, default=10, help="How many physics steps per frame.")
    ap.add_argument("--steps_init", type=int, default=100, help="How many physics steps at .")
    args = ap.parse_args()

    retarget(
        scene_xml_path=args.scene,
        csv_path=args.data,
        out_path=args.output,
        fps=args.fps,          
        use_orientation=False, 
        ignore_kps=None,       
        realtime=True,         
        steps_per_frame=args.steps_per_frame,
        steps_init=args.steps_init,          
    )
