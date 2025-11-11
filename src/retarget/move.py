import os
import re
import time
import numpy as np
import pandas as pd
import mujoco
from mujoco import viewer
import imageio.v2 as imageio  # for GIF/MP4 writing

from src.envs.simulate import MIMoSimulateEnv as Env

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

def retarget_and_render(
    scene_xml_path: str,
    csv_path: str,
    out_path: str | None = None,      # None → on-screen passive viewer; else write GIF/MP4
    camera: str | None = None,        # camera name in XML for offscreen; None = free cam
    fps: float = 30.0,
    width: int = 1280,
    height: int = 720,
    use_orientation: bool = True,
    site_subset: list[str] | None = None,
    steps_per_frame: int = 1,
    steps_init: int = 10,
    realtime: bool = False,           # only used in viewer mode
    is_robot: bool = False,
):
    """
    Drive welded+baked mocaps from a BODY_25 CSV and visualize.
    - If out_path is None: opens a passive viewer and plays (call v.sync()).
    - If out_path is not None: offscreen render to GIF/MP4 (requires imageio; MP4 needs imageio-ffmpeg).
    """
    # init env (mocaps already aligned from XML)
    if is_robot:
        model = mujoco.MjModel.from_xml_path(os.path.abspath(scene_xml_path))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
    else:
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
        if (site_subset is None) or (short in site_subset):
            targets.append((short, midx))
    targets.sort()
    if not targets:
        print("[warn] no mocap bodies with prefix 'mocap_' found.")
        if not is_robot:
            env.close()
        return

    # data
    df = pd.read_csv(csv_path)
    dt = 1.0 / float(max(1.0, fps))
    specs = _default_orientation_specs() if use_orientation else {}

    if out_path is None:
        # -------- viewer mode (on-screen) --------
        with viewer.launch_passive(model, data) as v:
            for _, row in df.iterrows():
                for short, midx in targets:
                    p = _row_xyz(row, short)
                    if np.isfinite(p).all():
                        data.mocap_pos[midx] = p
                    if use_orientation:
                        q = _quat_from_specs(row, short, specs)
                        if q is not None:
                            data.mocap_quat[midx] = q

                for _ in range(max(1, int(steps_per_frame))):
                    mujoco.mj_step(model, data)

                v.sync()
                if not v.is_running():
                    break
                if realtime:
                    time.sleep(dt)
        if not is_robot:
            env.close()
        return

    # -------- offscreen mode (to GIF/MP4) --------
    renderer = mujoco.Renderer(model, width=width, height=height)
    # pick camera id if provided
    cam_id = -1
    if camera is not None:
        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)

    frames = []
    for row_idx, row in df.iterrows():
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

        if cam_id >= 0:
            renderer.update_scene(data, camera=camera)
        else:
            renderer.update_scene(data)
        rgb = renderer.render()
        frames.append(rgb.copy())

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    ext = os.path.splitext(out_path)[1].lower()
    if ext == ".mp4":
        # needs: pip install imageio-ffmpeg
        imageio.mimsave(out_path, frames, fps=fps, codec="libx264", quality=8)
    else:
        imageio.mimsave(out_path, frames, fps=fps)
    print(f"[OK] wrote video → {out_path}")
    if not is_robot:
        env.close()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Drive motion from CSV.")
    ap.add_argument("--scene", required=True, help="Path to base MJCF scene (XML).")
    ap.add_argument("--data", required=True, help="Path to CSV with motion data.")
    ap.add_argument("--output", help="Path to output video.")
    ap.add_argument("--camera", default=None, help="Camera name in XML for offscreen render.")
    ap.add_argument("--fps", type=float, default=30.0, help="Frames per second")
    ap.add_argument("--width", type=int, default=500, help="Width for offscreen render")
    ap.add_argument("--height", type=int, default=500, help="Height for offscreen render")
    ap.add_argument("--steps_per_frame", type=int, default=1, help="How many physics steps per frame.")
    ap.add_argument("--steps_init", type=int, default=10, help="How many physics steps at .")
    ap.add_argument("--is_robot", action="store_true", help="Use of humanoid robot instead of MIMo.")
    args = ap.parse_args()

    retarget_and_render(
        scene_xml_path=args.scene,
        csv_path=args.data,
        out_path=args.output,
        fps=args.fps,
        camera=args.camera,
        width=args.width,
        height=args.height,
        use_orientation=False,       # recommended for welded rigs
        site_subset=None,           # or e.g. ["MidHip","MidShoulder","LShoulder","LElbow","LWrist"]
        realtime=True,              # set True to pace wall-clock
        steps_per_frame=args.steps_per_frame,          # raise (e.g. 2–5) if the sim is stiff
        steps_init=args.steps_init,          # raise (e.g. 2–5) if the sim is stiff
        is_robot=args.is_robot,
    )
