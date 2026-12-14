import logging
import os
import numpy as np
import pandas as pd
import mujoco

from src.config import load_config
from src.envs.retarget import MIMoRetargetEnv as Env
from src.formats import load_format
from src.io.keypoints import extract_keypoint_names, row_xyz, strip_prefix
from src.logging_utils import progress_iter, redirect_stdout_to_logger

logger = logging.getLogger(__name__)

def _build_mocap_index_map(model):
    name_to_idx = {}
    for bid in range(model.nbody):
        midx = model.body_mocapid[bid]
        if midx >= 0:
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
            name_to_idx[name] = int(midx)
    return name_to_idx

def _norm(v, eps=1e-12):
    n = float(np.linalg.norm(v))
    return (v / (n + eps)).astype(float), n

def _quat_from_axes(ex, ey, ez):
    R = np.stack([ex, ey, ez], axis=1).astype(np.float64)
    m9 = R.reshape(9).copy()
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, m9)
    return q

def _quat_from_specs(row, name, specs, site_prefix: str = "kp:"):
    spec = specs.get(name)
    if spec is None:
        return None
    a, b = spec["primary"]; c, d = spec["secondary"]
    pa = row_xyz(row, a, prefix=site_prefix); pb = row_xyz(row, b, prefix=site_prefix)
    pc = row_xyz(row, c, prefix=site_prefix); pd = row_xyz(row, d, prefix=site_prefix)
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
    site_prefix: str = "kp:",
    orientation_specs: dict | None = None,
    direct_mapping: dict[str, dict[str, str]] | None = None,
    original_columns: list[str] | None = None,
    locked_joints: dict[str, float] | None = None,
    fps: float = 30.0,
    use_orientation: bool = True,
    ignore_kps: list[str] | None = None,
    steps_per_frame: int = 1,
    steps_init: int = 10,
):
    with redirect_stdout_to_logger(logger):
        env = Env(os.path.abspath(scene_xml_path), locked_joints=locked_joints)
        env.reset()
    model, data = env.model, env.data

    # build mocap targets from model
    mocap_name_to_idx = _build_mocap_index_map(model)
    targets = []
    for mname, midx in mocap_name_to_idx.items():
        if not mname.startswith("mocap_"):
            continue
        short = strip_prefix(mname[len("mocap_"):], prefix=site_prefix)
        if (ignore_kps is None) or (short not in ignore_kps):
            targets.append((short, midx))
    targets.sort()
    if not targets:
        env.close()
        logger.error("No mocap bodies with prefix 'mocap_' found in %s.", scene_xml_path)
        raise RuntimeError(f"No mocap bodies with prefix 'mocap_' found in {scene_xml_path}")
    logger.debug("Tracking %d mocap targets across %s", len(targets), csv_path)

    # data
    df = pd.read_csv(csv_path)
    specs = (orientation_specs or {}) if use_orientation else {}

    kp_names = extract_keypoint_names(df.columns, prefix=site_prefix)
    if direct_mapping:
        orig_set = set(original_columns) if original_columns else None
        output_specs = []
        for kp, spec in direct_mapping.items():
            if kp not in kp_names:
                continue
            cols = (
                spec.get("x") or f"{kp}_x",
                spec.get("y") or f"{kp}_y",
                spec.get("z") or f"{kp}_z",
            )
            if orig_set is not None and not all(c in orig_set for c in cols):
                continue
            output_specs.append((kp, cols))
    else:
        output_specs = [(nm, (f"{nm}_x", f"{nm}_y", f"{nm}_z")) for nm in kp_names]

    site_ids = {}
    for nm, _cols in output_specs:
        full = f"{site_prefix}{nm}"
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, full)
        if sid >= 0:
            site_ids[nm] = sid

    tracked_rows = []
    tracked_qpos = np.zeros((len(df),len(data.qpos)))

    for row_idx, row in progress_iter(df.iterrows(), desc="Retargeting", unit="frame", total=len(df)):
        for short, midx in targets:
            p = row_xyz(row, short, prefix=site_prefix)
            if np.isfinite(p).all():
                data.mocap_pos[midx] = p
            if use_orientation:
                q = _quat_from_specs(row, short, specs, site_prefix=site_prefix)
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
        mujoco.mj_forward(model, data)
                
        
        row_out = {}
        for nm, (colx, coly, colz) in output_specs:
            sid = site_ids.get(nm, None)
            if sid is None:
                row_out[colx] = np.nan; row_out[coly] = np.nan; row_out[colz] = np.nan
                continue

            pos = data.site_xpos[sid]
            row_out[colx] = float(pos[0]); row_out[coly] = float(pos[1]); row_out[colz] = float(pos[2])

        tracked_rows.append(row_out)
        tracked_qpos[row_idx] = data.qpos.copy()

    # Save tracked keypoints matching original mapped column names/suffixes
    tracked_df = pd.DataFrame(tracked_rows)
    if "time" in df.columns and "time" not in tracked_df.columns:
        tracked_df.insert(0, "time", df["time"].values)

    ref_order = original_columns if original_columns else list(df.columns)
    ordered_cols = [c for c in ref_order if c in tracked_df.columns]
    if "time" in tracked_df.columns and "time" not in ordered_cols:
        ordered_cols = ["time", *ordered_cols]
    remaining = [c for c in tracked_df.columns if c not in ordered_cols]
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
    ap.add_argument("--format", default="body25", help="Keypoint format name or YAML path.")
    ap.add_argument("--config", default=None, help="Optional pipeline YAML config for original column mapping.")
    ap.add_argument("--steps_per_frame", type=int, default=100, help="How many physics steps per frame.")
    ap.add_argument("--steps_init", type=int, default=100, help="How many physics steps at initialization.")
    ap.add_argument("--use_orientation", action="store_true", help="Enable orientation targets.")
    args = ap.parse_args()

    cfg = load_config(args.config) if args.config else None
    fmt = cfg.format_spec if cfg else load_format(args.format)
    orig_cols = list(pd.read_csv(cfg.input_file, nrows=0).columns) if cfg and cfg.input_file.is_file() else None
    retarget(
        scene_xml_path=args.scene,
        csv_path=args.data,
        out_path=args.output,
        site_prefix=fmt.site_prefix,
        orientation_specs=fmt.orientation_specs,
        direct_mapping=fmt.input_column_map(),
        original_columns=orig_cols,
        locked_joints=fmt.locked_joints,
        fps=args.fps,
        use_orientation=args.use_orientation,
        ignore_kps=args.ignore_kps,
        steps_per_frame=args.steps_per_frame,
        steps_init=args.steps_init,
    )
