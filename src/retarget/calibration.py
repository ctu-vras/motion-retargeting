import json
import numpy as np
import xml.etree.ElementTree as ET
import mujoco
import os
import argparse
from tqdm import tqdm

from src.envs.growth import MIMoGrowthEnv
from mimoGrowth.growth import adjust_mimo_to_age
from mimoGrowth.scene import delete_growth_scene

JOINT_TARGETS = [
    {
        "name":  "robot:hip_lean1",
        "joint": "robot:hip_lean1",
        "pair1": ["LHip", "RHip"],  # upper-arm vector 
        "pair2": ["MidHip", "Neck"],   # forearm vector
    },
    {
        "name":  "robot:hip_rot1",
        "joint": "robot:hip_rot1",
        "pair1": ["LHip", "RHip"],  # upper-arm vector 
        "pair2": ["MidHip", "Neck"],   # forearm vector
    },
    {
        "name":  "robot:hip_bend1",
        "joint": "robot:hip_bend1",
        "pair1": ["LHip", "RHip"],  # upper-arm vector 
        "pair2": ["MidHip", "Neck"],   # forearm vector
    },
    {
        "name":  "robot:chest_lean",
        "joint": "robot:chest_lean",
        "pair1": ["LShoulder", "RShoulder"],  # upper-arm vector 
        "pair2": ["MidHip", "Neck"],   # forearm vector
    },
    {
        "name":  "robot:chest_rot",
        "joint": "robot:chest_rot",
        "pair1": ["LShoulder", "RShoulder"],  # upper-arm vector 
        "pair2": ["MidHip", "Neck"],   # forearm vector
    },
    {
        "name":  "robot:left_elbow",
        "joint": "robot:left_elbow",
        "pair1": ["LShoulder", "LElbow"],  # upper-arm vector
        "pair2": ["LElbow",   "LWrist"],   # forearm vector
    },
    {
        "name":  "robot:left_shoulder_horizontal",
        "joint": "robot:left_shoulder_horizontal",
        "pair1": ["LShoulder", "LElbow"],  # upper-arm vector
        "pair2": ["LShoulder", "RShoulder"],   # forearm vector 
    },
    {
        "name":  "robot:left_shoulder_ad_ab",
        "joint": "robot:left_shoulder_ad_ab",
        "pair1": ["LShoulder", "LElbow"],  # upper-arm vector
        "pair2": ["LShoulder", "RShoulder"],   # forearm vector 
    },
    {
        "name":  "robot:right_shoulder_rotation",
        "joint": "robot:right_shoulder_rotation",
        "pair1": ["LShoulder", "LElbow"],  # upper-arm vector
        "pair2": ["LShoulder", "RShoulder"],   # forearm vector 
    },

]

# --------- helpers ---------

def _safe_acos(x: float) -> float:
    return float(np.arccos(np.clip(x, -1.0, 1.0)))

def _angle_between(v1: np.ndarray, v2: np.ndarray) -> float:
    """Angle (radians) between two 3D vectors; returns NaN if any is near-zero."""
    n1 = np.linalg.norm(v1); n2 = np.linalg.norm(v2)
    if n1 < 1e-12 or n2 < 1e-12:
        return float("nan")
    return _safe_acos(float(np.dot(v1, v2) / (n1 * n2)))

def _joint_addr_and_range(model: mujoco.MjModel, joint_name: str):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
    jtype = model.jnt_type[jid]
    if jtype not in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE):
        raise ValueError(f"Joint '{joint_name}' is not hinge/slide (type={int(jtype)}).")
    qadr = model.jnt_qposadr[jid]   # index into qpos
    lo, hi = model.jnt_range[jid]   # (min, max) in model units (rad or m)
    return qadr, float(lo), float(hi), jtype

# --------- core calibration ---------

def fit_joint_to_keypoint_angle(
    scene_xml_path: str,
    targets: list[dict],
    n_samples: int,
    out_json_path: str,
    clamp_invalid: bool = True,
):
    """
    Calibrate mapping: keypoint-vector angle  <->  joint coordinate
    For each target, we sweep the joint across its [lo, hi] range and record
    the angle between two keypoint pairs.

    Args:
      scene_xml_path: base scene XML path
      base_age: age used for the base growth scene
      targets: list of dicts, each like:
        {
          "name": "l_elbow_flex",
          "joint": "left_elbow_hinge",             # mjcf joint name (hinge/slide)
          "pair1": ["BODY_25:LShoulder", "BODY_25:LElbow"],  # vector = p2 - p1
          "pair2": ["BODY_25:LElbow",   "BODY_25:LWrist"],   # vector = p2 - p1
          # optional:
          # "range_override": [-1.2, 1.2],          # radians or meters; overrides model range
          # "units": "radians"                      # for log only
        }
      n_samples: number of joint values to sweep (uniform in range)
      out_json_path: output JSON with samples and linear fits
      clamp_invalid: if True, drop NaN angles before fitting (e.g., degenerate posture)

    Output JSON (per target):
      {
        "joint": "...",
        "range": [lo, hi],
        "units": "radians" or "meters" (log only),
        "samples": [{"q": q, "angle": ang}, ...],
        "fit": {"a": a, "b": b, "r2": r2},                 # angle ≈ a*q + b
        "inverse_fit": {"a": ai, "b": bi, "r2": r2_inv}    # q ≈ ai*angle + bi
      }
    """

    env = MIMoGrowthEnv(os.path.abspath(scene_xml_path))
    model, data = env.model, env.data

    # Initialize to default pose
    env.reset()  # mj_forward is called inside Gym reset

    results = {}

    for tgt in tqdm(targets):
        name   = tgt["name"]
        joint  = tgt["joint"]
        p1a, p1b = tgt["pair1"]
        p2a, p2b = tgt["pair2"]
        units = tgt.get("units", "radians")

        qadr, lo, hi, jtype = _joint_addr_and_range(model, joint)

        # Sweep joint coordinate uniformly
        qs = np.linspace(lo, hi, int(n_samples))
        angles = []

        for qval in qs:
            # set joint coordinate and recompute kinematics
            data.qpos[qadr] = qval
            mujoco.mj_forward(model, data)

            # vectors from site pairs
            v1 = env.data.site(f'BODY_25:{p1b}').xpos - env.data.site(f'BODY_25:{p1a}').xpos
            v2 = env.data.site(f'BODY_25:{p2b}').xpos - env.data.site(f'BODY_25:{p2a}').xpos
            ang = _angle_between(v1, v2)   # radians

            angles.append(ang)

        qs = np.asarray(qs, dtype=float)
        angles = np.asarray(angles, dtype=float)

        # Clean invalid samples if requested
        if clamp_invalid:
            mask = np.isfinite(angles)
            qs_fit = qs[mask]; ang_fit = angles[mask]
        else:
            qs_fit = qs; ang_fit = angles

        if len(qs_fit) < 2:
            raise ValueError(f"[{name}] not enough valid samples to fit.")

        a, b = np.polyfit(ang_fit, qs_fit, 1)
        pred = a * ang_fit + b
        r2 = 1.0 - np.sum((qs_fit - pred) ** 2) / (np.sum((qs_fit - np.mean(qs_fit)) ** 2) + 1e-12)

        results[name] = {
            "joint": joint,
            "range": [float(lo), float(hi)],
            "pairs": {"pair1": [p1a, p1b], "pair2": [p2a, p2b]},
            "fit": {"a": float(a), "b": float(b), "r2": float(r2)},
        }

    # Clean up
    env.close()
    del env

    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[OK] wrote joint-angle calibration → {out_json_path}")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, help="Path to base MJCF scene (XML)")
    ap.add_argument("--age", type=float, default=6.0, help="Age for base MIMo") 
    ap.add_argument("--output", type=str, default="data/test/calibration/joints.json")
    args = ap.parse_args()

    fit_joint_to_keypoint_angle(
        scene_xml_path=args.scene,
        targets=JOINT_TARGETS,
        n_samples=100,
        out_json_path=args.output,
    )



# =========================
# MULTI-DOF (2–3 DOF) CALIBRATOR — ADDITIVE, DOES NOT MODIFY YOUR 1D CODE
# =========================

# ------- feature helpers (use the same env.data.site(...) access style you already use) -------

def _v(env, name: str):
    """World position of a BODY_25 site by short name (e.g., 'LShoulder')."""
    return env.data.site(f'BODY_25:{name}').xpos.copy()

def _norm_vec(v, eps=1e-12):
    n = float(np.linalg.norm(v))
    return (v / (n + eps)).astype(float), n

def _build_frame_env(env, origin, x_ref, y_ref):
    """
    Build a right-handed orthonormal frame from three BODY_25 sites.
    ex = normalize(x_ref - origin)
    ez = normalize(ex x (y_ref - origin))
    ey = ez x ex
    """
    p0 = _v(env, origin)
    px = _v(env, x_ref)
    py = _v(env, y_ref)
    ex, _ = _norm_vec(px - p0)
    tmp, _ = _norm_vec(py - p0)
    ez, _ = _norm_vec(np.cross(ex, tmp))
    ey, _ = _norm_vec(np.cross(ez, ex))
    return ex, ey, ez

def _signed_angle_in_plane_env(a, b, normal):
    a_n, _ = _norm_vec(a); b_n, _ = _norm_vec(b); n_n, _ = _norm_vec(normal)
    x = float(np.dot(a_n, b_n))
    y = float(np.dot(np.cross(a_n, b_n), n_n))
    return float(np.arctan2(y, x))

def _features_dircos_env(env, cfg):
    # vector v = p(b) - p(a) expressed in a frame built from BODY_25 sites
    a = _v(env, cfg["a"])
    b = _v(env, cfg["b"])
    v, n = _norm_vec(b - a)
    if n == 0.0:
        return np.array([0.0, 0.0, 0.0], dtype=float)
    ex, ey, ez = _build_frame_env(env, **cfg["frame"])
    return np.array([np.dot(v, ex), np.dot(v, ey), np.dot(v, ez)], dtype=float)

def _features_az_el_env(env, cfg):
    a = _v(env, cfg["a"])
    b = _v(env, cfg["b"])
    v, n = _norm_vec(b - a)
    if n == 0.0:
        return np.array([0.0, 0.0], dtype=float)
    ex, ey, ez = _build_frame_env(env, **cfg["frame"])
    fx = np.dot(v, ex); fy = np.dot(v, ey); fz = np.dot(v, ez)
    azim = float(np.arctan2(fy, fx))                         # yaw around +ez
    elev = float(np.arctan2(fz, np.sqrt(fx*fx + fy*fy)))     # pitch up from xy-plane
    return np.array([azim, elev], dtype=float)

def _features_twist_env(env, cfg):
    # axis v1 = p(b)-p(a); secondary v2 = p(d)-p(c)
    a = _v(env, cfg["a"]); b = _v(env, cfg["b"])
    c = _v(env, cfg["c"]); d = _v(env, cfg["d"])
    v1, n1 = _norm_vec(b - a)
    v2, n2 = _norm_vec(d - c)
    if n1 == 0.0 or n2 == 0.0:
        return np.array([0.0], dtype=float)
    ex, ey, ez = _build_frame_env(env, **cfg["frame"])
    ref_axis = cfg.get("ref_axis", "ez")
    ref = ez if ref_axis == "ez" else ex if ref_axis == "ex" else ey
    def proj_perp(v, axis): return v - np.dot(v, axis) * axis
    u = proj_perp(ref, v1)
    w = proj_perp(v2, v1)
    if np.linalg.norm(u) < 1e-9 or np.linalg.norm(w) < 1e-9:
        return np.array([0.0], dtype=float)
    twist = _signed_angle_in_plane_env(u, w, v1)
    return np.array([twist], dtype=float)

_FEATURES = {
    "dircos": _features_dircos_env,   # 3 features
    "az_el":  _features_az_el_env,    # 2 features
    "twist":  _features_twist_env,    # 1 feature
}

def _assemble_features_env(env, feature_blocks):
    """
    feature_blocks: list of dicts like:
      { "type": "dircos",
        "a": "LShoulder", "b": "LElbow",
        "frame": {"origin":"MidHip","x_ref":"RShoulder","y_ref":"MidShoulder"} }
    Names are short (no BODY_25: prefix) to match your current code.
    """
    feats = []
    for blk in feature_blocks:
        ftype = blk["type"]
        f = _FEATURES[ftype](env, blk)
        feats.append(f)
    return np.concatenate(feats, axis=0).astype(float)  # (m,)


# ------- joint utilities (reuse your 1D semantics) -------

def _joint_addr_range_env(env, jname):
    qadr, lo, hi, jtype = _joint_addr_and_range(env.model, jname)
    return int(qadr), float(lo), float(hi), int(jtype)


# ------- MULTI-DOF calibration (generic) -------

def fit_joint_linear_map_generic(
    scene_xml_path: str,
    multi_targets: list[dict],
    n_samples: int,
    out_json_path: str,
    range_overrides: dict | None = None,
):
    """
    Generic multi-DOF calibrator: q ≈ W·f + b.
    - Uses your env and BODY_25 site access.
    - Does NOT alter your 1D code.

    Each target dict:
      {
        "name": "left_shoulder",
        "joints": ["robot:left_shoulder_horizontal","robot:left_shoulder_ad_ab","robot:right_shoulder_rotation"],
        "feature_blocks": [
          {"type":"dircos", "a":"LShoulder","b":"LElbow",
           "frame":{"origin":"MidHip","x_ref":"RShoulder","y_ref":"MidShoulder"}},
          {"type":"twist", "a":"LShoulder","b":"LElbow",
           "c":"LElbow","d":"LWrist",
           "frame":{"origin":"MidHip","x_ref":"RShoulder","y_ref":"MidShoulder"},
           "ref_axis":"ez"}
        ]
        # optional per-target overrides:
        # "range_override": {"robot:left_shoulder_horizontal":[-1.5,1.5], ...}
      }
    """
    env = MIMoGrowthEnv(os.path.abspath(scene_xml_path))
    env.reset()  # mj_forward

    results = {}

    for tgt in tqdm(multi_targets, desc="Calibrating (multi-DOF)"):
        name = tgt["name"]
        joint_names = list(tgt["joints"])
        feature_blocks = list(tgt["feature_blocks"])

        # ranges
        jinfo = []
        for j in joint_names:
            qadr, lo, hi, jtype = _joint_addr_range_env(env, j)
            ro = (tgt.get("range_override") or {}).get(j, None)
            if ro is None and range_overrides is not None:
                ro = range_overrides.get(j, None)
            if ro is not None:
                lo, hi = float(ro[0]), float(ro[1])
            jinfo.append((j, qadr, lo, hi, jtype))
        k = len(jinfo)
        if k not in (2, 3):
            raise ValueError(f"[{name}] joint list must have 2 or 3 items, got {k}.")

        # sample joint grid (balanced coverage)
        steps = int(max(2, round(n_samples ** (1.0 / k))))
        grids = [np.linspace(lo, hi, steps) for (_,_,lo,hi,_) in jinfo]
        mesh = np.meshgrid(*grids, indexing="ij")
        Qgrid = np.stack([m.reshape(-1) for m in mesh], axis=1)
        if len(Qgrid) > n_samples:
            idx = np.linspace(0, len(Qgrid)-1, n_samples).astype(int)
            Q = Qgrid[idx]
        elif len(Qgrid) < n_samples:
            reps = int(np.ceil(n_samples / len(Qgrid)))
            Q = np.tile(Qgrid, (reps, 1))[:n_samples]
        else:
            Q = Qgrid

        F_list, Q_list = [], []

        for qvec in Q:
            # set joints
            for (val, (_, qadr, lo, hi, _)) in zip(qvec, jinfo):
                env.data.qpos[qadr] = float(np.clip(val, lo, hi))
            mujoco.mj_forward(env.model, env.data)

            feats = _assemble_features_env(env, feature_blocks)  # (m,)
            F_list.append(feats)
            Q_list.append(qvec.tolist())

        F = np.asarray(F_list, float)    # (n, m)
        Qs = np.asarray(Q_list, float)   # (n, k)

        # linear least squares with bias: q = W f + b
        ones = np.ones((F.shape[0], 1), float)
        X = np.hstack([F, ones])         # (n, m+1)
        Wb, *_ = np.linalg.lstsq(X, Qs, rcond=None)   # (m+1, k)
        W = Wb[:-1, :].T                                   # (k, m)
        b = Wb[-1, :].T                                    # (k,)

        # R^2 per joint
        pred = X @ Wb
        r2 = []
        for j in range(k):
            y = Qs[:, j]; yhat = pred[:, j]
            num = np.sum((y - yhat) ** 2)
            den = np.sum((y - y.mean()) ** 2) + 1e-12
            r2.append(float(1.0 - num / den))

        results[name] = {
            "joints": [j for (j, *_r) in jinfo],
            "ranges": {j: [float(lo), float(hi)] for (j,_,lo,hi,_) in jinfo},
            "W": W.tolist(),
            "b": b.tolist(),
            "r2": r2,
            "feature_blocks": feature_blocks,  # echo spec for runtime use
            "note": "q ≈ W·f + b; features concatenated in order.",
        }

    env.close()
    del env

    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[OK] wrote multi-DOF joint map → {out_json_path}")


# ------- optional runtime helper (purely additive) -------

def predict_multi_joint_from_sites(env, calib_entry: dict):
    """
    Given a live env and one calib entry from the JSON produced above,
    returns predicted joint coordinates in the same order as calib_entry['joints'].
    """
    W = np.asarray(calib_entry["W"], float)     # (k, m)
    b = np.asarray(calib_entry["b"], float)     # (k,)
    f = _assemble_features_env(env, calib_entry["feature_blocks"])  # (m,)
    q = W @ f + b
    # clamp to stored ranges
    for i, jname in enumerate(calib_entry["joints"]):
        lo, hi = calib_entry["ranges"][jname]
        q[i] = float(np.clip(q[i], lo, hi))
    return q
