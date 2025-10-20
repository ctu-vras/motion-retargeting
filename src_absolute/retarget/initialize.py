import os
import numpy as np
import mujoco
from mujoco import viewer
from contextlib import contextmanager

from src.envs.growth import MIMoGrowthEnv

def _quat_from_xmat(xmat_like):
    mat9 = np.asarray(xmat_like, dtype=np.float64).reshape(9).copy()
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, mat9)
    return q

def _build_mocap_index_map(model):
    name_to_idx = {}
    for bid in range(model.nbody):
        midx = model.body_mocapid[bid]
        if midx >= 0:
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
            name_to_idx[name] = int(midx)
    return name_to_idx

@contextmanager
def equality_disabled(env):
    """Temporarily disable ALL equality constraints via opt.disableflags."""
    flag = mujoco.mjtDisableBit.mjDSBL_EQUALITY
    was = int(env.model.opt.disableflags)
    env.model.opt.disableflags = was | flag
    mujoco.mj_forward(env.model, env.data)
    try:
        yield
    finally:
        env.model.opt.disableflags = was
        mujoco.mj_forward(env.model, env.data)

def equality_disable(env, enable: bool):
    flag = mujoco.mjtDisableBit.mjDSBL_EQUALITY
    if enable:
        env.model.opt.disableflags &= ~flag
    else:
        env.model.opt.disableflags |= flag
    mujoco.mj_forward(env.model, env.data)

def snap_mocaps_to_proxies(env, proxy_prefix="proxy_", mocap_prefix="mocap_"):
    model, data = env.model, env.data
    mujoco.mj_forward(model, data)

    mocap_name_to_index = _build_mocap_index_map(model)
    # body name -> id
    body_name_to_id = {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid): bid
                       for bid in range(model.nbody)}

    aligned = 0
    for mname, midx in mocap_name_to_index.items():
        if not mname.startswith(mocap_prefix):
            continue
        suffix = mname[len(mocap_prefix):]          # e.g. "BODY_25:MidHip"
        proxy = f"{proxy_prefix}{suffix}"           # "proxy_BODY_25:MidHip"
        bid = body_name_to_id.get(proxy)
        if bid is None:
            continue
        p = data.xpos[bid].copy()                   # world pos of proxy
        q = _quat_from_xmat(data.xmat[bid])         # world quat of proxy
        data.mocap_pos[midx]  = p
        data.mocap_quat[midx] = q
        aligned += 1

    mujoco.mj_forward(model, data)
    print(f"[snap] aligned {aligned} mocap bodies to their proxies.")

def safe_init(scene_path, proxy_prefix="proxy_", mocap_prefix="mocap_"):
    
    env = MIMoGrowthEnv(os.path.abspath(scene_path))
    env.reset()                      # DO NOT step yet

    # Disable equality → snap mocaps → re-enable
    with equality_disabled(env):
        snap_mocaps_to_proxies(env, proxy_prefix, mocap_prefix)

    # Now it’s safe to mj_step; weld error ≈ 0
    return env

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, help="Path to base MJCF scene (XML)")
    args = ap.parse_args()

    # --- usage ---
    env = safe_init(args.scene)

    print(env.data.body('proxy_BODY_25:LWrist').xpos)
    print(env.data.body('mocap_BODY_25:LWrist').xpos)

    env.close()
