import logging
import os
import numpy as np
import pandas as pd
import mujoco
from PIL import Image

from src.envs.simulate import MIMoSimulateEnv as Env
from src.formats import load_format
from src.logging_utils import progress_iter, redirect_stdout_to_logger
from src.utils import MIMO_GEOMS_TO_TOUCH_REGIONS
import src.utils as utils

logger = logging.getLogger(__name__)


def simulate(
    scene_xml_path: str,
    csv_path: str,
    out_path: str,
    touch_scale: float = 1.0,
    locked_joints: dict[str, float] | None = None,
    render_touch: bool = False,
    render_vision: bool = False,
    render_scene: bool = False,
):

    with redirect_stdout_to_logger(logger):
        env = Env(os.path.abspath(scene_xml_path), touch_scale=touch_scale, locked_joints=locked_joints)
        env.reset()
    renderer = mujoco.Renderer(env.model, 500, 500) if render_scene else None

    qpos_traj = np.loadtxt(csv_path, delimiter=",", ndmin=2)

    # Preliminaries to detect self-touches with hands
    PROX_EPS = 0.00  # “proximity” window
    touch_regions = ['LeftLeg','RightLeg','LeftArm','RightArm','Torso','Head']
    region_to_idx = {r:i for i,r in enumerate(touch_regions)}

    # Geom id sets for hands
    right_hand_bid = utils.strict_body_id(env.model, "right_hand")   
    left_hand_bid  = utils.strict_body_id(env.model, "left_hand")
    right_hand_geoms = set(utils.geoms_for_body_id(env.model, right_hand_bid))
    left_hand_geoms  = set(utils.geoms_for_body_id(env.model, left_hand_bid))

    # All MIMo geoms
    hip_bid = utils.strict_body_id(env.model, "hip")
    mimo_bodies = utils.child_bodies(env.model, hip_bid)
    mimo_geoms = set()
    for bid in mimo_bodies:
        mimo_geoms.update(utils.geoms_for_body_id(env.model, bid))

    geomid_to_regionidx = {}
    for gid in mimo_geoms:
        gname = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, gid)
        region_name = MIMO_GEOMS_TO_TOUCH_REGIONS.get(gname, None)
        if region_name is not None:
            geomid_to_regionidx[gid] = region_to_idx[region_name]

    # Output arrays (T x 6)
    T = len(qpos_traj)
    self_touch_right = np.zeros((T, len(touch_regions)), dtype=np.uint8)
    self_touch_left  = np.zeros((T, len(touch_regions)), dtype=np.uint8)

    obs = env._get_obs()
    obs_proprioception = np.zeros((T, len(obs['observation'])))
    obs_touch = np.zeros((T, len(obs['touch'])))
    obs_vestibular = np.zeros((T, len(obs['vestibular'])))

    os.makedirs(out_path, exist_ok=True)
    if render_touch:
        os.makedirs(os.path.join(out_path, "touch"), exist_ok=True)
    if render_vision:
        os.makedirs(os.path.join(out_path, "vision_left"), exist_ok=True)
        os.makedirs(os.path.join(out_path, "vision_right"), exist_ok=True)
    if render_scene:
        os.makedirs(os.path.join(out_path, "rendered"), exist_ok=True)

    for row_idx, qpos_row in enumerate(progress_iter(qpos_traj, desc="Simulating", unit="frame", total=T)):
        env.data.qpos[:] = qpos_row

        for gid in list(right_hand_geoms) + list(left_hand_geoms) + list(mimo_geoms):
            env.model.geom_margin[int(gid)] = PROX_EPS

        mujoco.mj_forward(env.model, env.data)

        # Render
        if render_scene:
            renderer.update_scene(env.data, camera="top")
            pixels = renderer.render()
            Image.fromarray(pixels).save(f"{out_path}/rendered/{row_idx}.png")

        # Render touch
        if render_touch:
            touch_image = utils.view_touches(env, focus_body='hip')
            Image.fromarray(touch_image).save(f"{out_path}/touch/{row_idx}.png")
        
        # Collect sensorimotor data
        #obs,_,_,_,_ = env.step(np.zeros_like(env.action_space.sample()))
        obs = env._get_obs()
                
        # Store vision
        if render_vision:
            Image.fromarray(obs['eye_left']).save(f"{out_path}/vision_left/{row_idx}.png")
            Image.fromarray(obs['eye_right']).save(f"{out_path}/vision_right/{row_idx}.png")
        
        obs_proprioception[row_idx] = obs['observation'].copy()
        obs_touch[row_idx] = obs['touch'].copy()
        obs_vestibular[row_idx] = obs['vestibular'].copy()

        # Detect self-touches with hands
        seen_region_right = set()
        seen_region_left  = set()

        # Iterate over active contacts:
        ncon = env.data.ncon
        for i in range(ncon):
            con = env.data.contact[i]
            g1, g2 = con.geom1, con.geom2

            # Right hand touching body
            if (g1 in right_hand_geoms and g2 in mimo_geoms and g2 in geomid_to_regionidx):
                ridx = geomid_to_regionidx[g2]
                if ridx not in seen_region_right:
                    self_touch_right[row_idx, ridx] = 1
                    seen_region_right.add(ridx)
            elif (g2 in right_hand_geoms and g1 in mimo_geoms and g1 in geomid_to_regionidx):
                ridx = geomid_to_regionidx[g1]
                if ridx not in seen_region_right:
                    self_touch_right[row_idx, ridx] = 1
                    seen_region_right.add(ridx)

            # Left hand touching body
            if (g1 in left_hand_geoms and g2 in mimo_geoms and g2 in geomid_to_regionidx):
                lidx = geomid_to_regionidx[g2]
                if lidx not in seen_region_left:
                    self_touch_left[row_idx, lidx] = 1
                    seen_region_left.add(lidx)
            elif (g2 in left_hand_geoms and g1 in mimo_geoms and g1 in geomid_to_regionidx):
                lidx = geomid_to_regionidx[g1]
                if lidx not in seen_region_left:
                    self_touch_left[row_idx, lidx] = 1
                    seen_region_left.add(lidx)
        
    left_touches_df = pd.DataFrame(self_touch_left, columns=touch_regions)
    right_touches_df = pd.DataFrame(self_touch_right, columns=touch_regions)
    os.makedirs(out_path, exist_ok=True)
    left_touches_df.to_csv(f"{out_path}/contacts_left.csv", index=False)
    right_touches_df.to_csv(f"{out_path}/contacts_right.csv", index=False)
    
    np.savetxt(f"{out_path}/proprioception.csv", obs_proprioception, delimiter=',')
    np.savetxt(f"{out_path}/touch.csv", obs_touch, delimiter=',')
    np.savetxt(f"{out_path}/vestibular.csv", obs_vestibular, delimiter=',')
    logger.debug("Saved sensorimotor outputs for %d frames to %s", T, out_path)

    env.close()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Drive motion from CSV.")
    ap.add_argument("--scene", required=True, help="Path to base MJCF scene (XML).")
    ap.add_argument("--qpos", required=True, help="Path to qpos CSV") 
    ap.add_argument("--output", required=True, help="Path to output directory")
    ap.add_argument("--format", default="body25", help="Keypoint format name or YAML path.")
    ap.add_argument("--render_touch", action='store_true', 
                                       help="Whether it should render touch")
    ap.add_argument("--render_vision", action='store_true', 
                                       help="Whether it should render vision from the eyes")
    ap.add_argument("--render_scene", action='store_true',
                                       help="Whether it should render the scene")
                                       
    args = ap.parse_args()

    simulate(
        scene_xml_path=args.scene,
        csv_path=args.qpos,
        out_path=args.output,
        locked_joints=load_format(args.format).locked_joints,
        render_touch=args.render_touch,
        render_vision=args.render_vision,
        render_scene=args.render_scene,
    )
