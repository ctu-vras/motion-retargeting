import os
import re
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
import mujoco
from mujoco import viewer
import imageio.v2 as imageio 
from PIL import Image


from src.envs.simulate import MIMoSimulateEnv as Env
from libs.MIMo.mimoEnv import utils as env_utils
from src.utils import MIMO_GEOMS_TO_TOUCH_REGIONS

# ---------- driver + renderer ----------

def simulate(
    scene_xml_path: str,
    csv_path: str,
    out_path: str,
    render_vision: bool = False,
    render_scene: bool = False,
):
    """
    """
    # init env (mocaps already aligned from XML)
    env = Env(os.path.abspath(scene_xml_path))
    env.reset()

    # init renderer
    renderer = mujoco.Renderer(env.model, 500, 500)

    # data
    df = pd.read_csv(csv_path)

    # Prepare collection
    tracked_rows = []   # list of dicts → DataFrame at the end

    # Detect self-touches with hands
    right_hand_geoms = env_utils.get_geoms_for_body(env.model, env_utils.get_body_id(env.model, body_name="right_hand"))
    right_hand_geoms = np.array(right_hand_geoms)
    left_hand_geoms = env_utils.get_geoms_for_body(env.model, env_utils.get_body_id(env.model, body_name="left_hand"))
    left_hand_geoms = np.array(left_hand_geoms)
    mimo_bodies = env_utils.get_child_bodies(env.model, env_utils.get_body_id(env.model, body_name="hip"))
    mimo_geoms = np.concatenate([np.array(env_utils.get_geoms_for_body(env.model, body_id)) for body_id in mimo_bodies])
    mimo_geoms = mimo_geoms.astype(int)
    _self_touch_right_hand = np.zeros((len(df),7))
    _self_touch_left_hand = np.zeros((len(df),7))
    touch_regions = np.array(['LeftLeg', 'RightLeg', 'LeftArm', 'RightArm', 'LowerTorso', 'UpperTorso', 'Head'])

    obs = env._get_obs()

    obs_proprioception = np.zeros((len(df),len(obs['observation'])))
    obs_touch = np.zeros((len(df),len(obs['touch'])))
    obs_vestibular = np.zeros((len(df),len(obs['vestibular'])))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    if render_vision:
        os.makedirs(os.path.dirname(f"{out_path}/vision_left/"), exist_ok=True)
        os.makedirs(os.path.dirname(f"{out_path}/vision_right/"), exist_ok=True)
    if render_scene:
        os.makedirs(os.path.dirname(f"{out_path}/rendered/"), exist_ok=True)

    for row_idx, row in tqdm(df.iterrows()):
        
        if row_idx == 0:
            delta_qpos = np.zeros_like(env.data.qpos)
        else:
            delta_qpos = row - env.data.qpos.copy()

        env.data.qpos[:] = row
        env.data.qvel[6:] = delta_qpos[7:] / env.model.opt.timestep 
        env.data.qvel[:6] = 0.0

        mujoco.mj_forward(env.model, env.data)

        # Render
        if render_scene:
            renderer.update_scene(env.data, camera="top")
            pixels = renderer.render()
            Image.fromarray(pixels).save(f"{out_path}/rendered/{row_idx}.png")
        
        # Collect sensorimotor data
        obs,_,_,_,_ = env.step(np.zeros_like(env.action_space.sample()))
                
        # Store vision
        if render_vision:
            Image.fromarray(obs['eye_left']).save(f"{out_path}/vision_left/{row_idx}.png")
            Image.fromarray(obs['eye_right']).save(f"{out_path}/vision_right/{row_idx}.png")
        
        obs_proprioception[row_idx] = obs['observation'].copy()
        obs_touch[row_idx] = obs['touch'].copy()
        obs_vestibular[row_idx] = obs['vestibular'].copy()

        # TODO remove! Detect self-touches with hands
        contacts = env.data.contact
        for idx in range(len(contacts.geom1)):
            # Check if hand in contact
            if contacts.geom1[idx] in right_hand_geoms:
                other_geom = contacts.geom2[idx]
                # Check if other geom is in mimo's body and is new contact
                if (other_geom in mimo_geoms) and (other_geom not in _self_touch_right_hand):
                    # Add to list of contacts
                    other_geom_name = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, other_geom)
                    touched_region = MIMO_GEOMS_TO_TOUCH_REGIONS[other_geom_name]
                    _self_touch_right_hand[row_idx,np.where(touched_region==touch_regions)[0][0]] = 1
            elif contacts.geom2[idx] in right_hand_geoms:
                other_geom = contacts.geom1[idx]
                if (other_geom in mimo_geoms) and (other_geom not in _self_touch_right_hand):
                    other_geom_name = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, other_geom)
                    touched_region = MIMO_GEOMS_TO_TOUCH_REGIONS[other_geom_name]
                    _self_touch_right_hand[row_idx,np.where(touched_region==touch_regions)[0][0]] = 1
            elif contacts.geom1[idx] in left_hand_geoms:
                other_geom = contacts.geom2[idx]
                if (other_geom in mimo_geoms) and (other_geom not in _self_touch_left_hand):
                    other_geom_name = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, other_geom)
                    touched_region = MIMO_GEOMS_TO_TOUCH_REGIONS[other_geom_name]
                    _self_touch_left_hand[row_idx,np.where(touched_region==touch_regions)[0][0]] = 1
            elif contacts.geom2[idx] in left_hand_geoms:
                other_geom = contacts.geom1[idx]
                if (other_geom in mimo_geoms) and (other_geom not in _self_touch_left_hand):
                    other_geom_name = mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, other_geom)
                    touched_region = MIMO_GEOMS_TO_TOUCH_REGIONS[other_geom_name]
                    
                    _self_touch_left_hand[row_idx,np.where(touched_region==touch_regions)[0][0]] = 1

        
    left_touches_df = pd.DataFrame(_self_touch_left_hand, columns=touch_regions, index=df.index)
    right_touches_df = pd.DataFrame(_self_touch_right_hand, columns=touch_regions, index=df.index)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    left_touches_df.to_csv(f"{out_path}/contacts_left.csv", index=False)
    right_touches_df.to_csv(f"{out_path}/contacts_right.csv", index=False)
    
    np.savetxt(f"{out_path}/proprioception.csv", obs_proprioception, delimiter=',')
    np.savetxt(f"{out_path}/touch.csv", obs_touch, delimiter=',')
    np.savetxt(f"{out_path}/vestibular.csv", obs_vestibular, delimiter=',')
    print(f"[OK] stored sensorimotor experiences → {out_path}")        

    env.close()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Drive motion from CSV.")
    ap.add_argument("--scene", required=True, help="Path to base MJCF scene (XML).")
    ap.add_argument("--qpos", required=True, help="Path to qpos CSV") 
    ap.add_argument("--output", required=True, help="Path to output directory")
    ap.add_argument("--render_vision", action='store_true', 
                                       help="Whether it should render vision from the eyes")
    ap.add_argument("--render_scene", action='store_true',
                                       help="Whether it should render the scene")
    args = ap.parse_args()

    simulate(
        scene_xml_path=args.scene,
        csv_path=args.qpos,
        out_path=args.output,
        render_vision=args.render_vision,
        render_scene=args.render_scene,
    )
