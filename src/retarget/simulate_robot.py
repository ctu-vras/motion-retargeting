"""
This script is similar to the `simulate.py` script. However, it is meant for mujoco humanoid
robots only. Most features from the original script are removed except the touch detection.
"""

import os
import numpy as np
import pandas as pd
from tqdm import tqdm
import mujoco
import argparse
import json

from libs.MIMo.mimoEnv import utils as env_utils


def simulate(
        scene_xml_path: str, csv_path: str, out_path: str,
        config_path: str):

    # Load the robot-specific config
    with open(config_path, 'r') as f:
        config = json.load(f)

    # Load the body map
    BODY_TO_REGIONS = config["body_map"]

    # G1et body names from the loaded config
    BODY_NAMES = config["body_names"]
    right_hand = BODY_NAMES["right_hand"]
    left_hand = BODY_NAMES["left_hand"]
    root_body = BODY_NAMES["root_body"]

    model = mujoco.MjModel.from_xml_path(os.path.abspath(scene_xml_path))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    df = pd.read_csv(csv_path)

    # Detect self-touches with hands
    right_hand_geoms = env_utils.get_geoms_for_body(
        model, env_utils.get_body_id(model, body_name=right_hand))
    right_hand_geoms = np.array(right_hand_geoms)
    left_hand_geoms = env_utils.get_geoms_for_body(
        model, env_utils.get_body_id(model, body_name=left_hand))
    left_hand_geoms = np.array(left_hand_geoms)

    # Get all robot bodies
    robot_body_ids = env_utils.get_child_bodies(
        model, env_utils.get_body_id(model, body_name=root_body))
    robot_body_ids = set(robot_body_ids)  # Use a set for fast lookups

    _self_touch_right_hand = np.zeros((len(df), 6))
    _self_touch_left_hand = np.zeros((len(df), 6))
    touch_regions = np.array(['LeftLeg', 'RightLeg', 'LeftArm', 'RightArm', 'Torso', 'Head'])

    for row_idx, row in tqdm(df.iterrows()):

        if row_idx == 0:
            delta_qpos = np.zeros_like(data.qpos)
        else:
            delta_qpos = row - data.qpos.copy()

        data.qpos[:] = row
        data.qvel[6:] = delta_qpos[7:] / model.opt.timestep
        data.qvel[:6] = 0.0

        mujoco.mj_forward(model, data)

        contacts = data.contact

        for idx in range(len(contacts.geom1)):

            # Get the body IDs for both geoms in contact
            body1 = model.geom_bodyid[contacts.geom1[idx]]
            body2 = model.geom_bodyid[contacts.geom2[idx]]

            # Check for right hand contact
            if contacts.geom1[idx] in right_hand_geoms:
                if body2 in robot_body_ids:  # Is body 2 part of the robot?
                    body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body2)
                    if body_name in BODY_TO_REGIONS:
                        touched_region = BODY_TO_REGIONS[body_name]
                        region_idx = np.where(touched_region == touch_regions)[0][0]
                        if _self_touch_right_hand[row_idx, region_idx] == 0:
                            _self_touch_right_hand[row_idx, region_idx] = 1

            elif contacts.geom2[idx] in right_hand_geoms:
                if body1 in robot_body_ids:  # Is body 1 part of the robot?
                    body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body1)
                    if body_name in BODY_TO_REGIONS:
                        touched_region = BODY_TO_REGIONS[body_name]
                        region_idx = np.where(touched_region == touch_regions)[0][0]
                        if _self_touch_right_hand[row_idx, region_idx] == 0:
                            _self_touch_right_hand[row_idx, region_idx] = 1

            # Check for left hand contact
            elif contacts.geom1[idx] in left_hand_geoms:
                if body2 in robot_body_ids:  # Is body 2 part of the robot?
                    body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body2)
                    if body_name in BODY_TO_REGIONS:
                        touched_region = BODY_TO_REGIONS[body_name]
                        region_idx = np.where(touched_region == touch_regions)[0][0]
                        if _self_touch_left_hand[row_idx, region_idx] == 0:
                            _self_touch_left_hand[row_idx, region_idx] = 1

            elif contacts.geom2[idx] in left_hand_geoms:
                if body1 in robot_body_ids:  # Is body 1 part of the robot?
                    body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body1)
                    if body_name in BODY_TO_REGIONS:
                        touched_region = BODY_TO_REGIONS[body_name]
                        region_idx = np.where(touched_region == touch_regions)[0][0]
                        if _self_touch_left_hand[row_idx, region_idx] == 0:
                            _self_touch_left_hand[row_idx, region_idx] = 1

    robot_name = str(scene_xml_path).split("/")[1]

    left_touches_df = pd.DataFrame(_self_touch_left_hand, columns=touch_regions, index=df.index)
    right_touches_df = pd.DataFrame(_self_touch_right_hand, columns=touch_regions, index=df.index)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    left_touches_df.to_csv(f"{out_path}/{robot_name}_contacts_left.csv", index=False)
    right_touches_df.to_csv(f"{out_path}/{robot_name}_contacts_right.csv", index=False)

    print(f"[OK] stored contact data → {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Drive motion from CSV.")
    ap.add_argument("--scene", required=True, help="Path to base MJCF scene (XML).")
    ap.add_argument("--qpos", required=True, help="Path to qpos CSV")
    ap.add_argument("--output", required=True, help="Path to output directory")
    ap.add_argument("--config_path", required=True, help="Path to robot config .json file")
    args = ap.parse_args()

    simulate(
        scene_xml_path=args.scene,
        csv_path=args.qpos,
        out_path=args.output,
        config_path=args.config_path,
    )
