import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yaml
import mujoco
from typing import Dict, List, Tuple, Optional

from mimoEnv.envs.mimo_env import MIMoEnv
import mimoEnv.utils as env_utils


# --- Define BDOY_25 keypoints ---
BODY_25: List[str] = [
    "LEar", "REar", "LEye", "REye", "Nose", 
    "Neck", "LShoulder", "RShoulder", "LElbow", "RElbow", "LWrist", "RWrist",
    "LHip", "RHip", "MidHip", "LKnee", "RKnee", "LAnkle", "RAnkle",
    "LHeel", "RHeel", "LBigToe", "RBigToe", "LSmallToe", "RSmallToe",
]  # 25 items

# --- Define BODY_25 keypoint pairs for visualizations ---
BODY_25_PAIRS: List[Tuple[str,str]] = [
    ("LEar","LEye"), ("LEye","Nose"), ("REar","REye"), ("REye","Nose"),
    ("Nose","Neck"), ("LShoulder","Neck"), ("RShoulder","Neck"), ("Neck","MidHip"),
    ("LShoulder","LElbow"), ("LElbow","LWrist"), ("RShoulder","RElbow"), ("RElbow","RWrist"),
    ("LHip","MidHip"), ("RHip","MidHip"),
    ("LHip","LKnee"), ("LKnee","LAnkle"), ("RHip","RKnee"), ("RKnee","RAnkle"),
    ("LAnkle","LHeel"), ("LAnkle","LBigToe"), ("LAnkle","LSmallToe"),
    ("RAnkle","RHeel"), ("RAnkle","RBigToe"), ("RAnkle","RSmallToe")
]

# --- Define BODY_25 skeleton ---
BODY_25_SKELETON: List[Tuple[Tuple[str,str],str]] = [
    (("Neck","MidHip"), "MidHip"),
    (("Nose","Neck"), "Neck"),
    (("LEar","Neck"), "Neck"),
    (("LEye","Neck"), "Neck"),
    (("REar","Neck"), "Neck"),
    (("REye","Neck"), "Neck"),
    (("LShoulder","Neck"), "Neck"),
    (("LShoulder","LElbow"), "LShoulder"),
    (("LElbow","LWrist"), "LElbow"),
    (("RShoulder","Neck"), "Neck"),
    (("RShoulder","RElbow"), "RShoulder"),
    (("RElbow","RWrist"), "RElbow"),
    (("LHip","MidHip"), "MidHip"),
    (("LHip","LKnee"), "LHip"),
    (("LKnee","LAnkle"), "LKnee"),
    (("LAnkle","LHeel"), "LAnkle"),
    (("LAnkle","LBigToe"), "LAnkle"),
    (("LAnkle","LSmallToe"), "LAnkle"),
    (("RHip","MidHip"), "MidHip"),
    (("RHip","RKnee"), "RHip"),
    (("RKnee","RAnkle"), "RKnee"),
    (("RAnkle","RHeel"), "RAnkle"),
    (("RAnkle","RBigToe"), "RAnkle"),
    (("RAnkle","RSmallToe"), "RAnkle"),
]

MIMO_GEOMS_TO_TOUCH_REGIONS: Dict[str, str] = {
    'lb' : 'Torso',
    'geom:left_upper_leg1' : 'LeftLeg',
    'geom:left_lower_leg1' : 'LeftLeg',
    'geom:left_lower_leg2' : 'LeftLeg',
    'geom:left_foot1' : 'LeftLeg',
    'geom:left_foot2' : 'LeftLeg',
    'geom:left_foot3' : 'LeftLeg',
    'geom:left_toes1' : 'LeftLeg',
    'geom:left_toes2' : 'LeftLeg',
    'geom:right_upper_leg1' : 'RightLeg',
    'geom:right_lower_leg1' : 'RightLeg',
    'geom:right_lower_leg2' : 'RightLeg',
    'geom:right_foot1' : 'RightLeg',
    'geom:right_foot2' : 'RightLeg',
    'geom:right_foot3' : 'RightLeg',
    'geom:right_toes1' : 'RightLeg',
    'geom:right_toes2' : 'RightLeg',
    'cb' : 'Torso',
    'ub1' : 'Torso',
    'ub2' : 'Torso',
    'neck' : 'Head',
    'head' : 'Head',
    'geom:right_eye1' : 'Head',
    'geom:left_eye1' : 'Head',
    'ub3' : 'Torso',
    'left_uarm1' : 'LeftArm',
    'left_larm' : 'LeftArm',
    'geom:left_hand1' : 'LeftArm',
    'geom:left_hand2' : 'LeftArm',
    'geom:left_fingers1' : 'LeftArm',
    'geom:left_fingers2' : 'LeftArm',
    'right_uarm1' : 'RightArm',
    'right_larm' : 'RightArm',
    'geom:right_hand1' : 'RightArm',
    'geom:right_hand2' : 'RightArm',
    'geom:right_fingers1' : 'RightArm',
    'geom:right_fingers2' : 'RightArm',
}

# Define the default values for joints that should not be moved during retargeting.
# e.g. the eys are set in the "dark vergence" state.
DARK_JOINTS = {
    "robot:left_eye_horizontal": -0.228,    # TODO find true value
    "robot:right_eye_horizontal": -0.228,
    "robot:left_fingers": -0.750,
    "robot:right_fingers": -0.750,
    "robot:left_foot1": -0.3,
    "robot:left_foot3": -0.1,
    "robot:right_foot1": -0.3,
    "robot:right_foot3": -0.1,
    "robot:left_eye_vertical": 0.0,
    "robot:left_eye_torsional": 0.0,
    "robot:right_eye_vertical": 0.0,
    "robot:right_eye_torsional": 0.0,
    "robot:left_hand1": 0.0,
    "robot:left_hand2": 0.0,
    "robot:left_hand3": 0.0,
    "robot:right_hand1": 0.0,
    "robot:right_hand2": 0.0,
    "robot:right_hand3": 0.0,
    "robot:left_foot2": 0.0,
    "robot:right_foot2": 0.0,
    "robot:left_toes": 0.0,
    "robot:right_toes": 0.0,
    "robot:hip_lean1": 0.0,
    "robot:hip_rot1": 0.0,
    "robot:hip_bend1": 0.0,
    "robot:hip_lean2": 0.0,
    "robot:hip_rot2": 0.0,
    "robot:hip_bend2": 0.0,
}

# ---------- IO helpers ----------

def _load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # normalize column names (strip spaces)
    df.columns = [c.strip() for c in df.columns]
    return df

def _load_yaml(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


# ---------- MuJoCo boy and geom helpers ----------

def strict_body_id(model, name: str) -> int:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    if bid < 0:
        # Helpful diagnostics
        candidates = []
        for i in range(model.nbody):
            bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
            if bname and name in bname:
                candidates.append(bname)
        hint = f" Did you mean one of: {candidates}" if candidates else ""
        raise KeyError(f'Body "{name}" not found in model.{hint}')
    return int(bid)

def geoms_for_body_id(model, body_id: int):
    # Ensure integer indexing into model arrays
    body_id = int(body_id)
    start = int(model.body_geomadr[body_id])
    count = int(model.body_geomnum[body_id])
    return list(range(start, start + count))

def child_bodies(model, root_body_id: int):
    # If your env_utils returns a numpy array, coerce to plain ints
    # Here we reimplement a safe version for clarity
    root = int(root_body_id)
    out = []
    stack = [root]
    while stack:
        b = stack.pop()
        # iterate over children in body_tree
        # (MuJoCo stores parents in body_parentid)
        for i in range(model.nbody):
            if int(model.body_parentid[i]) == b:
                out.append(i)
                stack.append(i)
    return out

def joint_addr(model, jname):
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
    if jid < 0:
        raise KeyError(f'Joint "{jname}" not found.')
    jtype = int(model.jnt_type[jid])
    qpos_adr = int(model.jnt_qposadr[jid])
    qvel_adr = int(model.jnt_dofadr[jid])

    # qpos / qvel sizes depend on joint type
    if jtype == mujoco.mjtJoint.mjJNT_HINGE or jtype == mujoco.mjtJoint.mjJNT_SLIDE:
        qpos_sz, qvel_sz = 1, 1
    elif jtype == mujoco.mjtJoint.mjJNT_BALL:
        qpos_sz, qvel_sz = 4, 3        # quaternion, then 3 ang. vels
    elif jtype == mujoco.mjtJoint.mjJNT_FREE:
        qpos_sz, qvel_sz = 7, 6        # xyz + quat, then 3 lin + 3 ang vels
    else:
        raise NotImplementedError(f'Unsupported joint type {jtype}')

    qpos_slice = slice(qpos_adr, qpos_adr + qpos_sz)
    qvel_slice = slice(qvel_adr, qvel_adr + qvel_sz)
    return jtype, qpos_slice, qvel_slice

def view_touches(env, focus_body='hip', contact_with=None):
    """
    Visualize touch sensors on MIMo.
    - Sensor positions are recomputed from the current pose each frame
      (so MIMo moves in the image).
    - The "camera" is fixed: we always center relative to the initial
      focus_body position from the first call.
    """

    # --------------------------------------------------------------
    # 1) Initialize camera center & subtree only on first call
    # --------------------------------------------------------------
    if not hasattr(env.touch, "_camera_initialized"):
        # Subtree of bodies under mimo_location
        root_id = env_utils.get_body_id(env.model, body_name='mimo_location')
        env.touch._subtree = env_utils.get_child_bodies(env.model, root_id)

        # Initial camera center: focus_body position at t=0
        if focus_body:
            env.touch._camera_center = env.data.body(focus_body).xpos.copy()
        else:
            env.touch._camera_center = np.zeros(3)

        env.touch._camera_initialized = True

    points_no_contact = []
    points_contact = []
    contact_magnitudes = []

    # --------------------------------------------------------------
    # 2) For each body: compute current world sensor positions
    # --------------------------------------------------------------
    for body_id in env.touch._subtree:
        if (body_id in env.touch.sensor_positions) and (body_id in env.touch.sensor_outputs):
            # Local sensor positions in body frame (fixed)
            sensor_points = env.touch.sensor_positions[body_id]   # (N,3)
            # Current forces (change every frame)
            force_vectors = env.touch.sensor_outputs[body_id]
            force_magnitude = np.linalg.norm(force_vectors, axis=-1, ord=2)

            no_touch_mask = force_magnitude <= 1e-7
            touch_mask    = force_magnitude >  1e-7

            # Body -> world transform at *current* time
            body = env.data.body(body_id)
            R = body.xmat.reshape(3, 3)
            t = body.xpos.copy()

            sensor_world = sensor_points @ R.T + t  # (N,3) world-space

            if np.any(no_touch_mask):
                no_touch_points = sensor_world[no_touch_mask]
                points_no_contact.append(no_touch_points)

            if np.any(touch_mask):
                touch_points = sensor_world[touch_mask]
                points_contact.append(touch_points)
                contact_magnitudes.append(force_magnitude[touch_mask])

    # Safely concatenate or create empty arrays
    if len(points_no_contact) > 0:
        points_gray = np.concatenate(points_no_contact, axis=0)
    else:
        points_gray = np.zeros((0, 3))

    if len(points_contact) > 0:
        points_red = np.concatenate(points_contact, axis=0)
    else:
        points_red = np.zeros((0, 3))

    if len(contact_magnitudes) > 0:
        forces = np.concatenate(contact_magnitudes, axis=0)
    else:
        forces = np.zeros((0,))

    # --------------------------------------------------------------
    # 3) Sizes & colors for contact points
    # --------------------------------------------------------------
    if forces.size > 0:
        size_min, size_max = 5, 10
        opacity_min, opacity_max = 0.4, 0.5

        norm_forces = forces / np.amax(forces)

        sizes = norm_forces * (size_max - size_min) + size_min
        opacities = norm_forces * (opacity_max - opacity_min) + opacity_min

        # (N, 4) RGBA
        red_colors = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (points_red.shape[0], 1))
        red_colors[:, 3] = opacities
    else:
        sizes = None
        red_colors = None

    # --------------------------------------------------------------
    # 4) Fixed camera center (initial focus_body position)
    # --------------------------------------------------------------
    target_pos = env.touch._camera_center  # fixed across all frames

    xs_gray = points_gray[:, 0] - target_pos[0]
    ys_gray = points_gray[:, 1] - target_pos[1]
    zs_gray = points_gray[:, 2] - target_pos[2]

    xs_red = points_red[:, 0] - target_pos[0]
    ys_red = points_red[:, 1] - target_pos[1]
    zs_red = points_red[:, 2] - target_pos[2]

    # --------------------------------------------------------------
    # 5) Plot
    # --------------------------------------------------------------
    fig = plt.figure(figsize=(6, 6), dpi=100)
    ax = fig.add_subplot(111, projection='3d')
    ax.view_init(elev=90, azim=0)  # fixed top-down, world-aligned

    # Draw sensor points
    if points_gray.shape[0] > 0:
        ax.scatter(xs_gray, ys_gray, zs_gray,
                   color="gray", s=15, depthshade=True, alpha=0.1)

    if points_red.shape[0] > 0 and sizes is not None and red_colors is not None:
        ax.scatter(xs_red, ys_red, zs_red,
                   color=red_colors, s=15, depthshade=True, alpha=0.2)

    ax.set_xlim([-0.5+xs_gray.mean(), 0.5+xs_gray.mean()])
    ax.set_ylim([-0.5+ys_gray.mean(), 0.5+ys_gray.mean()])
    ax.set_zlim([-0.5+zs_gray.mean(), 0.5+zs_gray.mean()])
    ax.set_axis_off()

    # --------------------------------------------------------------
    # 6) Optional: draw contact points, in same fixed camera frame
    # --------------------------------------------------------------
    if contact_with is not None:
        contact_checks = []
        if contact_with == 'hands':
            contact_checks = np.concatenate(
                [env.right_hand_geoms, env.left_hand_geoms]
            )

        contacts = env.data.contact
        if len(contact_checks) > 0:
            for idx in range(len(contacts.geom1)):
                g1 = contacts.geom1[idx]
                g2 = contacts.geom2[idx]
                if ((g1 in contact_checks and g2 in env.mimo_geoms) or
                    (g2 in contact_checks and g1 in env.mimo_geoms)):
                    contact_position = contacts.pos[idx]
                    ax.scatter(contact_position[0] - target_pos[0],
                               contact_position[1] - target_pos[1],
                               contact_position[2] - target_pos[2],
                               color="y", s=20, depthshade=True, alpha=0.8)

    fig.canvas.draw()

    # Read buffer *before* closing
    image_from_plot = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    image_from_plot = image_from_plot.reshape(
        fig.canvas.get_width_height()[::-1] + (3,)
    )

    plt.close(fig)

    # Crop (same as your original)
    image_from_plot = image_from_plot[160:160+240, 195:195+240, :]

    return image_from_plot