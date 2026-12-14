from contextlib import contextmanager
import logging
import os
import tempfile
import xml.etree.ElementTree as ET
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


def _lookat_quat(cam_pos: np.ndarray, target_pos: np.ndarray) -> np.ndarray:
    """Return MuJoCo camera [w, x, y, z] quaternion looking from `cam_pos` to `target_pos`."""
    forward = target_pos - cam_pos
    norm = float(np.linalg.norm(forward))
    if norm < 1e-9:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    forward = forward / norm
    up_ref = np.array([0.0, 1.0, 0.0] if abs(forward[2]) > 0.99 else [0.0, 0.0, 1.0], dtype=float)
    x_cam = np.cross(forward, up_ref)
    x_cam /= float(np.linalg.norm(x_cam))
    z_cam = -forward
    y_cam = np.cross(z_cam, x_cam)
    rot = np.column_stack([x_cam, y_cam, z_cam]).astype(np.float64)
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, rot.reshape(9))
    return quat


def _update_render_camera(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    cam_id: int,
    target_bid: int | None,
    rel_pos: np.ndarray | None,
    euler_deg: tuple[float, float, float] | None,
) -> None:
    """Position and orient `cam_id` relative to `target_bid` (or world origin) before rendering."""
    model.cam_mode[cam_id] = int(mujoco.mjtCamLight.mjCAMLIGHT_FIXED)
    anchor = data.xpos[target_bid].copy() if target_bid is not None else np.zeros(3, dtype=float)
    offset = rel_pos if rel_pos is not None else model.cam_pos[cam_id].copy()
    cam_pos = anchor + offset
    model.cam_pos[cam_id] = cam_pos

    if euler_deg is not None:
        quat = np.zeros(4, dtype=np.float64)
        mujoco.mju_euler2Quat(quat, np.deg2rad(euler_deg), "xyz")
        model.cam_quat[cam_id] = quat
    elif target_bid is not None:
        model.cam_quat[cam_id] = _lookat_quat(cam_pos, anchor)

    mujoco.mj_camlight(model, data)


@contextmanager
def _scene_with_background(
    scene_xml_path: str,
    background_color: tuple[float, float, float] | None,
):
    """Yield a scene XML path with a flat skybox background color applied if specified."""
    abs_path = os.path.abspath(scene_xml_path)
    if background_color is None:
        yield abs_path
        return

    tree = ET.parse(abs_path)
    root = tree.getroot()
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    for tex in list(asset):
        if tex.tag == "texture" and tex.attrib.get("type") == "skybox":
            asset.remove(tex)
    rgb_str = " ".join(f"{c:.6g}" for c in background_color)
    ET.SubElement(asset, "texture", {
        "type": "skybox",
        "builtin": "flat",
        "rgb1": rgb_str,
        "rgb2": rgb_str,
        "width": "64",
        "height": "64",
    })

    fd, tmp_path = tempfile.mkstemp(
        prefix="_render_bg_",
        suffix=".xml",
        dir=os.path.dirname(abs_path),
    )
    os.close(fd)
    try:
        tree.write(tmp_path)
        yield tmp_path
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def simulate(
    scene_xml_path: str,
    csv_path: str,
    out_path: str,
    touch_scale: float = 1.0,
    locked_joints: dict[str, float] | None = None,
    render_touch: bool = False,
    render_vision: bool = False,
    render_scene: bool = False,
    camera_name: str = "top",
    camera_target: str | None = None,
    camera_pos: tuple[float, float, float] | None = None,
    camera_orientation: tuple[float, float, float] | None = None,
    background_color: tuple[float, float, float] | None = None,
):

    with _scene_with_background(scene_xml_path, background_color) as active_scene:
        with redirect_stdout_to_logger(logger):
            env = Env(active_scene, touch_scale=touch_scale, locked_joints=locked_joints)
            env.reset()
    renderer = mujoco.Renderer(env.model, 500, 500) if render_scene else None

    cam_id = -1
    target_bid = None
    rel_pos_arr = np.asarray(camera_pos, dtype=float) if camera_pos is not None else None
    custom_cam = any(v is not None for v in (camera_target, camera_pos, camera_orientation))
    if render_scene:
        cam_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)
        if cam_id < 0:
            raise KeyError(f"Camera '{camera_name}' not found in {scene_xml_path}.")
        if camera_target is not None:
            target_bid = utils.strict_body_id(env.model, camera_target)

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
            if custom_cam:
                _update_render_camera(
                    env.model,
                    env.data,
                    cam_id=cam_id,
                    target_bid=target_bid,
                    rel_pos=rel_pos_arr,
                    euler_deg=camera_orientation,
                )
            renderer.update_scene(env.data, camera=camera_name)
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
    ap.add_argument("--camera_name", default="top", help="Base camera name in scene XML.")
    ap.add_argument("--camera_target", default=None, help="Body name to anchor/track.")
    ap.add_argument("--camera_pos", type=float, nargs=3, default=None, help="Relative camera position (x y z).")
    ap.add_argument("--camera_orientation", type=float, nargs=3, default=None, help="Camera Euler angles (rx ry rz deg).")
    ap.add_argument("--background_color", type=float, nargs=3, default=None, help="Background RGB in [0..1].")

    args = ap.parse_args()

    simulate(
        scene_xml_path=args.scene,
        csv_path=args.qpos,
        out_path=args.output,
        locked_joints=load_format(args.format).locked_joints,
        render_touch=args.render_touch,
        render_vision=args.render_vision,
        render_scene=args.render_scene,
        camera_name=args.camera_name,
        camera_target=args.camera_target,
        camera_pos=tuple(args.camera_pos) if args.camera_pos is not None else None,
        camera_orientation=tuple(args.camera_orientation) if args.camera_orientation is not None else None,
        background_color=tuple(args.background_color) if args.background_color is not None else None,
    )
