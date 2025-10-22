import json
import io
import copy
import numpy as np
import xml.etree.ElementTree as ET
import mujoco

from mimoEnv.envs.mimo_env import MIMoEnv
import mimoEnv.utils as env_utils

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

# ---------- Simulation environment ----------

class MIMoInitializeEnv(MIMoEnv):
    def __init__(self, scene):
        super().__init__(scene, age=None)
        self.reset_qpos = np.array([0.255117, 0.0986484, 0.055195, 0.873403, 0.0601004, -0.481439, -0.0420904, -0.0564917, 0.225645, -0.401411, -0.406475, 0.173944, -0.286439, 0.148107, -0.356301, -0.163804, 0.862655, 1.08342, -1.00542, 1.2902, -1.65793, 0.403836, -0.349622, -0.548692, 0.486564, 0.725597, -1.5453, 1.59281, -1.68319, -0.876678, -1.02327, -0.478287, 0.290077, 0.221364, 0.303845, -0.924201, -0.110137, -0.303845, -0.924201, 0.110137, -0.683618, -0.203336, 0.89779, -0.458954, -1.10791, -0.632235, 0.221666, 0.000938472, -0.602244, 0.0389613, 0.242438, -0.33457, -1.11981, -0.108379, -0.0277884, -0.17833])

        for joint, value in DARK_JOINTS.items():
            env_utils.lock_joint(self.model, joint, joint_angle=value)

    def is_failure(self, achieved_goal, desired_goal):
        return False
    def is_truncated(self):
        return False
    def sample_goal(self):
        return np.zeros((0,))
    def get_achieved_goal(self):
        return np.zeros((0,))

    def reset_model(self):
        self.set_state(self.reset_qpos, np.zeros_like(self.init_qvel))
        return self._get_obs()