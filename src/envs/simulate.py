import json
import io
import copy
import numpy as np
import xml.etree.ElementTree as ET
import mujoco

from mimoEnv.envs.mimo_env import MIMoEnv
from mimoActuation.muscle import MuscleModel
import mimoEnv.utils as env_utils
from .initialize import DARK_JOINTS


TOUCH_PARAMS = {
    "scales": {
        "left_toes": 0.10,
        "right_toes": 0.10,
        "left_foot": 0.15,
        "right_foot": 0.15,
        "left_lower_leg": 0.38,
        "right_lower_leg": 0.38,
        "left_upper_leg": 0.27,
        "right_upper_leg": 0.27,
        "hip": 0.25,
        "lower_body": 0.25,
        "upper_body": 0.30,
        "chest": 0.30,
        "head": 0.13,
        "left_eye": 1.0,
        "right_eye": 1.0,
        "left_upper_arm": 0.24,
        "right_upper_arm": 0.24,
        "left_lower_arm": 0.24,
        "right_lower_arm": 0.24,
        "left_hand": 0.07,
        "right_hand": 0.07,
        "left_fingers": 0.02,
        "right_fingers": 0.02,
    },
    "touch_function": "force_vector",
    "response_function": "spread_linear",
}
""" Default touch parameters.

:meta hide-value:
"""


VISION_PARAMS = {
    "eye_left": {"width": 64, "height": 64, "fovy":60,
                 "acuity":False, "foveation":False},
    "eye_right": {"width": 64, "height": 64, "fovy":60,
                  "acuity":False, "foveation":False},
}
""" Default vision parameters.

:meta hide-value:
"""


VESTIBULAR_PARAMS = {
    "sensors": ["vestibular_acc", "vestibular_gyro"],
}
""" Default vestibular parameters.

:meta hide-value:
"""


PROPRIOCEPTION_PARAMS = {
    "components": ["velocity","torque"], #["velocity", "torque", "limits", "actuation"],
    "threshold": .035,
}
""" Default parameters for proprioception. Relative joint positions are always included.

:meta hide-value:
"""

# ---------- Simulation environment ----------

class MIMoSimulateEnv(MIMoEnv):
    def __init__(self, scene):
        super().__init__(
            scene,
            age=None,
            actuation_model=MuscleModel,
            sensory_delay=0,
            motor_delay=0,
            proprio_params=PROPRIOCEPTION_PARAMS,
            touch_params=TOUCH_PARAMS,
            vision_params=VISION_PARAMS,
            vestibular_params=VESTIBULAR_PARAMS
        )
        self.reset_qpos = np.array([0.255117, 0.0986484, 0.055195, 0.873403, 0.0601004, -0.481439, -0.0420904, -0.0564917, 0.225645, -0.401411, -0.406475, 0.173944, -0.286439, 0.148107, -0.356301, -0.163804, 0.862655, 1.08342, -1.00542, 1.2902, -1.65793, 0.403836, -0.349622, -0.548692, 0.486564, 0.725597, -1.5453, 1.59281, -1.68319, -0.876678, -1.02327, -0.478287, 0.290077, 0.221364, 0.303845, -0.924201, -0.110137, -0.303845, -0.924201, 0.110137, -0.683618, -0.203336, 0.89779, -0.458954, -1.10791, -0.632235, 0.221666, 0.000938472, -0.602244, 0.0389613, 0.242438, -0.33457, -1.11981, -0.108379, -0.0277884, -0.17833])

        for joint, value in DARK_JOINTS.items():
            env_utils.lock_joint(self.model, joint, joint_angle=value)

    def is_success(self, achieved_goal, desired_goal):
        return False
    def is_failure(self, achieved_goal, desired_goal):
        return False
    def is_truncated(self):
        return False
    def sample_goal(self):
        return np.zeros((0,))
    def get_achieved_goal(self):
        return np.zeros((0,))
    def compute_reward(self, *args, **kwargs):
        return 0.0

    def reset_model(self):
        self.set_state(self.reset_qpos, np.zeros_like(self.init_qvel))
        return self._get_obs()