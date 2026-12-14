import json
import io
import copy
import numpy as np
import xml.etree.ElementTree as ET
import mujoco

from mimoEnv.envs.mimo_env import MIMoEnv
from mimoActuation.muscle import MuscleModel
import mimoEnv.utils as env_utils
import src.utils as utils


TOUCH_PARAMS = {
    "scales": {
        "left_toes": 0.010,
        "right_toes": 0.010,
        "left_foot": 0.015,
        "right_foot": 0.015,
        "left_lower_leg": 0.038,
        "right_lower_leg": 0.038,
        "left_upper_leg": 0.027,
        "right_upper_leg": 0.027,
        "hip": 0.025,
        "lower_body": 0.025,
        "upper_body": 0.030,
        "chest": 0.030,
        "head": 0.013,
        "left_eye": 0.1,
        "right_eye": 0.1,
        "left_upper_arm": 0.024,
        "right_upper_arm": 0.024,
        "left_lower_arm": 0.024,
        "right_lower_arm": 0.024,
        "left_hand": 0.007,
        "right_hand": 0.007,
        "left_fingers": 0.002,
        "right_fingers": 0.002,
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
    def __init__(self, scene, touch_scale=10., locked_joints=None):
        touch_params = copy.deepcopy(TOUCH_PARAMS)
        touch_params["scales"] = {k: v * touch_scale for k, v in touch_params["scales"].items()}
        super().__init__(
            scene,
            age=None,
            actuation_model=MuscleModel,
            sensory_delay=0,
            motor_delay=0,
            proprio_params=PROPRIOCEPTION_PARAMS,
            touch_params=touch_params,
            vision_params=VISION_PARAMS,
            vestibular_params=VESTIBULAR_PARAMS
        )
        self.reset_qpos = np.array([0.255117, 0.0986484, 0.055195, 0.873403, 0.0601004, -0.481439, -0.0420904, -0.0564917, 0.225645, -0.401411, -0.406475, 0.173944, -0.286439, 0.148107, -0.356301, -0.163804, 0.862655, 1.08342, -1.00542, 1.2902, -1.65793, 0.403836, -0.349622, -0.548692, 0.486564, 0.725597, -1.5453, 1.59281, -1.68319, -0.876678, -1.02327, -0.478287, 0.290077, 0.221364, 0.303845, -0.924201, -0.110137, -0.303845, -0.924201, 0.110137, -0.683618, -0.203336, 0.89779, -0.458954, -1.10791, -0.632235, 0.221666, 0.000938472, -0.602244, 0.0389613, 0.242438, -0.33457, -1.11981, -0.108379, -0.0277884, -0.17833])

        self.locked_joints = dict(locked_joints or {})
        self.locked_info = {}
        for joint, value in self.locked_joints.items():
            env_utils.lock_joint(self.model, joint, joint_angle=value)
            self.locked_info[joint] = utils.joint_addr(self.model, joint)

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

    def _step_callback(self):
        # Force preset values every physics step
        for name, target in self.locked_joints.items():
            jtype, qpos_sl, qvel_sl = self.locked_info[name]
            self.data.qpos[qpos_sl] = float(target)
            self.data.qvel[qvel_sl] = 0.0

        # Recompute derived quantities after clamping
        mujoco.mj_forward(self.model, self.data)
