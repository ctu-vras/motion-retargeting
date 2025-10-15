import json
import io
import copy
import numpy as np
import xml.etree.ElementTree as ET
import mujoco

from mimoEnv.envs.mimo_env import MIMoEnv


# ---------- Simulation environment ----------

class MIMoGrowthEnv(MIMoEnv):
    def __init__(self, scene):
        super().__init__(scene, age=None)
    def is_failure(self, achieved_goal, desired_goal):
        return False
    def is_truncated(self):
        return False
    def sample_goal(self):
        return np.zeros((0,))
    def get_achieved_goal(self):
        return np.zeros((0,))
    def reset_model(self):
        self.set_state(self.init_qpos, self.init_qvel)
        return self._get_obs()