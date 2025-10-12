import yaml
from movement_sequence import MovementFrame
from keypoint_utils import CoordinateSuffixes
from core import config
import operations

nt_coordinate_suffixes: CoordinateSuffixes = CoordinateSuffixes("_1", "_2", "_3")
nt_frame: MovementFrame = MovementFrame.from_csv("data/NT_all_data.csv", config.NT_MULTIVIEW_KEYPOINT_NAMES, nt_coordinate_suffixes)
nt_frame.add_midpoint("MidHip", "LeftHip", "RightHip")
nt_frame.add_midpoint("MidShoulder", "LeftShoulder", "RightShoulder")

nt_bone_length: dict[
    str, float] = operations.distance.calculate_median_distances_for_keypoint_pairs(nt_frame, config.NT_KEYPOINT_PAIRS)

yaml.dump(nt_bone_length, open("data/NT_bone_length.yaml", "w"))

print(nt_bone_length)