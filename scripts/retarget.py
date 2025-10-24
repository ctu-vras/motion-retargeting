import os
import subprocess
import yaml
import sys

# --- Load config ---
config_path = sys.argv[1] if len(sys.argv) > 1 else "data/example/config.yml"

with open(config_path, "r") as f:
    cfg = yaml.safe_load(f)

data_dir = cfg.get("data_dir", "data")
input_path = os.path.join(data_dir, cfg.get("input_file", "input.csv"))
mimo_version = cfg.get("mimo_version", "default")
ignore_kps = cfg.get("ignore_kps", "")

# Make directories
folders = [
    "calibration",
    "preprocessed",
    "resized",
    "retargeted",
    "scenes",
    "videos"
]
for folder in folders:
    os.makedirs(os.path.join(data_dir, folder), exist_ok=True)


def run(cmd):
    print(f"\n>>> Running: {cmd}")
    subprocess.run(cmd, shell=True, check=True)


print("CONFIGURATION:")
print(f"  Input CSV:  {input_path}")
print(f"  Output Dir: {data_dir}")


def get_bool(x):
    return str(x).lower() in ["true", "1", "yes"]


# Pipeline stages
if get_bool(cfg.get("preprocess")):
    run(f'python -m src.preprocess.to_body25 --input "{input_path}" '
        f'--output "{data_dir}/preprocessed/body25.csv" '
        f'--config "{config_path}"')

if get_bool(cfg.get("calibrate")):
    run(f'python -m src.resize.calibration '
        f'--output "{data_dir}/calibration/{mimo_version}.json"')

if get_bool(cfg.get("compute_sizes")):
    run(f'python -m src.resize.compute '
        f'--calibration "{data_dir}/calibration/{mimo_version}.json" '
        f'--body25 "{data_dir}/preprocessed/body25_standard.csv" '
        f'--output_sizes "{data_dir}/resized/sizes.json" '
        f'--output_scene "{data_dir}/scenes/resized.xml"')

if get_bool(cfg.get("add_mocaps")):

    # Adjust the input scene for the iCub since no 'resized.xml' will
    # be created for it.
    if "iCub" in config_path:
        inp = "libs/iCub/neuromorphic_body_schema/models/iCub_v2_full_body.xml"
    else:
        inp = "{data_dir}/scenes/resized.xml"

    run(f'python -m src.resize.add_mocaps '
        f'--input "{inp}" '
        f'--output "{data_dir}/scenes/mocaps.xml" '
        f'--data "{data_dir}/preprocessed/body25_standard.csv" '
        f'--ignore_kps "{ignore_kps}"')

    # Adjust the 'meshdir' path in the generated iCub XML so that
    # meshes can be correctly loaded.
    if "iCub" in config_path:

        import xml.etree.ElementTree as ET

        mocap_xml = f"{data_dir}/scenes/mocaps.xml"

        tree = ET.parse(mocap_xml)
        root = tree.getroot()

        compiler = root.find(".//compiler")
        compiler.set(
            "meshdir",
            "../../../libs/iCub/neuromorphic_body_schema/meshes/iCub/"
        )

        tree.write(mocap_xml)

    run(f'python -m src.resize.fix_mocaps '
        f'--input "{data_dir}/scenes/mocaps.xml" '
        f'--output "{data_dir}/scenes/final.xml"')

if get_bool(cfg.get("retarget")):
    run(f'python -m src.retarget.keypoints '
        f'--scene "{data_dir}/scenes/final.xml" '
        f'--data "{data_dir}/preprocessed/body25_standard.csv" '
        f'--output "{data_dir}/retargeted/keypoints.csv" '
        f'--steps_per_frame 1 --ignore_kps "{ignore_kps}"')

if get_bool(cfg.get("visualize")):
    run(f'python -m src.visualize.retargeting '
        f'--data "{data_dir}/preprocessed/body25_standard.csv" '
        f'--retargeted "{data_dir}/retargeted/keypoints.csv" '
        f'--ignore_kps "{ignore_kps}"')
