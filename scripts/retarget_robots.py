import argparse
import subprocess
import sys
from pathlib import Path
import yaml  # Requires 'pip install PyYAML'
import mujoco
import xml.etree.ElementTree as ET
import os


def parse_args():
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "config_file",
        nargs="?",  # Makes the argument optional
        default="data/example/config.yml",
    )
    return parser.parse_args()


def is_true(value):
    """Checks if a config value should be treated as True."""
    if value is None:
        return False
    return str(value).lower() in ('true', '1')


def run_command(cmd_list, stage_name=""):
    """Runs a subprocess command, prints it, and exits on failure."""
    print(f"\n--- [{stage_name}] ---")
    print(f">>> Running: python {' '.join(cmd_list[1:])}")
    subprocess.run(cmd_list, check=True, text=True)


def prepare_robot(data_dir, robot_path):
    """Prepares the humanoid robot by loading <include> elements and adjusting paths."""

    print("--- [Preparation Humanoid Robot] ---")

    output_path = data_dir / "scenes/robot.xml"

    print(f"Loading and flattening model from: {robot_path}")
    model = mujoco.MjModel.from_xml_path(robot_path)
    mujoco.mj_saveLastXML(str(output_path), model)

    tree = ET.parse(output_path)
    root = tree.getroot()

    camera_name = "top"
    worldbody = root.find('worldbody')

    new_camera = ET.Element('camera')
    new_camera.set('name', camera_name)
    new_camera.set('pos', '0 0 2')
    new_camera.set('euler', '0 0 90')
    new_camera.set('mode', 'fixed')

    worldbody.append(new_camera)

    # Get the absolute directory for the meshdir.
    compiler_tag = root.find('.//compiler')
    meshdir = compiler_tag.get('meshdir')
    print(f"Found original meshdir: {meshdir}")
    meshdir_abs = (Path(robot_path).parent.resolve() / meshdir).resolve()

    # Create the new relative path for the meshdir based on the output path.
    meshdir_new = os.path.relpath(meshdir_abs, output_path.parent.resolve())
    print(f"Calculated new relative meshdir: {meshdir_new}")

    compiler_tag.set('meshdir', meshdir_new)
    tree.write(str(output_path), encoding='utf-8', xml_declaration=True)
    print(f"Successfully updated and saved: {output_path}")


def main():

    args = parse_args()
    config_path = Path(args.config_file)

    # Load the config file.
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # Read config variables with defaults.
    data_dir = config_path.parent
    input_path = data_dir / config.get('input_file')
    ignore_kps = config.get('ignore_kps', "[]")
    start_frame = config.get('start_frame', 0)
    end_frame = config.get('end_frame', 0)
    robot_path = config.get('robot_path')

    # Create the dictionaries.
    folders = [
        # data_dir / "calibration",
        data_dir / "preprocessed",
        data_dir / "skeletons",
        # data_dir / "resized",
        data_dir / "retargeted",
        data_dir / "scenes",
        data_dir / "videos",
        data_dir / "simulated",
    ]
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)

    # Read the run flags.
    preprocess = is_true(config.get('preprocess'))
    add_mocaps = is_true(config.get('add_mocaps'))
    retarget = is_true(config.get('retarget'))
    simulate = is_true(config.get('simulate'))
    move = is_true(config.get('move'))
    visualize = is_true(config.get('visualize'))

    # Prepare the robot XML file.
    prepare_robot(data_dir, robot_path)

    # --- Pipeline Stages ---

    if preprocess:
        run_command([
            sys.executable, "-m", "src.preprocess.to_body25",
            "--input", str(input_path),
            "--output", str(data_dir / "preprocessed/body25.csv"),
            "--skeleton-dir", str(data_dir / "skeletons"),
            "--start-frame", str(start_frame),
            "--end-frame", str(end_frame),
            "--config", str(config_path),
            "--robot_path", str(robot_path)
        ], stage_name="to_body25")

    if add_mocaps:
        run_command([
            sys.executable, "-m", "src.resize.add_mocaps",
            "--input", str(data_dir / "scenes/robot.xml"),
            "--output", str(data_dir / "scenes/mocaps.xml"),
            "--data", str(data_dir / "preprocessed/body25_standard.csv"),
            "--ignore_kps", ignore_kps,
        ], stage_name="add_mocaps")

        run_command([
            sys.executable, "-m", "src.resize.fix_mocaps",
            "--input", str(data_dir / "scenes/mocaps.xml"),
            "--output", str(data_dir / "scenes/final.xml"),
            "--is_robot",
        ], stage_name="fix_mocaps")

    if retarget:
        run_command([
            sys.executable, "-m", "src.retarget.keypoints",
            "--scene", str(data_dir / "scenes/final.xml"),
            "--data", str(data_dir / "preprocessed/body25_standard.csv"),
            "--output", str(data_dir / "retargeted"),
            "--steps_per_frame", "100",
            "--ignore_kps", ignore_kps,
            "--is_robot",
        ], stage_name="retarget_keypoints")

    if simulate:
        run_command([
            sys.executable, "-m", "src.retarget.simulate",
            "--scene", str(data_dir / "scenes/final.xml"),
            "--qpos", str(data_dir / "retargeted/qpos.csv"),
            "--output", str(data_dir / "simulated"),
            "--render_scene",
            "--is_robot"
        ], stage_name="simulate")

    if move:
        run_command([
            sys.executable, "-m", "src.retarget.move",
            "--scene", str(data_dir / "scenes/final.xml"),
            "--data", str(data_dir / "preprocessed/body25_standard.csv"),
            "--is_robot",
        ], stage_name="move")

    if visualize:
        run_command([
            sys.executable, "-m", "src.visualize.retargeting",
            "--data", str(data_dir / "preprocessed/body25_standard.csv"),
            "--retargeted", str(data_dir / "retargeted/keypoints.csv"),
            "--ignore_kps", ignore_kps,
        ], stage_name="visualize")


if __name__ == "__main__":
    main()
