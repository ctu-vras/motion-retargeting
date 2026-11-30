#!/usr/bin/env python3
"""Unified CLI entrypoint for the motion retargeting pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _ensure_paths_on_path() -> None:
    """Allow running as script or module and importing libs/MIMo without editable installation."""
    repo_root = Path(__file__).resolve().parent.parent
    mimo_root = repo_root / "libs" / "MIMo"
    for p in (repo_root, mimo_root):
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))


_ensure_paths_on_path()

from src.config import PipelineConfig, load_config  # noqa: E402
from src.preprocess.to_body25 import convert_to_body_25  # noqa: E402
from src.resize.add_mocaps import add_all  # noqa: E402
from src.resize.calibration import TARGETS, fit_distance_to_geom_size  # noqa: E402
from src.resize.compute import compute_sizes_from_calibration, resize_scene  # noqa: E402
from src.resize.fix_mocaps import bake_mocaps_from_env, disable_collisions_for_mocaps  # noqa: E402
from src.retarget.keypoints import retarget  # noqa: E402
from src.retarget.simulate import simulate  # noqa: E402


def run_pipeline(cfg: PipelineConfig) -> None:
    """Execute the configured retargeting pipeline stages."""
    print(
        f"Running pipeline (data_dir={cfg.data_dir}, version={cfg.mimo_version}, "
        f"age={cfg.age}, ignore_kps={cfg.ignore_kps})"
    )

    if cfg.preprocess:
        print("[1/6] Preprocessing keypoints...")
        cfg.body25_csv.parent.mkdir(parents=True, exist_ok=True)
        cfg.skeletons_dir.mkdir(parents=True, exist_ok=True)
        convert_to_body_25(
            input_name=str(cfg.input_file),
            config=cfg,
            output_name=str(cfg.body25_csv),
            start_frame=cfg.start_frame,
            end_frame=cfg.end_frame,
            skeleton_dir=str(cfg.skeletons_dir),
        )

    if cfg.calibrate:
        print("[2/6] Calibrating MIMo geom sizes...")
        cfg.calibration_file.parent.mkdir(parents=True, exist_ok=True)
        fit_distance_to_geom_size(
            scene_xml_path=str(cfg.base_scene_xml),
            base_age=cfg.age,
            targets=TARGETS,
            size_range=(0.5, 2.0),
            n_samples=5,
            out_json_path=str(cfg.calibration_file),
        )

    if cfg.compute_sizes:
        print("[3/6] Computing sizes and resizing MIMo...")
        cfg.sizes_json.parent.mkdir(parents=True, exist_ok=True)
        cfg.resized_scene_xml.parent.mkdir(parents=True, exist_ok=True)
        custom_sizes = compute_sizes_from_calibration(
            calibration_path=str(cfg.calibration_file),
            body25_path=str(cfg.body25_standard_csv),
            output_path=str(cfg.sizes_json),
        )
        resize_scene(
            base_age=cfg.age,
            scene_xml_path=str(cfg.base_scene_xml),
            custom_sizes=custom_sizes,
            output_scene=str(cfg.resized_scene_xml),
        )

    if cfg.add_mocaps:
        print("[4/6] Adding and baking mocap targets...")
        cfg.final_scene_xml.parent.mkdir(parents=True, exist_ok=True)
        add_all(
            path_in=str(cfg.resized_scene_xml),
            path_out=str(cfg.mocaps_scene_xml),
            data_path=str(cfg.body25_standard_csv),
            ignore_kps=cfg.ignore_kps,
            solref="0.001 1",
            solimp="0.99 0.995 0.0001",
        )
        bake_mocaps_from_env(
            scene_xml_path=str(cfg.mocaps_scene_xml),
            out_xml_path=str(cfg.final_scene_xml),
        )
        disable_collisions_for_mocaps(
            path_in=str(cfg.final_scene_xml),
            path_out=str(cfg.final_scene_xml),
        )

    if cfg.retarget:
        print("[5/6] Retargeting motion...")
        cfg.retargeted_dir.mkdir(parents=True, exist_ok=True)
        fps = 1.0 / cfg.timestep if cfg.timestep > 0 else 30.0
        retarget(
            scene_xml_path=str(cfg.final_scene_xml),
            csv_path=str(cfg.body25_standard_csv),
            out_path=str(cfg.retargeted_dir),
            fps=fps,
            use_orientation=cfg.use_orientation,
            ignore_kps=cfg.ignore_kps,
            steps_per_frame=cfg.steps_per_frame,
            steps_init=cfg.steps_init,
        )

    if cfg.simulate:
        print("[6/6] Simulating sensorimotor experience...")
        cfg.simulated_dir.mkdir(parents=True, exist_ok=True)
        simulate(
            scene_xml_path=str(cfg.resized_scene_xml),
            csv_path=str(cfg.qpos_csv),
            out_path=str(cfg.simulated_dir),
            touch_scale=cfg.touch_scale,
            render_touch=cfg.render_touch,
            render_vision=cfg.render_vision,
            render_scene=cfg.render_scene,
        )

    print("Completed retargeting.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the motion retargeting pipeline.")
    parser.add_argument(
        "config_pos",
        nargs="?",
        default=None,
        help="Path to YAML config (default: data/example/config.yml).",
    )
    parser.add_argument(
        "--config",
        dest="config_opt",
        default=None,
        help="Path to YAML config (alternative flag form).",
    )
    args = parser.parse_args()
    config_path = args.config_opt or args.config_pos or "data/example/config.yml"
    cfg = load_config(config_path)
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
