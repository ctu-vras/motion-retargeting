#!/usr/bin/env python3
"""Unified CLI entrypoint for the motion retargeting pipeline."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path


def _ensure_paths_on_path() -> None:
    """Allow running as script or module and importing libs/MIMo without editable install."""
    repo_root = Path(__file__).resolve().parent.parent
    mimo_root = repo_root / "libs" / "MIMo"
    for p in (repo_root, mimo_root):
        if p.is_dir() and str(p) not in sys.path:
            sys.path.insert(0, str(p))


_ensure_paths_on_path()

from contextlib import nullcontext  # noqa: E402
import pandas as pd  # noqa: E402
from tqdm.contrib.logging import logging_redirect_tqdm  # noqa: E402

from src.config import PipelineConfig, load_config  # noqa: E402
from src.logging_utils import setup_logging  # noqa: E402
from src.preprocess.keypoints import preprocess_keypoints  # noqa: E402
from src.resize.calibration import fit_distance_to_geom_size  # noqa: E402
from src.resize.scene import (  # noqa: E402
    build_retarget_scene,
    compute_sizes_from_calibration,
    resize_scene,
)
from src.retarget.keypoints import retarget  # noqa: E402
from src.retarget.simulate import simulate  # noqa: E402

logger = logging.getLogger("src.pipeline" if __name__ == "__main__" else __name__)


def run_pipeline(cfg: PipelineConfig) -> None:
    """Execute the configured retargeting pipeline stages."""
    fmt = cfg.format_spec
    t_total = time.perf_counter()
    logger.info(
        "Starting pipeline (data_dir=%s, format=%s, version=%s, age=%.1f, ignore_kps=%s)",
        cfg.data_dir,
        fmt.name,
        cfg.mimo_version,
        cfg.age,
        cfg.ignore_kps,
    )

    has_rich = any(type(h).__name__ == "RichHandler" for h in logging.getLogger().handlers)
    log_ctx = nullcontext() if has_rich else logging_redirect_tqdm()

    with log_ctx:
        if cfg.preprocess:
            t0 = time.perf_counter()
            logger.info("[1/6] Preprocessing keypoints...")
            cfg.keypoints_csv.parent.mkdir(parents=True, exist_ok=True)
            cfg.skeletons_dir.mkdir(parents=True, exist_ok=True)
            preprocess_keypoints(
                input_name=str(cfg.input_file),
                config=cfg,
                output_name=str(cfg.keypoints_csv),
                start_frame=cfg.start_frame,
                end_frame=cfg.end_frame,
                skeleton_dir=str(cfg.skeletons_dir),
            )
            logger.debug("Preprocessing finished in %.2f s", time.perf_counter() - t0)

        if cfg.calibrate:
            t0 = time.perf_counter()
            logger.info("[2/6] Calibrating MIMo geom sizes...")
            cfg.calibration_file.parent.mkdir(parents=True, exist_ok=True)
            fit_distance_to_geom_size(
                scene_xml_path=str(cfg.base_scene_xml),
                base_age=cfg.age,
                format_spec=fmt,
                size_range=(0.5, 2.0),
                n_samples=5,
                out_json_path=str(cfg.calibration_file),
            )
            logger.debug("Calibration finished in %.2f s", time.perf_counter() - t0)

        if cfg.compute_sizes:
            t0 = time.perf_counter()
            logger.info("[3/6] Computing sizes and resizing MIMo...")
            cfg.sizes_json.parent.mkdir(parents=True, exist_ok=True)
            cfg.resized_scene_xml.parent.mkdir(parents=True, exist_ok=True)
            custom_sizes = compute_sizes_from_calibration(
                calibration_path=str(cfg.calibration_file),
                keypoints_path=str(cfg.keypoints_standard_csv),
                output_path=str(cfg.sizes_json),
                site_prefix=fmt.site_prefix,
            )
            resize_scene(
                base_age=cfg.age,
                scene_xml_path=str(cfg.base_scene_xml),
                custom_sizes=custom_sizes,
                output_scene=str(cfg.resized_scene_xml),
                format_spec=fmt,
            )
            logger.debug("Resizing finished in %.2f s", time.perf_counter() - t0)

        if cfg.add_mocaps:
            t0 = time.perf_counter()
            logger.info("[4/6] Adding and baking mocap targets...")
            cfg.final_scene_xml.parent.mkdir(parents=True, exist_ok=True)
            build_retarget_scene(
                resized_scene_path=str(cfg.resized_scene_xml),
                output_scene_path=str(cfg.final_scene_xml),
                data_path=str(cfg.keypoints_standard_csv),
                ignore_kps=cfg.ignore_kps,
                site_prefix=fmt.site_prefix,
                solref="0.001 1",
                solimp="0.99 0.995 0.0001",
            )
            logger.debug("Mocap scene build finished in %.2f s", time.perf_counter() - t0)

        if cfg.retarget:
            t0 = time.perf_counter()
            logger.info("[5/6] Retargeting motion...")
            cfg.retargeted_dir.mkdir(parents=True, exist_ok=True)
            fps = 1.0 / cfg.timestep if cfg.timestep > 0 else 30.0
            orig_cols = (
                list(pd.read_csv(cfg.input_file, nrows=0).columns)
                if cfg.input_file.is_file()
                else None
            )
            retarget(
                scene_xml_path=str(cfg.final_scene_xml),
                csv_path=str(cfg.keypoints_standard_csv),
                out_path=str(cfg.retargeted_dir),
                site_prefix=fmt.site_prefix,
                orientation_specs=fmt.orientation_specs,
                direct_mapping=fmt.input_column_map(),
                original_columns=orig_cols,
                locked_joints=fmt.locked_joints,
                fps=fps,
                use_orientation=cfg.use_orientation,
                ignore_kps=cfg.ignore_kps,
                steps_per_frame=cfg.steps_per_frame,
                steps_init=cfg.steps_init,
            )
            logger.debug("Retargeting finished in %.2f s", time.perf_counter() - t0)

        if cfg.simulate:
            t0 = time.perf_counter()
            logger.info("[6/6] Simulating sensorimotor experience...")
            cfg.simulated_dir.mkdir(parents=True, exist_ok=True)
            simulate(
                scene_xml_path=str(cfg.resized_scene_xml),
                csv_path=str(cfg.qpos_csv),
                out_path=str(cfg.simulated_dir),
                touch_scale=cfg.touch_scale,
                locked_joints=fmt.locked_joints,
                render_touch=cfg.render_touch,
                render_vision=cfg.render_vision,
                render_scene=cfg.render_scene,
                camera_name=cfg.camera_name,
                camera_target=cfg.camera_target,
                camera_pos=cfg.camera_pos,
                camera_orientation=cfg.camera_orientation,
                background_color=cfg.background_color,
            )
            logger.debug("Simulation finished in %.2f s", time.perf_counter() - t0)

    logger.info("Completed retargeting in %.2f s.", time.perf_counter() - t_total)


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
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity level (default: INFO).",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Shortcut for --log-level DEBUG.",
    )
    parser.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="Shortcut for --log-level WARNING.",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="Optional path to save full pipeline logs.",
    )
    args = parser.parse_args()

    level = "DEBUG" if args.verbose else ("WARNING" if args.quiet else args.log_level)
    setup_logging(level=level, log_file=args.log_file)

    config_path = args.config_opt or args.config_pos or "data/example/config.yml"
    cfg = load_config(config_path)
    run_pipeline(cfg)


if __name__ == "__main__":
    main()
