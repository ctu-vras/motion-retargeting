import argparse
import json
import logging
import os
import xml.etree.ElementTree as ET

import numpy as np

from mimoGrowth.growth import adjust_mimo_to_age
from mimoGrowth.scene import delete_growth_scene
from src.envs.growth import MIMoGrowthEnv
from src.formats import FormatSpec, load_format
from src.logging_utils import progress_iter, setup_logging
from src.resize.scene import inject_format_sites_to_file

logger = logging.getLogger(__name__)


def fit_distance_to_geom_size(
    scene_xml_path: str,
    base_age: float,
    format_spec: FormatSpec,
    size_range: tuple[float, float],
    n_samples: int,
    out_json_path: str,
):
    """Fit linear relation between keypoint (site) distance and geom size for `format_spec`."""
    targets = format_spec.calibration_target_dicts
    if not targets:
        raise ValueError(f"Format '{format_spec.name}' defines no calibration_targets.")

    growth_scene = adjust_mimo_to_age(base_age, scene_xml_path)
    base_tree = ET.parse(growth_scene)
    base_root = base_tree.getroot()
    delete_growth_scene(growth_scene)

    base_sizes = {}
    for g in base_root.findall(".//geom"):
        name = g.get("name")
        if not name:
            continue
        size = g.get("size")
        for i, s in enumerate(size.split()):
            base_sizes[name, i] = float(s)

    results = {}
    for tgt in progress_iter(targets, desc="Calibrating", unit="target", total=len(targets)):
        name = tgt["name"]
        kp_a = tgt["kp_a"]
        kp_b = tgt["kp_b"]
        geoms = list(tgt["geoms"])
        geom_names = [g[0] for g in geoms]
        geom_idxs = [g[1] for g in geoms]

        geom_base_sizes = {g: base_sizes.get((g, i), None) for g, i in zip(geom_names, geom_idxs)}
        if any(L0 is None or L0 <= 0 for L0 in geom_base_sizes.values()):
            raise ValueError(f"[{name}] scale mode needs valid original lengths for all geoms: {geom_base_sizes}")

        lo, hi = map(float, size_range)
        sample_ratios = np.linspace(lo, hi, int(n_samples))
        sample_dists = np.zeros_like(sample_ratios)

        for num, ratio in enumerate(sample_ratios):
            custom_sizes = {
                (geom_name, idx): geom_base_sizes[geom_name] * ratio
                for geom_name, idx in zip(geom_names, geom_idxs)
            }
            new_scene = adjust_mimo_to_age(
                base_age,
                os.path.abspath(scene_xml_path),
                custom_sizes,
            )
            inject_format_sites_to_file(new_scene, format_spec)

            env = MIMoGrowthEnv(new_scene)
            try:
                env.reset()
                sample_dists[num] = np.linalg.norm(
                    env.data.site(f"{format_spec.site_prefix}{kp_a}").xpos
                    - env.data.site(f"{format_spec.site_prefix}{kp_b}").xpos
                )
            finally:
                env.close()
                delete_growth_scene(new_scene)

        a, b = np.polyfit(sample_dists, sample_ratios, 1)
        pred_ratios = a * sample_dists + b
        r2 = 1.0 - np.sum((sample_ratios - pred_ratios) ** 2) / (
            np.sum((sample_ratios - np.mean(sample_ratios)) ** 2) + 1e-12
        )

        results[name] = {
            "fit": {"a": float(a), "b": float(b), "r2": float(r2)},
            "geom_original_sizes": {g: (None if L0 is None else float(L0)) for g, L0 in geom_base_sizes.items()},
            "geom_names": geom_names,
            "geom_idxs": geom_idxs,
            "kp_a": kp_a,
            "kp_b": kp_b,
        }
        logger.debug("Calibrated target '%s' (%s-%s): a=%.4f, b=%.4f, r2=%.6f", name, kp_a, kp_b, a, b, r2)

    os.makedirs(os.path.dirname(out_json_path) or ".", exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    min_name, min_r2 = min(
        ((k, v["fit"]["r2"]) for k, v in results.items()),
        key=lambda item: item[1],
    )
    logger.info(
        "Saved %d calibration targets to %s (min R²=%.6f on '%s')",
        len(results),
        out_json_path,
        min_r2,
        min_name,
    )
    if min_r2 < 0.99:
        logger.warning(
            "Low calibration linearity (R²=%.4f on '%s'); verify calibration_targets geoms.",
            min_r2,
            min_name,
        )


if __name__ == "__main__":
    setup_logging()
    ap = argparse.ArgumentParser()
    ap.add_argument("--format", default="body25", help="Keypoint format name or YAML path")
    ap.add_argument("--age", type=float, default=6.0, help="Age for base MIMo")
    ap.add_argument("--samples", type=int, default=5, help="Number of ratio samples")
    ap.add_argument("--range", type=float, default=2.0, help="Range of ratios to sample")
    ap.add_argument("--output", type=str, default="assets/calibration/v1.json")
    ap.add_argument("--scene", type=str, default="assets/scenes/v1/calibration.xml")
    args = ap.parse_args()

    fit_distance_to_geom_size(
        scene_xml_path=args.scene,
        base_age=args.age,
        format_spec=load_format(args.format),
        size_range=(1 / args.range, args.range),
        n_samples=args.samples,
        out_json_path=args.output,
    )
