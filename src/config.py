from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import yaml

from src.formats import FormatSpec, load_format


@dataclass
class PipelineConfig:
    """Validated configuration for the motion retargeting pipeline."""

    input_file: Path
    data_dir: Path
    calibration_file: Path
    format: str
    format_spec: FormatSpec

    # Stage toggles
    preprocess: bool = True
    calibrate: bool = False
    compute_sizes: bool = True
    add_mocaps: bool = True
    retarget: bool = True
    simulate: bool = True

    # MIMo settings
    mimo_version: str = "v1"
    age: float = 6.0

    # Data & preprocessing settings
    units_to_meters: float = 1.0
    timestep: float = 0.0333
    start_frame: Optional[int] = None
    end_frame: Optional[int] = None
    ignore_columns: List[int] = field(default_factory=list)
    ignore_rows: List[int] = field(default_factory=list)
    ignore_kps: List[str] = field(default_factory=list)

    # Retargeting settings
    steps_per_frame: int = 100
    steps_init: int = 100
    use_orientation: bool = False

    # Simulation & rendering settings
    touch_scale: float = 1.0
    render_touch: bool = False
    render_vision: bool = False
    render_scene: bool = False
    camera_name: str = "top"
    camera_target: Optional[str] = None
    camera_pos: Optional[Tuple[float, float, float]] = None
    camera_orientation: Optional[Tuple[float, float, float]] = None
    background_color: Optional[Tuple[float, float, float]] = None

    @property
    def base_scene_xml(self) -> Path:
        return Path("assets") / "scenes" / self.mimo_version / "calibration.xml"

    @property
    def keypoints_csv(self) -> Path:
        return self.data_dir / "preprocessed" / "keypoints.csv"

    @property
    def keypoints_standard_csv(self) -> Path:
        return self.data_dir / "preprocessed" / "keypoints_standard.csv"

    @property
    def skeletons_dir(self) -> Path:
        return self.data_dir / "skeletons"

    @property
    def sizes_json(self) -> Path:
        return self.data_dir / "resized" / "sizes.json"

    @property
    def resized_scene_xml(self) -> Path:
        return self.data_dir / "scenes" / "resized.xml"

    @property
    def final_scene_xml(self) -> Path:
        return self.data_dir / "scenes" / "final.xml"

    @property
    def retargeted_dir(self) -> Path:
        return self.data_dir / "retargeted"

    @property
    def qpos_csv(self) -> Path:
        return self.retargeted_dir / "qpos.csv"

    @property
    def simulated_dir(self) -> Path:
        return self.data_dir / "simulated"


def _as_int_or_none(val: Any) -> Optional[int]:
    if val is None or val == "":
        return None
    return int(val)


def _as_vec3_or_none(val: Any, field_name: str) -> Optional[Tuple[float, float, float]]:
    if val is None or val == "":
        return None
    if len(val) != 3:
        raise ValueError(f"Expected 3 numbers for '{field_name}', got {val}")
    return (float(val[0]), float(val[1]), float(val[2]))


def _parse_rgb_color(val: Any) -> Optional[Tuple[float, float, float]]:
    """Parse RGB color as hex ('#rrggbb'), 0..1 floats, or 0..255 ints into [0, 1] floats."""
    if val is None or val == "":
        return None
    if isinstance(val, str):
        s = val.strip().lstrip("#")
        if len(s) != 6:
            raise ValueError(f"Invalid hex color '{val}'; expected '#RRGGBB'.")
        return tuple(int(s[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]
    rgb = _as_vec3_or_none(val, "background_color")
    assert rgb is not None
    if max(rgb) > 1.0:
        rgb = (rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)
    if any(c < 0.0 or c > 1.0 for c in rgb):
        raise ValueError(f"background_color values must be in [0, 1] or [0, 255], got {val}")
    return rgb


def load_config(config_path: str | Path) -> PipelineConfig:
    """Load and validate a YAML pipeline configuration."""
    cfg_path = Path(config_path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    if "input_file" not in raw or not raw["input_file"]:
        raise ValueError(f"'input_file' is required in {cfg_path}")

    data_dir = Path(raw["data_dir"]) if raw.get("data_dir") else cfg_path.parent
    mimo_version = str(raw.get("mimo_version") or "v1")
    if mimo_version not in {"v1", "v2"}:
        raise ValueError(f"Unsupported mimo_version '{mimo_version}'; expected 'v1' or 'v2'.")

    age = float(raw.get("age", 6.0))
    if not (0.0 <= age <= 24.0):
        raise ValueError(f"Invalid age {age}; MIMo supports ages between 0 and 24 months.")

    calibrate = bool(raw.get("calibrate", False))
    if raw.get("calibration_file"):
        calibration_file = Path(raw["calibration_file"])
    elif calibrate:
        calibration_file = data_dir / "calibration" / f"{mimo_version}.json"
    else:
        calibration_file = Path("assets") / "calibration" / f"{mimo_version}.json"

    format_ref = str(raw.get("format") or "body25")
    format_spec = load_format(format_ref)

    ignore_rows = raw.get("ignore_rows", raw.get("ignore rows", [])) or []

    return PipelineConfig(
        input_file=Path(raw["input_file"]),
        data_dir=data_dir,
        calibration_file=calibration_file,
        format=format_ref,
        format_spec=format_spec,
        preprocess=bool(raw.get("preprocess", True)),
        calibrate=calibrate,
        compute_sizes=bool(raw.get("compute_sizes", True)),
        add_mocaps=bool(raw.get("add_mocaps", True)),
        retarget=bool(raw.get("retarget", True)),
        simulate=bool(raw.get("simulate", True)),
        mimo_version=mimo_version,
        age=age,
        units_to_meters=float(raw.get("units_to_meters", 1.0)),
        timestep=float(raw.get("timestep", 0.0333)),
        start_frame=_as_int_or_none(raw.get("start_frame")),
        end_frame=_as_int_or_none(raw.get("end_frame")),
        ignore_columns=[int(c) for c in (raw.get("ignore_columns") or [])],
        ignore_rows=[int(r) for r in ignore_rows],
        ignore_kps=[str(k) for k in (raw.get("ignore_kps") or [])],
        steps_per_frame=int(raw.get("steps_per_frame", 100)),
        steps_init=int(raw.get("steps_init", 100)),
        use_orientation=bool(raw.get("use_orientation", False)),
        touch_scale=float(raw.get("touch_scale", 1.0)),
        render_touch=bool(raw.get("render_touch", False)),
        render_vision=bool(raw.get("render_vision", False)),
        render_scene=bool(raw.get("render_scene", False)),
        camera_name=str(raw.get("camera_name") or "top"),
        camera_target=str(raw["camera_target"]) if raw.get("camera_target") else None,
        camera_pos=_as_vec3_or_none(raw.get("camera_pos"), "camera_pos"),
        camera_orientation=_as_vec3_or_none(raw.get("camera_orientation"), "camera_orientation"),
        background_color=_parse_rgb_color(raw.get("background_color")),
    )
