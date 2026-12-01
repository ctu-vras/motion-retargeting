"""Declarative keypoint format schema loader."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import yaml


@dataclass(frozen=True)
class SkeletonEdge:
    a: str
    b: str
    anchor: Optional[str] = None


@dataclass(frozen=True)
class SiteSpec:
    body: str
    offset: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    ref_joint: Optional[str] = None
    ref_geom: Optional[str] = None
    geom_scale: Tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class CalibrationTarget:
    name: str
    kp_a: str
    kp_b: str
    geoms: List[Tuple[str, int]]


@dataclass(frozen=True)
class FormatSpec:
    """Complete declarative specification for a keypoint format and its MIMo bindings."""

    name: str
    site_prefix: str
    keypoints: List[str]
    skeleton: List[SkeletonEdge] = field(default_factory=list)
    sites: Dict[str, SiteSpec] = field(default_factory=dict)
    calibration_targets: List[CalibrationTarget] = field(default_factory=list)
    orientation_specs: Dict[str, Dict[str, Tuple[str, str]]] = field(default_factory=dict)

    @property
    def pairs(self) -> List[Tuple[str, str]]:
        return [(edge.a, edge.b) for edge in self.skeleton]

    @property
    def skeleton_tuples(self) -> List[Tuple[Tuple[str, str], Optional[str]]]:
        return [((edge.a, edge.b), edge.anchor) for edge in self.skeleton]

    @property
    def calibration_target_dicts(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": tgt.name,
                "kp_a": tgt.kp_a,
                "kp_b": tgt.kp_b,
                "geoms": list(tgt.geoms),
            }
            for tgt in self.calibration_targets
        ]


def _as_vec3(val: Any, field_name: str) -> Tuple[float, float, float]:
    if val is None:
        return (0.0, 0.0, 0.0)
    if len(val) != 3:
        raise ValueError(f"Expected 3 floats for '{field_name}', got {val}")
    return (float(val[0]), float(val[1]), float(val[2]))


def _resolve_format_path(format_ref: str | Path) -> Path:
    candidate = Path(format_ref)
    if candidate.is_file():
        return candidate

    repo_formats = Path(__file__).resolve().parent.parent / "assets" / "formats"
    for suffix in ("", ".yml", ".yaml"):
        p = repo_formats / f"{format_ref}{suffix}"
        if p.is_file():
            return p

    raise FileNotFoundError(
        f"Could not find keypoint format '{format_ref}' (checked file path and {repo_formats})."
    )


def load_format(format_ref: str | Path) -> FormatSpec:
    """Load and validate a keypoint format YAML specification."""
    path = _resolve_format_path(format_ref)
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    name = str(raw.get("name") or path.stem)
    site_prefix = str(raw.get("site_prefix", "kp:"))
    keypoints = [str(k) for k in (raw.get("keypoints") or [])]
    if not keypoints:
        raise ValueError(f"Format '{name}' in {path} defines no keypoints.")
    kp_set = set(keypoints)

    skeleton: List[SkeletonEdge] = []
    for item in raw.get("skeleton") or []:
        a = str(item["a"])
        b = str(item["b"])
        anchor = item.get("anchor")
        anchor_str = str(anchor) if anchor is not None else None
        if a not in kp_set or b not in kp_set:
            raise ValueError(f"Skeleton edge ({a}, {b}) references unknown keypoint in '{name}'.")
        if anchor_str is not None and anchor_str not in {a, b}:
            raise ValueError(f"Skeleton anchor '{anchor_str}' must be '{a}', '{b}', or null.")
        skeleton.append(SkeletonEdge(a=a, b=b, anchor=anchor_str))

    sites: Dict[str, SiteSpec] = {}
    for kp, spec in (raw.get("sites") or {}).items():
        kp_name = str(kp)
        if kp_name not in kp_set:
            raise ValueError(f"Site '{kp_name}' is not in keypoints list for format '{name}'.")
        body = str(spec["body"])
        sites[kp_name] = SiteSpec(
            body=body,
            offset=_as_vec3(spec.get("offset"), f"sites.{kp_name}.offset"),
            ref_joint=str(spec["ref_joint"]) if spec.get("ref_joint") else None,
            ref_geom=str(spec["ref_geom"]) if spec.get("ref_geom") else None,
            geom_scale=_as_vec3(spec.get("geom_scale"), f"sites.{kp_name}.geom_scale"),
        )

    calibration_targets: List[CalibrationTarget] = []
    for tgt in raw.get("calibration_targets") or []:
        kp_a = str(tgt["kp_a"])
        kp_b = str(tgt["kp_b"])
        if kp_a not in kp_set or kp_b not in kp_set:
            raise ValueError(
                f"Calibration target '{tgt['name']}' references unknown keypoint ({kp_a}, {kp_b})."
            )
        geoms = [(str(g[0]), int(g[1])) for g in tgt["geoms"]]
        calibration_targets.append(
            CalibrationTarget(name=str(tgt["name"]), kp_a=kp_a, kp_b=kp_b, geoms=geoms)
        )

    orientation_specs: Dict[str, Dict[str, Tuple[str, str]]] = {}
    for kp, spec in (raw.get("orientation_specs") or {}).items():
        p = spec["primary"]
        s = spec["secondary"]
        orientation_specs[str(kp)] = {
            "primary": (str(p[0]), str(p[1])),
            "secondary": (str(s[0]), str(s[1])),
        }

    return FormatSpec(
        name=name,
        site_prefix=site_prefix,
        keypoints=keypoints,
        skeleton=skeleton,
        sites=sites,
        calibration_targets=calibration_targets,
        orientation_specs=orientation_specs,
    )
