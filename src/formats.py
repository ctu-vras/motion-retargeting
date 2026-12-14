"""Declarative keypoint format schema loader with inheritance and naming aliases."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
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
    coord_suffixes: Tuple[str, str, str] = ("_x", "_y", "_z")
    aliases: Dict[str, str] = field(default_factory=dict)
    direct_mapping: Dict[str, Dict[str, str]] = field(default_factory=dict)
    interpolate_mapping: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    skeleton: List[SkeletonEdge] = field(default_factory=list)
    sites: Dict[str, SiteSpec] = field(default_factory=dict)
    calibration_targets: List[CalibrationTarget] = field(default_factory=list)
    orientation_specs: Dict[str, Dict[str, Tuple[str, str]]] = field(default_factory=dict)
    locked_joints: Dict[str, float] = field(default_factory=dict)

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

    def input_column_map(self) -> Dict[str, Dict[str, str]]:
        """Resolve `{kp: {'x': col_x, 'y': col_y, 'z': col_z}}` from overrides, aliases, and suffixes."""
        sx, sy, sz = self.coord_suffixes
        resolved: Dict[str, Dict[str, str]] = {}
        for kp in self.keypoints:
            if kp in self.direct_mapping:
                spec = self.direct_mapping[kp]
                resolved[kp] = {
                    ax: str(spec[ax])
                    for ax in ("x", "y", "z")
                    if spec.get(ax)
                }
            else:
                base = self.aliases.get(kp, kp)
                resolved[kp] = {
                    "x": f"{base}{sx}",
                    "y": f"{base}{sy}",
                    "z": f"{base}{sz}",
                }
        return resolved


def _as_vec3(val: Any, field_name: str) -> Tuple[float, float, float]:
    if val is None:
        return (0.0, 0.0, 0.0)
    if len(val) != 3:
        raise ValueError(f"Expected 3 floats for '{field_name}', got {val}")
    return (float(val[0]), float(val[1]), float(val[2]))


def _as_suffixes(val: Any) -> Tuple[str, str, str]:
    if val is None:
        return ("_x", "_y", "_z")
    if len(val) != 3:
        raise ValueError(f"Expected 3 coordinate suffixes for 'coord_suffixes', got {val}")
    return (str(val[0]), str(val[1]), str(val[2]))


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


_DICT_MERGE_KEYS = (
    "sites",
    "orientation_specs",
    "aliases",
    "direct_mapping",
    "interpolate_mapping",
    "locked_joints",
)


def _load_merged_raw_format(
    format_ref: str | Path,
    seen: Optional[Set[Path]] = None,
) -> Tuple[Path, Dict[str, Any]]:
    path = _resolve_format_path(format_ref).resolve()
    visited = set(seen or set())
    if path in visited:
        raise ValueError(f"Cyclic 'extends' reference in format file: {path}")
    visited.add(path)

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    base_ref = raw.get("extends")
    if not base_ref:
        return path, raw

    _, base_raw = _load_merged_raw_format(base_ref, seen=visited)
    merged = dict(base_raw)
    for k, v in raw.items():
        if k == "extends":
            continue
        if k in _DICT_MERGE_KEYS and isinstance(base_raw.get(k), dict) and isinstance(v, dict):
            combined = dict(base_raw[k])
            for sub_k, sub_v in v.items():
                if sub_v is None:
                    combined.pop(sub_k, None)
                else:
                    combined[sub_k] = sub_v
            merged[k] = combined
        else:
            merged[k] = v

    if "name" not in raw:
        merged["name"] = path.stem
    return path, merged


def load_format(format_ref: str | Path) -> FormatSpec:
    """Load and validate a keypoint format YAML specification (supporting `extends`)."""
    path, raw = _load_merged_raw_format(format_ref)

    name = str(raw.get("name") or path.stem)
    site_prefix = str(raw.get("site_prefix", "kp:"))
    coord_suffixes = _as_suffixes(raw.get("coord_suffixes"))
    keypoints = [str(k) for k in (raw.get("keypoints") or [])]
    if not keypoints:
        raise ValueError(f"Format '{name}' in {path} defines no keypoints.")
    kp_set = set(keypoints)

    aliases = {str(k): str(v) for k, v in (raw.get("aliases") or {}).items()}
    for kp in aliases:
        if kp not in kp_set:
            raise ValueError(f"Alias '{kp}' is not in keypoints list for format '{name}'.")

    direct_mapping: Dict[str, Dict[str, str]] = {}
    for kp, spec in (raw.get("direct_mapping") or {}).items():
        kp_name = str(kp)
        if kp_name not in kp_set:
            raise ValueError(f"direct_mapping '{kp_name}' is not in keypoints list for format '{name}'.")
        direct_mapping[kp_name] = {
            ax: str(spec[ax]) for ax in ("x", "y", "z") if spec and spec.get(ax)
        }

    interpolate_mapping = dict(raw.get("interpolate_mapping") or {})
    for kp, spec in interpolate_mapping.items():
        if str(kp) not in kp_set:
            raise ValueError(f"interpolate_mapping '{kp}' is not in keypoints list for format '{name}'.")
        if str(spec.get("a")) not in kp_set or str(spec.get("b")) not in kp_set:
            raise ValueError(f"interpolate_mapping '{kp}' references unknown keypoint in '{name}'.")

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

    locked_joints = {
        str(j): float(val)
        for j, val in (raw.get("locked_joints") or {}).items()
        if val is not None
    }

    return FormatSpec(
        name=name,
        site_prefix=site_prefix,
        keypoints=keypoints,
        coord_suffixes=coord_suffixes,
        aliases=aliases,
        direct_mapping=direct_mapping,
        interpolate_mapping=interpolate_mapping,
        skeleton=skeleton,
        sites=sites,
        calibration_targets=calibration_targets,
        orientation_specs=orientation_specs,
        locked_joints=locked_joints,
    )
