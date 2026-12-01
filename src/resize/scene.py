"""Consolidated MIMo scene resizing and mocap-constraint builder."""

from __future__ import annotations

import copy
import json
import logging
import os
import shutil
import xml.etree.ElementTree as ET
from typing import Any, Dict, Iterable, Optional, Set, Tuple

import mujoco
import numpy as np
import pandas as pd

from mimoGrowth.growth import adjust_mimo_to_age
from mimoGrowth.scene import delete_growth_scene
from src.envs.growth import MIMoGrowthEnv
from src.formats import FormatSpec
from src.io.keypoints import active_keypoints_in_df, median_pair_distance

logger = logging.getLogger(__name__)


# ---------- XML helpers ----------

def _indent_xml(elem: ET.Element, level: int = 0) -> None:
    indent = "\n" + level * "  "
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = indent + "  "
        for child in elem:
            _indent_xml(child, level + 1)
        if not elem.tail or not elem.tail.strip():
            elem.tail = indent
    elif level and (not elem.tail or not elem.tail.strip()):
        elem.tail = indent


def _get_or_create(root: ET.Element, tag: str) -> ET.Element:
    el = root.find(tag)
    if el is None:
        el = ET.SubElement(root, tag)
    return el


def _find_parent(root: ET.Element, child: ET.Element) -> Tuple[Optional[ET.Element], int]:
    for parent in root.iter():
        for idx, kid in enumerate(list(parent)):
            if kid is child:
                return parent, idx
    return None, -1


def _quat_from_xmat9(xmat_like: Any) -> np.ndarray:
    m9 = np.asarray(xmat_like, dtype=np.float64).reshape(9).copy()
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, m9)
    return q


def _parse_vec(attr_val: Optional[str], length: int = 3) -> np.ndarray:
    if not attr_val:
        return np.zeros(length, dtype=float)
    parts = [float(x) for x in attr_val.split()]
    out = np.zeros(length, dtype=float)
    out[: min(len(parts), length)] = parts[:length]
    return out


def _geom_size_vec3(geom_el: ET.Element) -> np.ndarray:
    """Expand MuJoCo geom `size` (including 3-float padded spheres/capsules) into `[sx, sy, sz]`."""
    parts = [float(x) for x in geom_el.attrib["size"].split()]
    gtype = geom_el.attrib.get("type", "sphere").strip()
    if gtype == "sphere" or len(parts) == 1:
        return np.array([parts[0], parts[0], parts[0]], dtype=float)
    if gtype in ("capsule", "cylinder") or len(parts) == 2:
        return np.array([parts[0], parts[0], parts[1]], dtype=float)
    return np.array(parts[:3], dtype=float)


def inject_format_sites(
    root: ET.Element,
    format_spec: FormatSpec,
    strip_prefixes: Tuple[str, ...] = ("BODY_25:",),
) -> int:
    """Strip legacy keypoint sites and inject sites defined by `format_spec` into `root`."""
    prefixes_to_strip = tuple(dict.fromkeys((*strip_prefixes, format_spec.site_prefix)))
    for parent in root.iter():
        for child in list(parent):
            if child.tag == "site":
                sname = child.attrib.get("name", "").strip()
                if any(sname.startswith(pref) for pref in prefixes_to_strip if pref):
                    parent.remove(child)

    bodies = {b.attrib.get("name", ""): b for b in root.iter("body") if b.attrib.get("name")}
    joints = {j.attrib.get("name", ""): j for j in root.iter("joint") if j.attrib.get("name")}
    geoms = {g.attrib.get("name", ""): g for g in root.iter("geom") if g.attrib.get("name")}

    added = 0
    for kp, spec in format_spec.sites.items():
        body_el = bodies.get(spec.body)
        if body_el is None:
            raise KeyError(f"Body '{spec.body}' for site '{kp}' not found in scene XML.")

        pos = np.array(spec.offset, dtype=float)
        if spec.ref_joint:
            joint_el = joints.get(spec.ref_joint)
            if joint_el is None:
                raise KeyError(f"Reference joint '{spec.ref_joint}' for site '{kp}' not found.")
            pos += _parse_vec(joint_el.attrib.get("pos"), 3)
        if spec.ref_geom:
            geom_el = geoms.get(spec.ref_geom)
            if geom_el is None:
                raise KeyError(f"Reference geom '{spec.ref_geom}' for site '{kp}' not found.")
            pos += np.array(spec.geom_scale, dtype=float) * _geom_size_vec3(geom_el)

        ET.SubElement(body_el, "site", {
            "name": f"{format_spec.site_prefix}{kp}",
            "type": "sphere",
            "size": ".005",
            "pos": " ".join(f"{x:.9g}" for x in pos),
            "rgba": "0 0 0 1",
        })
        added += 1

    return added


def inject_format_sites_to_file(xml_path: str, format_spec: FormatSpec) -> int:
    """Inject format-defined sites into an MJCF XML file in place."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    count = inject_format_sites(root, format_spec)
    _indent_xml(root)
    tree.write(xml_path)
    return count


# ---------- Resizing ----------

def compute_sizes_from_calibration(
    calibration_path: str,
    keypoints_path: str,
    output_path: str,
    site_prefix: str = "kp:",
) -> Dict[Tuple[str, int], float]:
    """Compute target MIMo geom sizes from calibration fits and a keypoint CSV."""
    df = pd.read_csv(keypoints_path)
    with open(calibration_path, "r", encoding="utf-8") as f:
        calibration = json.load(f)

    custom_sizes: Dict[Tuple[str, int], float] = {}
    for calib in calibration.values():
        dist_med = median_pair_distance(
            df,
            calib["kp_a"],
            calib["kp_b"],
            prefix=site_prefix,
            strict=True,
        )
        fits = calib["fit"]
        size_ratio = fits["a"] * dist_med + fits["b"]

        geom_orig_sizes = calib["geom_original_sizes"].values()
        for gidx, gname, gorig in zip(calib["geom_idxs"], calib["geom_names"], geom_orig_sizes):
            custom_sizes[(gname, gidx)] = gorig * size_ratio

    json_safe = {f"{gname}:{gidx}": val for (gname, gidx), val in custom_sizes.items()}
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(json_safe, f, indent=4)

    return custom_sizes


def resize_scene(
    base_age: float,
    scene_xml_path: str,
    custom_sizes: Dict[Tuple[str, int], float],
    output_scene: str,
    format_spec: Optional[FormatSpec] = None,
) -> None:
    """Apply age, custom geom sizes, and format sites to MIMo and save `output_scene`."""
    os.makedirs(os.path.dirname(output_scene) or ".", exist_ok=True)
    new_scene = adjust_mimo_to_age(
        base_age,
        os.path.abspath(scene_xml_path),
        custom_sizes,
    )
    shutil.copyfile(new_scene, output_scene)
    delete_growth_scene(new_scene)
    if format_spec is not None:
        n_sites = inject_format_sites_to_file(output_scene, format_spec)
        logger.debug("Injected %d '%s' sites into %s", n_sites, format_spec.name, output_scene)


# ---------- Mocap & proxy constraint builder ----------

def _wrap_sites_with_proxy_bodies(
    root: ET.Element,
    site_prefix: str = "BODY_25:",
    proxy_prefix: str = "proxy_",
) -> int:
    """Replace each `<site name="{site_prefix}...">` with a proxy `<body>` holding that site."""
    count = 0
    candidates = [
        s for s in root.findall(".//site")
        if s.attrib.get("name", "").strip().startswith(site_prefix)
    ]

    for site in candidates:
        sname = site.attrib.get("name", "").strip()
        parent, idx = _find_parent(root, site)
        if parent is None:
            continue

        b_attrib = {
            "name": f"{proxy_prefix}{sname}",
            "pos": site.attrib.get("pos", "0 0 0").strip(),
        }
        if "quat" in site.attrib:
            b_attrib["quat"] = site.attrib["quat"]
        elif "euler" in site.attrib:
            b_attrib["euler"] = site.attrib["euler"]

        body = ET.Element("body", b_attrib)
        inner_site = copy.deepcopy(site)
        if "pos" in inner_site.attrib:
            inner_site.attrib["pos"] = "0 0 0"
        inner_site.attrib.pop("euler", None)
        inner_site.attrib.pop("quat", None)
        body.append(inner_site)

        parent.remove(site)
        parent.insert(idx, body)
        count += 1

    return count


def _attach_mocaps_and_constraints(
    root: ET.Element,
    active_sites: Optional[Set[str]],
    site_prefix: str = "BODY_25:",
    proxy_prefix: str = "proxy_",
    mocap_prefix: str = "mocap_",
    solref: str = "0.001 1",
    solimp: str = "0.99 0.995 0.0001",
) -> int:
    """Create collision-free mocap bodies and `<connect>` constraints for active proxy sites."""
    wb = _get_or_create(root, "worldbody")
    eq = _get_or_create(root, "equality")

    existing_mocaps = {
        b.get("name", "") for b in wb.iter("body") if b.get("mocap") == "true"
    }
    existing_connects = {
        (c.get("body1", ""), c.get("body2", "")) for c in eq.findall("connect")
    }

    target_prefix = f"{proxy_prefix}{site_prefix}"
    created = 0
    for proxy in root.iter("body"):
        proxy_name = proxy.get("name", "")
        if not proxy_name.startswith(target_prefix):
            continue

        site_name = proxy_name[len(proxy_prefix):]
        if active_sites is not None and site_name not in active_sites:
            continue

        mocap_name = f"{mocap_prefix}{site_name}"
        if mocap_name not in existing_mocaps:
            mocap = ET.SubElement(wb, "body", {
                "name": mocap_name,
                "mocap": "true",
                "pos": "0 0 0",
            })
            ET.SubElement(mocap, "geom", {
                "type": "sphere",
                "size": ".004",
                "rgba": "1 0 0 .4",
                "contype": "0",
                "conaffinity": "0",
            })
            existing_mocaps.add(mocap_name)

        if (proxy_name, mocap_name) not in existing_connects and (mocap_name, proxy_name) not in existing_connects:
            ET.SubElement(eq, "connect", {
                "body1": proxy_name,
                "body2": mocap_name,
                "anchor": "0 0 0",
                "solref": solref,
                "solimp": solimp,
            })
            existing_connects.add((proxy_name, mocap_name))
            created += 1

    return created


def _bake_initial_mocap_poses(
    root: ET.Element,
    scene_xml_path: str,
    site_prefix: str = "BODY_25:",
    proxy_prefix: str = "proxy_",
    mocap_prefix: str = "mocap_",
) -> int:
    """Initialize MuJoCo once to bake initial proxy world poses onto existing mocap bodies."""
    env = MIMoGrowthEnv(os.path.abspath(scene_xml_path))
    try:
        env.reset()
        model, data = env.model, env.data
        proxy_world: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
        full_prefix = f"{proxy_prefix}{site_prefix}"
        for bid in range(model.nbody):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            if not name.startswith(full_prefix):
                continue
            site_name = name[len(proxy_prefix):]
            proxy_world[site_name] = (data.xpos[bid].copy(), _quat_from_xmat9(data.xmat[bid]))
    finally:
        env.close()

    wb = _get_or_create(root, "worldbody")
    mocap_bodies = {
        b.get("name", ""): b for b in wb.iter("body") if b.get("mocap") == "true"
    }

    updated = 0
    for site_name, (pos, quat) in proxy_world.items():
        mocap_el = mocap_bodies.get(f"{mocap_prefix}{site_name}")
        if mocap_el is None:
            continue
        mocap_el.set("pos", " ".join(f"{x:.9g}" for x in pos))
        mocap_el.set("quat", " ".join(f"{x:.9g}" for x in quat))
        updated += 1
    return updated


def build_retarget_scene(
    resized_scene_path: str,
    output_scene_path: str,
    data_path: Optional[str] = None,
    ignore_kps: Optional[Iterable[str]] = None,
    site_prefix: str = "BODY_25:",
    proxy_prefix: str = "proxy_",
    mocap_prefix: str = "mocap_",
    solref: str = "0.001 1",
    solimp: str = "0.99 0.995 0.0001",
) -> None:
    """Build the retargeting MJCF scene with proxy sites, mocaps, constraints, and baked poses."""
    active_sites: Optional[Set[str]] = None
    if data_path is not None:
        df = pd.read_csv(data_path)
        active_bases = active_keypoints_in_df(df, prefix=site_prefix)
        ignore_set = set(ignore_kps or [])
        if ignore_set:
            logger.info("Ignoring keypoints: %s", sorted(ignore_set))
            active_bases -= ignore_set
        active_sites = {f"{site_prefix}{b}" for b in active_bases}

    tree = ET.parse(resized_scene_path)
    root = tree.getroot()

    n_wrapped = _wrap_sites_with_proxy_bodies(root, site_prefix=site_prefix, proxy_prefix=proxy_prefix)
    n_connects = _attach_mocaps_and_constraints(
        root,
        active_sites=active_sites,
        site_prefix=site_prefix,
        proxy_prefix=proxy_prefix,
        mocap_prefix=mocap_prefix,
        solref=solref,
        solimp=solimp,
    )

    os.makedirs(os.path.dirname(output_scene_path) or ".", exist_ok=True)
    _indent_xml(root)
    tree.write(output_scene_path)

    n_baked = _bake_initial_mocap_poses(
        root,
        scene_xml_path=output_scene_path,
        site_prefix=site_prefix,
        proxy_prefix=proxy_prefix,
        mocap_prefix=mocap_prefix,
    )
    _indent_xml(root)
    tree.write(output_scene_path)
    logger.debug(
        "Built retarget scene %s (wrapped=%d, mocap_constraints=%d, baked=%d)",
        output_scene_path,
        n_wrapped,
        n_connects,
        n_baked,
    )
