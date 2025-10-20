import xml.etree.ElementTree as ET
import copy
import pandas as pd
import re


def _find_parent(root: ET.Element, child: ET.Element):
    """Return (parent, index) for `child` under `root` (ElementTree has no getparent)."""
    for parent in root.iter():
        kids = list(parent)
        for i, k in enumerate(kids):
            if k is child:
                return parent, i
    return None, -1

def _get_attr(el: ET.Element, key: str, default: str = "") -> str:
    return el.attrib.get(key, default).strip()

def _clone_site_without_pose(site_el: ET.Element) -> ET.Element:
    """Deep-copy a <site>, then zero its local pose (pos/euler/quat) for placement inside the proxy body."""
    s = copy.deepcopy(site_el)
    # Remove pose attributes from the inner site (now defined by the body)
    if "pos" in s.attrib:   s.attrib["pos"]   = "0 0 0"
    if "euler" in s.attrib: del s.attrib["euler"]
    if "quat"  in s.attrib: del s.attrib["quat"]
    return s

import pandas as pd
import re

def _body25_names_from_data(data_path: str) -> set[str]:
    """
    Read a CSV of BODY_25 positions and return the set of names that have
    at least one row with non-empty x,y,z. Accepts columns either as:
      - MidHip_x, MidHip_y, MidHip_z
      - BODY_25:MidHip_x, BODY_25:MidHip_y, BODY_25:MidHip_z
    Returns names in the form "BODY_25:<Name>".
    """
    df = pd.read_csv(data_path)

    # FIXED: correct named group syntax (?P<axis>...)
    pattern = re.compile(r'^(?P<prefix>BODY_25:)?(?P<name>[^_]+)_(?P<axis>[xyz])$')

    bases: dict[tuple[str, str], set[str]] = {}
    for col in df.columns:
        m = pattern.match(str(col))
        if not m:
            continue
        base = m.group("name")
        pref = m.group("prefix") or ""   # may be ""
        key  = (pref, base)
        bases.setdefault(key, set()).add(m.group("axis"))

    present: set[str] = set()
    for (pref, base), axes in bases.items():
        if not {"x", "y", "z"}.issubset(axes):
            continue
        cols = [f"{pref}{base}_x", f"{pref}{base}_y", f"{pref}{base}_z"]

        # Coerce to numeric to catch empty strings / non-numbers as NaN
        sub = df[cols].apply(pd.to_numeric, errors="coerce")

        # Keep if at least one row has all three finite
        has_valid = sub.notna().all(axis=1).any()
        if has_valid:
            present.add(f"BODY_25:{base}")  # normalize name

    return present


def _indent_xml(elem, level=0):
    """
    In-place pretty-print indentation for an ElementTree Element.
    Adds newlines and spaces for readability.
    """
    i = "\n" + level * "  "
    if len(elem):
        # not a leaf element
        if not elem.text or not elem.text.strip():
            elem.text = i + "  "
        for child in elem:
            _indent_xml(child, level + 1)
        if not elem.tail or not elem.tail.strip():
            elem.tail = i
    else:
        # leaf element
        if level and (not elem.tail or not elem.tail.strip()):
            elem.tail = i

def wrap_body25_sites_with_proxy_bodies(path_in: str, path_out: str, prefix: str = "proxy_") -> int:
    """
    Replace each <site name="BODY_25:..."> with:
      <body name="proxy_BODY_25:...\" pos=SITE_POS [euler/quat if present]>
        <site ... pos="0 0 0" />   # same attributes as original, but local pose removed
      </body>

    Returns the number of sites transformed.
    """
    tree = ET.parse(path_in)
    root = tree.getroot()

    count = 0
    # Collect first to avoid modifying while iterating
    candidates = [s for s in root.findall(".//site") if _get_attr(s, "name").startswith("BODY_25:")]

    for site in candidates:
        sname = _get_attr(site, "name")
        parent, idx = _find_parent(root, site)
        if parent is None:
            continue

        # Extract pose from the site (local to its parent body)
        site_pos   = _get_attr(site, "pos", "0 0 0")
        site_euler = site.attrib.get("euler", None)
        site_quat  = site.attrib.get("quat",  None)

        # Build proxy body at the site's pose
        b_attrib = {"name": f"{prefix}{sname}", "pos": site_pos}
        # If site carries an orientation, copy to the body (prefer quat over euler if both were present)
        if site_quat is not None:
            b_attrib["quat"] = site_quat
        elif site_euler is not None:
            b_attrib["euler"] = site_euler

        body = ET.Element("body", b_attrib)

        # Clone the site, zero its local pose, and insert inside the proxy body
        inner_site = _clone_site_without_pose(site)
        body.append(inner_site)

        # Replace the original site with the proxy body, preserving sibling order
        parent.remove(site)
        parent.insert(idx, body)

        count += 1
    
    _indent_xml(root)
    tree.write(path_out)
    print(f"[OK] Wrapped {count} BODY_25 sites with proxy bodies → {path_out}")
    return count

def _worldbody(root: ET.Element) -> ET.Element:
    wb = root.find("worldbody")
    if wb is None:
        wb = ET.SubElement(root, "worldbody")
    return wb

def _has_mocap(wb: ET.Element, name: str) -> bool:
    # Avoid XPath with predicates; iterate instead.
    for b in wb.iter("body"):
        if b.get("name") == name and b.get("mocap") == "true":
            return True
    return False

def _has_weld(eq: ET.Element, b1: str, b2: str) -> bool:
    for w in eq.findall("weld"):
        if (w.get("body1") == b1 and w.get("body2") == b2) or (w.get("body1") == b2 and w.get("body2") == b1):
            return True
    return False

def _iter_proxy_bodies(root: ET.Element, proxy_prefix: str):
    """
    Yield <body> elements whose name starts with f"{proxy_prefix}BODY_25:".
    We do this in Python to avoid XPath functions and colon/namespace issues.
    """
    target_prefix = f"{proxy_prefix}BODY_25:"
    for b in root.iter("body"):
        name = b.get("name", "")
        if name.startswith(target_prefix):
            yield b

def add_mocaps_for_proxy_sites(
    path_in: str,
    path_out: str,
    proxy_prefix: str = "proxy_",
    mocap_prefix: str = "mocap_",
    initial_poses: dict | None = None,
    active_keypoints: set[str] | None = None,
) -> int:
    tree = ET.parse(path_in)
    root = tree.getroot()
    wb = _worldbody(root)

    created = 0
    for proxy in _iter_proxy_bodies(root, proxy_prefix):
        proxy_name = proxy.get("name")               # e.g., "proxy_BODY_25:MidHip"
        body25     = proxy_name[len(proxy_prefix):]  # "BODY_25:MidHip"
        mocap_name = f"{mocap_prefix}{body25}"

        if active_keypoints is not None and body25 not in active_keypoints:
            continue

        if _has_mocap(wb, mocap_name):
            continue

        attrs = {"name": mocap_name, "mocap": "true", "pos": "0 0 0"}
        if initial_poses and body25 in initial_poses:
            pose = initial_poses[body25]
            if "pos" in pose and pose["pos"] is not None:
                attrs["pos"] = " ".join(str(float(x)) for x in pose["pos"])
            if "quat" in pose and pose["quat"] is not None:
                attrs["quat"] = " ".join(str(float(x)) for x in pose["quat"])

        mocap = ET.SubElement(wb, "body", attrs)
        ET.SubElement(mocap, "geom", {"type": "sphere", "size": ".004", "rgba": "1 0 0 .4"})
        created += 1

    _indent_xml(root)
    tree.write(path_out)
    print(f"[OK] Added {created} mocap bodies → {path_out}")
    return created

def add_welds_proxy_to_mocap(
    path_in: str,
    path_out: str,
    proxy_prefix: str = "proxy_",
    mocap_prefix: str = "mocap_",
    solref: str = "0.01 1",
    solimp: str = "0.9 0.95 0.001",
) -> int:
    tree = ET.parse(path_in)
    root = tree.getroot()

    eq = root.find("equality")
    if eq is None:
        eq = ET.SubElement(root, "equality")
    wb = _worldbody(root)

    created = 0
    for proxy in _iter_proxy_bodies(root, proxy_prefix):
        proxy_name = proxy.get("name")
        body25     = proxy_name[len(proxy_prefix):]
        mocap_name = f"{mocap_prefix}{body25}"

        if not _has_mocap(wb, mocap_name):
            continue
            #ET.SubElement(wb, "body", {"name": mocap_name, "mocap": "true", "pos": "0 0 0"})

        if _has_weld(eq, proxy_name, mocap_name):
            continue

        # ET.SubElement(eq, "weld", {
        #     "body1": proxy_name,
        #     "body2": mocap_name,
        #     "constraint": "pos",
        #     "solref": solref,
        #     "solimp": solimp,
        # })
        ET.SubElement(eq, "connect", {
            "body1": proxy_name,
            "body2": mocap_name,
            "anchor": "0 0 0",
            "solref": solref,
            "solimp": solimp,
        })
        created += 1

    _indent_xml(root)
    tree.write(path_out)
    print(f"[OK] Added {created} welds → {path_out}")
    return created

def add_all(
    path_in: str,
    path_out: str,
    proxy_prefix: str = "proxy_",
    mocap_prefix: str = "mocap_",
    initial_poses: dict | None = None,
    ignore_kps: list[str] | None = None,
    solref: str = "0.01 1",
    solimp: str = "0.9 0.95 0.001",
    data_path: str | None = None,
):

    # Add proxy bodies
    wrap_body25_sites_with_proxy_bodies(path_in, path_out, proxy_prefix)

    # Add active keypoints as mocaps
    active_keypoints = _body25_names_from_data(data_path) if data_path else None
    if ignore_kps is not None:
        print(f"[warn] Ignoring keypoints: {ignore_kps}")
        active_keypoints = [k for k in active_keypoints if k.split(':')[1] not in ignore_kps]
    print(active_keypoints)
    add_mocaps_for_proxy_sites(path_out, path_out,proxy_prefix, mocap_prefix, initial_poses, active_keypoints)

    add_welds_proxy_to_mocap(path_out, path_out, proxy_prefix, mocap_prefix, solref, solimp)
    print(f"[OK] Added proxy bodies, mocaps, and welds → {path_out}")


if __name__ == "__main__":

    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Path to input MJCF XML")
    ap.add_argument("--output", required=True, help="Path to output MJCF XML")
    ap.add_argument("--data", type=str, help="Path to output MJCF XML") 
    ap.add_argument("--proxy_prefix", default="proxy_", help="Prefix for proxy sites")
    ap.add_argument("--mocap_prefix", default="mocap_", help="Prefix for mocap sites")
    ap.add_argument("--initial_poses", default=None, help="Path to initial poses YAML")
    ap.add_argument("--ignore_kps", nargs="*", help="Names of keypoints to ignore.")
    ap.add_argument("--solref", default="0.001 1", help="solref for welds")
    ap.add_argument("--solimp", default="0.99 0.995 0.0001", help="solimp for welds")
    args = ap.parse_args()

    add_all(
        path_in=args.input,
        path_out=args.output,
        data_path=args.data,
        proxy_prefix=args.proxy_prefix,
        mocap_prefix=args.mocap_prefix,
        initial_poses=args.initial_poses,
        ignore_kps=args.ignore_kps,
        solref=args.solref,
        solimp=args.solimp,
    )