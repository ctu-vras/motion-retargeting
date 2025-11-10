import os
import numpy as np
import xml.etree.ElementTree as ET
import mujoco

from src.envs.growth import MIMoGrowthEnv

# -------- pretty print (optional) --------
def _indent_xml(elem, level=0):
    i = "\n" + level * "  "
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = i + "  "
        for child in elem:
            _indent_xml(child, level + 1)
        if not elem.tail or not elem.tail.strip():
            elem.tail = i
    else:
        if level and (not elem.tail or not elem.tail.strip()):
            elem.tail = i

# -------- small helpers --------
def _quat_from_xmat9(xmat_like):
    """MuJoCo xmat (flat 9) -> quat [w,x,y,z]."""
    m9 = np.asarray(xmat_like, dtype=np.float64).reshape(9).copy()
    q  = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, m9)
    return q

def _worldbody(root: ET.Element) -> ET.Element:
    wb = root.find("worldbody")
    if wb is None:
        wb = ET.SubElement(root, "worldbody")
    return wb

def _iter_bodies(el: ET.Element):
    for b in el.iter("body"):
        name = b.get("name", "")
        if name:
            yield name, b

def disable_collisions_for_mocaps(path_in: str, path_out: str, mocap_prefix="mocap_"):
    tree = ET.parse(path_in); root = tree.getroot()
    changed = 0
    for b in root.iter("body"):
        if b.get("mocap") == "true" and b.get("name","").startswith(mocap_prefix):
            for g in b.findall("geom"):
                g.set("contype","0"); g.set("conaffinity","0")
                changed += 1
    _indent_xml(root); tree.write(path_out)
    print(f"[OK] set non-colliding geoms on {changed} mocap geoms → {path_out}")

# -------- main: bake mocap poses from ENV to XML --------
def bake_mocaps_from_env(
    scene_xml_path: str,
    out_xml_path: str,
    proxy_prefix: str = "proxy_",
    mocap_prefix: str = "mocap_",
    add_visual_geom: bool = True,
    is_robot: bool = False,
) -> int:
    """
    1) Loads 'scene_xml_path' into a MIMoGrowthEnv and resets it (no stepping).
    2) Reads world pose (xpos/xmat) of every proxy body whose name starts with
       f"{proxy_prefix}BODY_25:" from env.data.
    3) Opens the SAME XML file and sets/creates corresponding mocap bodies under
       <worldbody> named f"{mocap_prefix}BODY_25:...".
    4) Writes pos/quat attributes so welds start with ~zero error at load.

    Returns: number of mocap bodies written (created or updated).
    """
    # --- 1) read live world poses from env ---
    if is_robot:
        model = mujoco.MjModel.from_xml_path(os.path.abspath(scene_xml_path))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
    else:
        env = MIMoGrowthEnv(os.path.abspath(scene_xml_path))
        env.reset()                 # ensure mj_forward has run
        model, data = env.model, env.data

    # Map body name -> id
    body_name_to_bid = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i): i
        for i in range(model.nbody)
    }

    # Collect proxy world poses
    proxy_world = {}  # "BODY_25:Name" -> (pos(3,), quat(4,))
    for name, bid in body_name_to_bid.items():
        if not name.startswith(f"{proxy_prefix}BODY_25:"):
            continue
        suffix = name[len(proxy_prefix):]  # "BODY_25:Name"
        p = data.xpos[bid].copy()
        q = _quat_from_xmat9(data.xmat[bid])
        proxy_world[suffix] = (p, q)

    if not is_robot:
        env.close()

    if not proxy_world:
        print("[bake] No proxy bodies found; nothing to do.")
        return 0

    # --- 2) open XML and write mocap poses ---
    tree = ET.parse(scene_xml_path)
    root = tree.getroot()
    wb = _worldbody(root)

    # Find existing mocap bodies under worldbody
    mocap_bodies = {nm: el for nm, el in _iter_bodies(wb) if el.get("mocap") == "true"}

    written = 0
    for body25, (p, q) in proxy_world.items():
        mocap_name = f"{mocap_prefix}{body25}"  # e.g., "mocap_BODY_25:MidHip"
        mocap_el = mocap_bodies.get(mocap_name, None)
        if mocap_el is None:
            mocap_el = ET.SubElement(wb, "body", {"name": mocap_name, "mocap": "true"})
            mocap_bodies[mocap_name] = mocap_el

        mocap_el.set("pos",  " ".join(f"{x:.9g}" for x in p))
        mocap_el.set("quat", " ".join(f"{x:.9g}" for x in q))

        written += 1

    _indent_xml(root)
    tree.write(out_xml_path)
    print(f"[OK] baked {written} mocap poses from ENV → {out_xml_path}")
    return written

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description="Bake mocap poses from ENV to XML.")
    ap.add_argument("--input", required=True, help="Path to base MJCF scene (XML).")
    ap.add_argument("--output", required=True, help="Path to output XML.")
    ap.add_argument("--proxy_prefix", default="proxy_", help="Prefix for proxy sites.")
    ap.add_argument("--mocap_prefix", default="mocap_", help="Prefix for mocap sites.")
    ap.add_argument("--add_visual_geom", action="store_true", help="Add a small geom if missing.")
    ap.add_argument("--is_robot", action="store_true", help="Use of humanoid robot instead of MIMo.")
    args = ap.parse_args()

    bake_mocaps_from_env(
        scene_xml_path=args.input,
        out_xml_path=args.output,
        proxy_prefix=args.proxy_prefix,
        mocap_prefix=args.mocap_prefix,
        add_visual_geom=args.add_visual_geom,
        is_robot=args.is_robot,
    )

    disable_collisions_for_mocaps(
        path_in=args.output,
        path_out=args.output,
        mocap_prefix=args.mocap_prefix,
    )