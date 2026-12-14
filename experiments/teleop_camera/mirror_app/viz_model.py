"""The hands' 3D models for the page: the URDF's visual meshes (simplified with open3d, cached) and, per pose, the
links' transforms (forward kinematics with the Retargeter's chain, the same kinematics the retargeter uses).

The page draws them with WebGL (static/viewer.js): each link's mesh, placed with its link transform times its visual
origin. Meshes are sent once as binary float32 (x y z nx ny nz per vertex, three vertices per triangle, metres).
"""

import hashlib
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
MODELS = REPO / "src/viz/models"
CACHE = Path.home() / ".cache/rwr_mirror_app/meshes"
MAX_TRIANGLES = 12000         # per link mesh
SKIP_LINKS = {"forearm"}      # the long forearm dwarfs the hand in the view


def urdf_string(cfg_name):
    import xacro
    return xacro.process_file(str(MODELS / cfg_name / f"{cfg_name}.urdf.xacro"),
                              mappings={"hand_chirality": "right"}).toxml()


def _origin(el):
    """4x4 from a URDF <origin xyz rpy> (rpy: fixed-axis roll, pitch, yaw = Rz Ry Rx)."""
    T = np.eye(4)
    if el is None:
        return T
    xyz = [float(v) for v in (el.get("xyz") or "0 0 0").split()]
    r, p, y = [float(v) for v in (el.get("rpy") or "0 0 0").split()]
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    T[:3, :3] = np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                          [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                          [-sp, cp * sr, cp * cr]])
    T[:3, 3] = xyz
    return T


def visuals(urdf):
    """[dict(link, path, scale, origin 4x4)] of the URDF's mesh visuals (package://viz/... -> src/viz/...)."""
    root = ET.fromstring(urdf)
    out = []
    for link in root.findall("link"):
        name = link.get("name")
        if name in SKIP_LINKS:
            continue
        for i, v in enumerate(link.findall("visual")):
            mesh = v.find("geometry/mesh")
            if mesh is None:
                continue
            fn = mesh.get("filename")
            if fn.startswith("package://viz/"):
                path = REPO / "src/viz" / fn[len("package://viz/"):]
            elif fn.startswith("package://"):
                continue
            else:
                path = Path(fn.replace("file://", ""))
            scale = [float(s) for s in (mesh.get("scale") or "1 1 1").split()]
            out.append(dict(id=f"{name}_{i}", link=name, path=path, scale=scale, origin=_origin(v.find("origin"))))
    return out


def mesh_bytes(path, scale, max_triangles=MAX_TRIANGLES):
    """The simplified mesh as float32 bytes (x y z nx ny nz per vertex, unindexed), cached by file and mtime."""
    path = Path(path)
    key = hashlib.sha1(f"v2:{path}:{path.stat().st_mtime}:{scale}:{max_triangles}".encode()).hexdigest()[:16]
    cached = CACHE / f"{path.stem}_{key}.bin"
    if cached.exists():
        return cached.read_bytes()
    import open3d as o3d
    m = o3d.io.read_triangle_mesh(str(path))
    m.remove_duplicated_vertices()  # STL triangles share no vertices: the simplification needs them joined
    m.remove_degenerate_triangles()
    if len(m.triangles) > max_triangles:
        m = m.simplify_quadric_decimation(max_triangles)
    v = np.asarray(m.vertices, dtype=np.float64) * np.asarray(scale)
    t = np.asarray(m.triangles)
    tri = v[t]                                              # (n, 3, 3)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    data = np.concatenate([tri, np.repeat(n[:, None], 3, axis=1)], axis=2).astype(np.float32)
    CACHE.mkdir(parents=True, exist_ok=True)
    cached.write_bytes(data.tobytes())
    return data.tobytes()


class Model:
    """One hand's meshes for the page (the app's process)."""

    def __init__(self, cfg_name):
        self.cfg_name = cfg_name
        self.visuals = visuals(urdf_string(cfg_name))
        self.meshes = {}

    def describe(self):
        return dict(cfg=self.cfg_name, visuals=[dict(id=v["id"], link=v["link"],
                                                     origin=[round(float(x), 6) for x in v["origin"].ravel()])
                                                for v in self.visuals])

    def mesh(self, vid):
        if vid not in self.meshes:
            v = next(v for v in self.visuals if v["id"] == vid)
            self.meshes[vid] = mesh_bytes(v["path"], v["scale"])
        return self.meshes[vid]


class Kinematics:
    """Link transforms for joint angles (the hand's process; r: its Retargeter)."""

    def __init__(self, r, links):
        import torch
        self.torch = torch
        self.r = r
        self.links = [l for l in dict.fromkeys(links) if l in r.chain.get_link_names()]

    def poses(self, q_tendon_deg_batch):
        """{link: [(16 floats, row-major) per batch entry]} in the chain's root frame."""
        torch = self.torch
        q = torch.tensor(np.radians(np.atleast_2d(q_tendon_deg_batch)), dtype=torch.float32)
        with torch.no_grad():
            T = self.r.chain.forward_kinematics(q @ self.r.joint_map.T)
        out = {}
        for l in self.links:
            m = T[l].get_matrix().numpy()
            out[l] = [[round(float(x), 5) for x in mi.ravel()] for mi in m]
        return out
