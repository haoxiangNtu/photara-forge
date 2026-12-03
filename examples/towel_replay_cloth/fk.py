"""URDF forward kinematics (fixed / revolute / continuous / prismatic joints, mimic), for the G1 + Dex1 model."""
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation


class Urdf:
    def __init__(self, text):
        root = ElementTree.fromstring(text)
        self.links = [l.get("name") for l in root.findall("link")]
        self.joints = {}
        children = set()
        for j in root.findall("joint"):
            o = j.find("origin")
            xyz = np.fromstring(o.get("xyz", "0 0 0"), sep=" ") if o is not None else np.zeros(3)
            rpy = np.fromstring(o.get("rpy", "0 0 0"), sep=" ") if o is not None else np.zeros(3)
            T = np.eye(4)
            T[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
            T[:3, 3] = xyz
            ax = j.find("axis")
            mim = j.find("mimic")
            lim = j.find("limit")
            self.joints[j.get("name")] = dict(
                type=j.get("type"), parent=j.find("parent").get("link"), child=j.find("child").get("link"), origin=T,
                axis=np.fromstring(ax.get("xyz"), sep=" ") if ax is not None else np.array([1.0, 0, 0]),
                mimic=(mim.get("joint"), float(mim.get("multiplier", 1)), float(mim.get("offset", 0))) if mim is not None else None,
                limit=(float(lim.get("lower", "nan")), float(lim.get("upper", "nan"))) if lim is not None else None)
            children.add(j.find("child").get("link"))
        self.root = [l for l in self.links if l not in children][0]
        self.by_parent = {}
        for n, j in self.joints.items():
            self.by_parent.setdefault(j["parent"], []).append(n)

    def fk(self, q, root_pose=None):
        """{link: 4x4} for joint values q = {joint: value} (missing joints: 0), root at root_pose."""
        out = {self.root: np.eye(4) if root_pose is None else np.asarray(root_pose, float)}
        stack = [self.root]
        while stack:
            link = stack.pop()
            for n in self.by_parent.get(link, []):
                j = self.joints[n]
                v = q.get(n, 0.0)
                if j["mimic"] is not None:
                    v = q.get(j["mimic"][0], 0.0) * j["mimic"][1] + j["mimic"][2]
                M = np.eye(4)
                if j["type"] in ("revolute", "continuous"):
                    M[:3, :3] = Rotation.from_rotvec(j["axis"] / np.linalg.norm(j["axis"]) * v).as_matrix()
                elif j["type"] == "prismatic":
                    M[:3, 3] = j["axis"] / np.linalg.norm(j["axis"]) * v
                elif j["type"] != "fixed":
                    raise ValueError(f"joint type {j['type']}")
                out[j["child"]] = out[link] @ j["origin"] @ M
                stack.append(j["child"])
        return out
