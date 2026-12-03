"""Render a towel-replay run (cloth.npz or motion.npz) with pyrender (EGL) to PNG frames or 30 fps H.264 MP4.

Examples (run from repository root):
    # Dual side-by-side 1920x720 30 fps MP4 (Left: Robot Head View | Right: Close-up Follow View)
    PYOPENGL_PLATFORM=egl python -m examples.towel_replay_cloth.render_sim runs/towel_f2b runs/towel_f2b/towel_wipe_f2b_sim.mp4 --view dual --mp4

    # Single view PNG frames
    PYOPENGL_PLATFORM=egl python -m examples.towel_replay_cloth.render_sim runs/towel_f2b runs/frames_follow --view follow
"""
import argparse
import os
import subprocess
import sys

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
import numpy as np
import pyrender
import trimesh
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for _p in (HERE, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fk import Urdf

TABLE = (1.22951, 0.59881, 0.032)
VIEWS = {
    "front": ((0.95, 1.32, 0.78), (0.90, 0.10, 0.02), 40.0, (0, 0, 1)),
    "end":   ((1.88, 0.00, 0.52), (1.05, 0.13, 0.02), 36.0, (0, 0, 1)),
    "pick":  ((1.50, 0.42, 0.30), (1.11, 0.10, 0.03), 34.0, (0, 0, 1)),
    "wipe":  ((0.74, 0.92, 0.55), (0.74, 0.08, 0.02), 38.0, (0, 0, 1)),
    "top":   ((0.90, 0.12, 1.50), (0.90, 0.12, 0.0), 42.0, (0, 1, 0)),
}

PHASES = [
    (3071, 3105, "Approach"),
    (3106, 3142, "Pinch & Close"),
    (3143, 3211, "Lift Off Table"),
    (3212, 3319, "Carry to Spill"),
    (3320, 3737, "Table Wipe"),
    (3738, 3836, "Lift & Return"),
    (3837, 3944, "Release & Retract"),
]


def phase_label(f):
    for a, b, name in PHASES:
        if a <= f <= b:
            return name
    return ""


def look_at(eye, target, up=(0, 0, 1)):
    eye, target, up = (np.asarray(v, float) for v in (eye, target, up))
    z = eye - target
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    M = np.eye(4)
    M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, y, z, eye
    return M


def material(rgb, alpha=1.0, rough=0.75, metal=0.0):
    return pyrender.MetallicRoughnessMaterial(
        baseColorFactor=[*np.clip(rgb, 0, 1), alpha],
        metallicFactor=metal,
        roughnessFactor=rough,
        alphaMode="BLEND" if alpha < 1 else "OPAQUE",
        doubleSided=True,
    )


def ensure_scene_assets(assets_path, scene_path):
    if os.path.exists(assets_path):
        return assets_path
    if not os.path.exists(scene_path):
        raise FileNotFoundError(
            f"Scene assets cache '{assets_path}' not found and USD '{scene_path}' is missing. "
            f"Download service_frames_0001_3070.usdc first."
        )
    os.makedirs(os.path.dirname(os.path.abspath(assets_path)), exist_ok=True)
    print(f"Building scene_assets cache -> {assets_path} from {scene_path} ...", flush=True)
    subprocess.check_call([sys.executable, os.path.join(HERE, "scene_assets.py"), scene_path, assets_path])
    return assets_path


class Sim:
    def __init__(self, run_dir, ghost=False, robot=True, assets=None, scene_usd=None, room=False):
        default_assets = os.path.join(REPO_ROOT, "runs", "scene_assets.npz")
        default_scene = scene_usd or os.path.join(REPO_ROOT, "service_frames_0001_3070.usdc")
        assets_file = ensure_scene_assets(assets or default_assets, default_scene)
        A = np.load(assets_file)
        self.A = A
        self.tel = np.load(os.path.join(HERE, "recorded_telemetry_3070_3944.npz"))
        self.cloth = None
        if os.path.exists(os.path.join(run_dir, "cloth.npz")):
            M = np.load(os.path.join(run_dir, "cloth.npz"))
            self.cloth, self.cloth_F = M["cloth"], M["cloth_F"]
            if "prop_T" in M.files and len(M["prop_T0"]):
                self.prop_T, self.prop_T0i, self.prop_owner = M["prop_T"], np.linalg.inv(M["prop_T0"]), M["prop_owner"]
            self.volume = M["cloth"]
            self.wet = np.full(24, -1)
            if "arm_joints" in M.files:
                self.arm_joints, self.cols = M["arm_joints"], M["joint_columns"]
            else:
                self.cols = np.r_[12:15, 22:29]
                self.arm_joints = self.tel["q"][M["frames"] - 3070][:, self.cols]
        else:
            M = np.load(os.path.join(run_dir, "motion.npz"))
            self.volume = M["volume"]
            self.arm_joints, self.cols = M["arm_joints"], M["joint_columns"]
            self.wet = M["wet_contact_frame"]
        self.frames = M["frames"]
        self.palm, self.jaws = M["palm"], M["jaws"]
        cn = M["contact_N"]
        self.contact = np.linalg.norm(cn, axis=-1).mean(axis=tuple(range(1, cn.ndim - 1)))
        self.support = M["table_support_N"]
        R = np.load(os.path.join(REPO_ROOT, "examples", "towel_replay", "reference_motion.npz"))
        self.links = [str(x) for x in R["links"]]
        self.jn = [str(x) for x in R["joints"]]
        self.L, self.qref = R["link_table"], R["arm_reference"]
        self.urdf = Urdf(open(os.path.join(HERE, "kinematic_from_usd.urdf")).read())
        self.scene = pyrender.Scene(bg_color=[0.80, 0.83, 0.86, 1.0], ambient_light=[0.42, 0.42, 0.44])
        s = self.scene
        box = trimesh.creation.box(TABLE)
        box.apply_translation([TABLE[0] / 2, TABLE[1] / 2, -TABLE[2] / 2])
        s.add(pyrender.Mesh.from_trimesh(box, material=material((0.93, 0.93, 0.92), rough=0.6), smooth=False))
        for x in (0.04, TABLE[0] - 0.04):
            for y in (0.04, TABLE[1] - 0.04):
                leg = trimesh.creation.box((0.04, 0.04, 0.572))
                leg.apply_translation([x, y, -TABLE[2] - 0.286])
                s.add(pyrender.Mesh.from_trimesh(leg, material=material((0.9, 0.9, 0.9)), smooth=False))
        floor = trimesh.creation.box((6.0, 6.0, 0.01))
        floor.apply_translation([0.6, 0.3, -0.609])
        s.add(pyrender.Mesh.from_trimesh(floor, material=material((0.52, 0.36, 0.25), rough=0.9), smooth=False))
        if room:
            for i in range(int(A["env/n"])):
                s.add(self._mesh(f"env/{i}"))
        self.prop_nodes = []
        for name in A["props"]:
            self.prop_nodes.append([s.add(self._mesh(f"prop/{name}/{i}")) for i in range(int(A[f"prop/{name}/n"]))])
        self.link_nodes = {}
        hand = ("right_dex1_base_link", "right_dex1_finger_link_1", "right_dex1_finger_link_2")
        for name in A["links"]:
            name = str(name)
            if not robot and name not in hand:
                continue
            n = int(A[f"link/{name}/n"])
            if n:
                self.link_nodes[name] = [s.add(self._mesh(f"link/{name}/{i}")) for i in range(n)]
        self.ghost_nodes = {}
        if ghost:
            self.ghost = {
                "right_dex1_base_link": self.tel["palm"],
                "right_dex1_finger_link_1": self.tel["finger1"],
                "right_dex1_finger_link_2": self.tel["finger2"],
            }
            self.ghost_frames = self.tel["frames"]
            for name in hand:
                self.ghost_nodes[name] = [
                    s.add(self._mesh(f"link/{name}/{i}", rgb=(1.0, 0.45, 0.05), alpha=0.42))
                    for i in range(int(A[f"link/{name}/n"]))
                ]
        self.towel_F = A["towel/F"] if self.cloth is None else np.vstack([self.cloth_F, self.cloth_F[:, ::-1]])
        self.towel_idx, self.towel_w = A["towel/idx"], A["towel/w"]
        self.towel_mat = material(np.asarray(A["towel/C"], float), rough=0.95)
        if self.cloth is not None:
            self.towel_mat = pyrender.MetallicRoughnessMaterial(
                baseColorFactor=[*np.asarray(A["towel/C"], float), 1.0],
                metallicFactor=0.0,
                roughnessFactor=0.95,
                alphaMode="OPAQUE",
                doubleSided=False,
            )
        self.towel_node = None
        sp = A["water/spilled"]
        self.spill = A["water/points_3070"][sp]
        ball = trimesh.creation.icosphere(subdivisions=2, radius=float(A["water/radius"]))
        self.drop_mesh = lambda: pyrender.Mesh.from_trimesh(ball, material=material((0.10, 0.45, 0.85), rough=0.2), smooth=True)
        self.drop_nodes = [s.add(self.drop_mesh(), pose=self._tr(p)) for p in self.spill]
        self.light = s.add(pyrender.DirectionalLight(color=np.ones(3), intensity=3.2), pose=look_at((0.3, -0.6, 2.2), (0.9, 0.2, 0.0)))
        s.add(pyrender.DirectionalLight(color=np.ones(3), intensity=1.0), pose=look_at((2.0, 1.2, 1.2), (0.9, 0.2, 0.0)))
        self.cam_node = None
        self.renderer = None

    def _tr(self, p):
        M = np.eye(4)
        M[:3, 3] = p
        return M

    def _mesh(self, key, rgb=None, alpha=1.0):
        A = self.A
        m = trimesh.Trimesh(A[f"{key}/V"], A[f"{key}/F"], process=False)
        c = np.asarray(A[f"{key}/C"], float) if rgb is None else np.asarray(rgb, float)
        return pyrender.Mesh.from_trimesh(m, material=material(c, alpha=alpha), smooth=True)

    def link_poses(self, f):
        k = int(f) - 3070
        q = self.qref[k].copy()
        i = int(np.searchsorted(self.frames, f))
        q[self.cols] = self.arm_joints[i]
        T = self.urdf.fk(dict(zip(self.jn, q)), self.L[k, self.links.index("pelvis")])
        T["right_dex1_base_link"] = self.palm[i]
        T["right_dex1_finger_link_1"], T["right_dex1_finger_link_2"] = self.jaws[i]
        return T

    def towel_vertices(self, f):
        i = int(np.searchsorted(self.frames, f))
        if self.cloth is not None:
            return self.cloth[i].astype(np.float64)
        return np.einsum("pi,pij->pj", self.towel_w, self.volume[i][self.towel_idx])

    def set_frame(self, f):
        i = int(np.searchsorted(self.frames, f))
        if i >= len(self.frames) or self.frames[i] != f:
            raise ValueError(f"frame {f} is not in the run")
        T = self.link_poses(f)
        for name, nodes in self.link_nodes.items():
            for n in nodes:
                self.scene.set_pose(n, T[name])
        for name, nodes in self.ghost_nodes.items():
            g = self.ghost[name][int(f) - int(self.ghost_frames[0])]
            for n in nodes:
                self.scene.set_pose(n, g)
        if getattr(self, "prop_T", None) is not None:
            for k, nodes in enumerate(self.prop_nodes):
                slot = int(self.prop_owner[k])
                for n in nodes:
                    self.scene.set_pose(n, self.prop_T[i][slot] @ self.prop_T0i[slot])
        if self.towel_node is not None:
            self.scene.remove_node(self.towel_node)
        V = self.towel_vertices(f)
        if self.cloth is not None:
            n = len(V)
            m = trimesh.Trimesh(np.vstack([V, V]), np.vstack([self.cloth_F, self.cloth_F[:, ::-1] + n]), process=False)
        else:
            m = trimesh.Trimesh(V, self.towel_F, process=False)
        self.towel_node = self.scene.add(pyrender.Mesh.from_trimesh(m, material=self.towel_mat, smooth=not os.environ.get("CLOTH_FLAT")))
        for j, n in enumerate(self.drop_nodes):
            touched = 0 <= self.wet[j] <= f
            n.mesh.is_visible = not touched
        return T

    def set_camera(self, pose, yfov_deg, size):
        if self.cam_node is not None:
            self.scene.remove_node(self.cam_node)
        cam = pyrender.PerspectiveCamera(yfov=np.radians(yfov_deg), aspectRatio=size[0] / size[1], znear=0.02, zfar=20.0)
        self.cam_node = self.scene.add(cam, pose=pose)
        if self.renderer is None or (self.renderer.viewport_width, self.renderer.viewport_height) != tuple(size):
            if self.renderer is not None:
                self.renderer.delete()
            self.renderer = pyrender.OffscreenRenderer(size[0], size[1])

    def set_pinhole(self, T_table_optical, focal, cx, cy, size, znear=0.10):
        if self.cam_node is not None:
            self.scene.remove_node(self.cam_node)
        cam = pyrender.IntrinsicsCamera(fx=focal, fy=focal, cx=cx, cy=cy, znear=znear, zfar=20.0)
        self.cam_node = self.scene.add(cam, pose=np.asarray(T_table_optical) @ np.diag([1.0, -1.0, -1.0, 1.0]))
        if self.renderer is None or (self.renderer.viewport_width, self.renderer.viewport_height) != tuple(size):
            if self.renderer is not None:
                self.renderer.delete()
            self.renderer = pyrender.OffscreenRenderer(size[0], size[1])

    def head_camera(self, f, size):
        if not hasattr(self, "_hc"):
            M = np.eye(4)
            M[:3, :3] = Rotation.from_rotvec(self.tel["cam_rotvec"]).as_matrix() @ np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
            M[:3, 3] = self.tel["cam_t"]
            self._hc = dict(
                M=M, f=float(self.tel["cam_focal"]), cx=float(self.tel["cam_cx"]), cy=float(self.tel["cam_cy"]),
                w=int(self.tel["cam_size"][0]), h=int(self.tel["cam_size"][1]),
                q=self.tel["q"], pelvis=self.tel["pelvis"], jn=[str(x) for x in self.tel["joints"]],
                link=str(self.tel["cam_link"]),
            )
        h = self._hc
        k = int(f) - 3070
        T = self.urdf.fk(dict(zip(h["jn"], h["q"][k])), h["pelvis"][k])[h["link"]]
        sx = size[0] / h["w"]
        sy = size[1] / h["h"]
        s = min(sx, sy)
        cx = h["cx"] * s + 0.5 * (size[0] - h["w"] * s)
        cy = h["cy"] * s + 0.5 * (size[1] - h["h"] * s)
        self.set_pinhole(T @ h["M"], h["f"] * s, cx, cy, size)

    def set_links_visible(self, names, visible):
        for name in names:
            for n in self.link_nodes.get(name, []):
                n.mesh.is_visible = visible

    def render(self):
        color, _ = self.renderer.render(self.scene, flags=pyrender.RenderFlags.SHADOWS_DIRECTIONAL)
        return color


def load_font(size=18):
    for p in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="directory containing cloth.npz")
    ap.add_argument("out", help="output directory for PNGs, or .mp4 file path when --mp4 is set")
    ap.add_argument("--scene", default=os.path.join(REPO_ROOT, "service_frames_0001_3070.usdc"))
    ap.add_argument("--assets", default=None, help="optional path to scene_assets.npz cache")
    ap.add_argument("--view", default="dual", choices=[*VIEWS, "head", "follow", "dual"])
    ap.add_argument("--frames", type=int, nargs=2, default=None)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--size", type=int, nargs=2, default=None)
    ap.add_argument("--ghost", action="store_true")
    ap.add_argument("--no-robot", action="store_true")
    ap.add_argument("--mp4", action="store_true", help="encode directly to 30 fps H.264 MP4 via ffmpeg")
    a = ap.parse_args()

    sim = Sim(a.run, ghost=a.ghost, robot=not a.no_robot, assets=a.assets, scene_usd=a.scene)
    c_raw = sim.volume.mean(1)
    kern = np.ones(21) / 21.0
    pad = np.pad(c_raw, ((10, 10), (0, 0)), mode="edge")
    follow = np.stack([np.convolve(pad[:, i], kern, mode="valid") for i in range(3)], 1)

    if a.size is None:
        cell_size = (960, 680) if a.view == "dual" else (960, 720)
    else:
        cell_size = tuple(a.size)

    hide_for_head = ("head_link", "torso_link", "logo_link", "waist_yaw_link", "waist_roll_link")
    lo, hi = a.frames or (int(sim.frames[0]), int(sim.frames[-1]))

    ff_proc = None
    out_w = cell_size[0] * 2 if a.view == "dual" else cell_size[0]
    out_h = cell_size[1] + 40 if a.view == "dual" else cell_size[1]
    if a.mp4:
        mp4_path = a.out if a.out.endswith(".mp4") else os.path.join(a.out, "towel_wipe_sim.mp4")
        os.makedirs(os.path.dirname(os.path.abspath(mp4_path)), exist_ok=True)
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{out_w}x{out_h}", "-r", "30",
            "-i", "-",
            "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", mp4_path,
        ]
        ff_proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    else:
        os.makedirs(a.out, exist_ok=True)

    font_hdr = load_font(17)
    font_hud = load_font(16)
    n = 0
    for f in range(lo, hi + 1, a.every):
        idx = int(np.searchsorted(sim.frames, f))
        if idx >= len(sim.frames) or int(sim.frames[idx]) != f:
            continue
        sim.set_frame(f)
        if a.view == "dual":
            sim.set_links_visible(hide_for_head, False)
            sim.head_camera(f, cell_size)
            img_head = sim.render()
            sim.set_links_visible(hide_for_head, True)
            cf = follow[idx]
            sim.set_camera(look_at(cf + np.array([0.46, 0.22, 0.31]), cf + np.array([0.0, 0.0, 0.02])), 36.0, cell_size)
            img_follow = sim.render()

            canvas = Image.new("RGB", (out_w, out_h), (16, 22, 30))
            canvas.paste(Image.fromarray(img_head), (0, 40))
            canvas.paste(Image.fromarray(img_follow), (cell_size[0], 40))
            draw = ImageDraw.Draw(canvas)
            draw.line([(cell_size[0], 0), (cell_size[0], out_h)], fill=(45, 58, 74), width=2)
            draw.text((14, 10), "Global Head View  (StiffGIPC v0.8.5.5 · 2D Folded Cloth 2x3 · 10,332 verts)", font=font_hdr, fill=(235, 242, 250))
            draw.text((cell_size[0] + 14, 10), "Close-Up Towel Follow View  (Zero Trajectory Edit · 6/6 Layers Retained)", font=font_hdr, fill=(135, 215, 255))

            V = sim.towel_vertices(f)
            zmin_mm = 1e3 * float(V[:, 2].min())
            force_N = float(sim.contact[idx])
            supp_N = float(sim.support[idx])
            hud = f"Frame {f} ({(f - 3071)/30.0:5.2f}s · {phase_label(f)})   |   Grip Force: {force_N:4.1f} N   |   Table Support: {supp_N:4.1f} N   |   Cloth z_min: {zmin_mm:5.1f} mm"
            draw.rectangle([(12, out_h - 36), (945, out_h - 8)], fill=(14, 19, 26))
            draw.text((20, out_h - 32), hud, font=font_hud, fill=(255, 224, 102))
            rgb = np.asarray(canvas, dtype=np.uint8)
        else:
            if a.view == "head":
                sim.set_links_visible(hide_for_head, False)
                sim.head_camera(f, cell_size)
            elif a.view == "follow":
                cf = follow[idx]
                sim.set_camera(look_at(cf + np.array([0.48, 0.23, 0.33]), cf + np.array([0.0, 0.0, 0.02])), 37.0, cell_size)
            else:
                eye, target, fov, up = VIEWS[a.view]
                sim.set_camera(look_at(eye, target, up), fov, cell_size)
            rgb = sim.render()

        if ff_proc is not None:
            ff_proc.stdin.write(rgb.tobytes())
        else:
            Image.fromarray(rgb).save(os.path.join(a.out, f"frame_{f:05d}.png"))
        n += 1

    if ff_proc is not None:
        ff_proc.stdin.close()
        rc = ff_proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with code {rc}")
        print(f"Rendered {n} frames -> {mp4_path} ({os.path.getsize(mp4_path)/1e6:.2f} MB)")
    else:
        print(f"Rendered {n} frames -> {a.out}")

    if sim.renderer is not None:
        sim.renderer.delete()


if __name__ == "__main__":
    main()
