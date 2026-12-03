"""2D Baraff-Witkin folded-cloth towel replay from the frame-3070 USD handoff (public stiff-physics v0.8.5.5).

Final selected open-loop reproduction (F2b: zero trajectory modification + 6/6 full-episode layer retention):
    python -m examples.towel_replay_cloth.cloth_towel runs/towel_f2b --preset f2b --stop 3944

Or with explicit flags:
    python -m examples.towel_replay_cloth.cloth_towel runs/towel_f2b \\
        --scene service_frames_0001_3070.usdc \\
        --model shell --res 0.005 --thickness 0.002 --palm reference --jaw servo \\
        --arm-k 5000 --arm-kz-grasp 50000 --newton-vtol 0.05 --props free --buff 12 \\
        --fold trifold_2x3 --x-fold right --y-fold near --layers 6 --dhat 0.002 \\
        --foot 1.002 1.202 0.058 0.262 \\
        --young 2.0e6 --bend 2.0e6 --waffle-amp 0.00115 --waffle-pitch 0.020 --spacing-scale 1.12 \\
        --stop 3944

Output: OUT_DIR/cloth.npz (frames, palm, jaws, cloth vertices per frame, triangles, per-finger forces, table support, prop transforms).
"""
import argparse
import fcntl
import os
import sys
import time

import numpy as np
import trimesh
from pxr import Tf, Usd, UsdGeom
from scipy.spatial import HalfspaceIntersection

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
for _p in (HERE, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import sp_compat
from examples.towel_replay.arm_ik import ArmIK
from photara_forge.video_sim.physics import interpolate_rigid
from stiff_physics import Config, Engine

FOOT = (1.033, 1.198, 0.052, 0.233)          # the handoff towel's footprint on the table (m): x0, x1, y0, y1


def grid(nx, ny):
    F = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a, b, c, d = j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i
            F += [[a, b, c], [a, c, d]] if (i + j) % 2 == 0 else [[a, b, d], [b, c, d]]
    return np.array(F, np.int32)


def sheets(n, spacing, res, z0):
    """n separate flat sheets, the lowest at z0, `spacing` apart."""
    x0, x1, y0, y1 = FOOT
    nx, ny = int(round((x1 - x0) / res)) + 1, int(round((y1 - y0) / res)) + 1
    xs, ys = np.linspace(x0, x1, nx), np.linspace(y0, y1, ny)
    V, F, layer = [], [], []
    for k in range(n):
        V.append(np.array([[x, y, z0 + k * spacing] for y in ys for x in xs]))
        F.append(grid(nx, ny) + k * nx * ny)
        layer.append(np.full(nx * ny, k))
    return np.vstack(V), np.vstack(F), np.concatenate(layer)


def accordion(n, spacing, res, z0, hairpin=False):
    """One strip folded back and forth into n layers; the folds are half circles of radius spacing / 2 at the two
    y edges. Rows run across x; the strip's arc length runs along y, up a fold, back along y, ..."""
    x0, x1, y0, y1 = FOOT
    nx = int(round((x1 - x0) / res)) + 1
    xs = np.linspace(x0, x1, nx)
    ny = int(round((y1 - y0) / res)) + 1
    r = spacing / 2.0
    prof, layer = [], []
    for k in range(n):
        ys = np.linspace(y0, y1, ny) if k % 2 == 0 else np.linspace(y1, y0, ny)
        for y in ys:
            prof.append((y, z0 + k * spacing))
            layer.append(k)
        if k < n - 1 and hairpin:
            continue                                    # the next layer starts right above this row: a sharp fold, no short segments
        if k < n - 1:                                   # the fold to the next layer: two points on the half circle
            yc = y1 if k % 2 == 0 else y0
            sgn = 1.0 if k % 2 == 0 else -1.0
            for t in (np.pi / 3, 2 * np.pi / 3):
                prof.append((yc + sgn * r * np.sin(t), z0 + k * spacing + r - r * np.cos(t)))
                layer.append(k)
    prof = np.array(prof)
    V = np.array([[x, p[0], p[1]] for p in prof for x in xs])
    return V, grid(nx, len(prof)), np.repeat(np.array(layer), nx)


def zigzag_x(n, spacing, res, z0):
    """90-degree rotated hairpin accordion: one strip folded back and forth along X at x0 and x1."""
    x0, x1, y0, y1 = FOOT
    nx = int(round((x1 - x0) / res)) + 1
    ny = int(round((y1 - y0) / res)) + 1
    ys = np.linspace(y0, y1, ny)
    prof, layer = [], []
    for k in range(n):
        xs = np.linspace(x0, x1, nx) if k % 2 == 0 else np.linspace(x1, x0, nx)
        for x in xs:
            prof.append((x, z0 + k * spacing))
            layer.append(k)
    prof = np.array(prof)
    # Rows run across y (i = 0..ny-1), columns along profile (j = 0..len(prof)-1)
    V = np.array([[p[0], y, p[1]] for p in prof for y in ys], dtype=np.float64)
    return V, grid(ny, len(prof)), np.repeat(np.array(layer, dtype=np.int32), ny)


def spiral_x(n, spacing, res, z0):
    """Real jelly-roll / C-wrap fold along X for even n >= 4.
    Outer top layer L(n-1) (clamped by rubber pads) wraps continuously down at x0 (3.7 cm from pinch)
    directly into bottom layer L0, cradling all inner layers inside the fold.
    100% 2-manifold flat strip topology, zero self-intersections, min clearance >= spacing."""
    assert n >= 4 and n % 2 == 0, f"spiral_x requires even n >= 4, got {n}"
    x0, x1, y0, y1 = FOOT
    ny = int(round((y1 - y0) / res)) + 1
    ys = np.linspace(y0, y1, ny)
    delta = 1.2 * spacing
    m = n // 2
    prof, layer = [], []

    def add_horiz(xa, xb, lvl, skip_first=False):
        nseg = max(2, int(round(abs(xb - xa) / res)))
        xs = np.linspace(xa, xb, nseg + 1)
        if skip_first:
            xs = xs[1:]
        for x in xs:
            prof.append((x, z0 + lvl * spacing))
            layer.append(lvl)

    def add_vert(x, lvl_a, lvl_b):
        step = 1 if lvl_b > lvl_a else -1
        for lvl in range(lvl_a + step, lvl_b + step, step):
            prof.append((x, z0 + lvl * spacing))
            layer.append(lvl)

    # Start at innermost sheet (level m-1) going left, then spiral outward
    lo_lvl = m - 1
    hi_lvl = m
    add_horiz(x1 - (m - 1) * delta, x0 + (m - 1) * delta, lo_lvl, skip_first=False)
    for r in range(m - 1, -1, -1):
        xl = x0 + r * delta
        xr = x1 - r * delta
        # Turn UP on the left edge from lo_lvl to hi_lvl
        add_vert(xl, lo_lvl, hi_lvl)
        # Go RIGHT along hi_lvl
        xr_next = x1 - max(0, r - 1) * delta
        add_horiz(xl, xr_next, hi_lvl, skip_first=True)
        if r == 0:
            break
        # Turn DOWN on the right edge from hi_lvl to lo_lvl - 1
        lo_next = lo_lvl - 1
        add_vert(xr_next, hi_lvl, lo_next)
        # Go LEFT along lo_next to x0 + (r - 1) * delta
        xl_next = x0 + (r - 1) * delta
        add_horiz(xr_next, xl_next, lo_next, skip_first=True)
        lo_lvl = lo_next
        hi_lvl = hi_lvl + 1

    prof = np.array(prof, dtype=np.float64)
    V = np.array([[p[0], y, p[1]] for p in prof for y in ys], dtype=np.float64)
    return V, grid(ny, len(prof)), np.repeat(np.array(layer, dtype=np.int32), ny)


def quarter_fold(spacing, res, z0, y_fold="near"):
    """Real 2x2 quarter-folded square towel (4 layers): one continuous flat cloth grid
    folded in half along Y (spine at y0 if y_fold=='near' else y1), then folded in half along X (spine at x0).
    Outer grasped layer L3 connects directly to L0 at x0 and to L2 at y_fold; L1 connects to L2 at x0
    and to L0 at y_fold. 100% 2-manifold diffeomorphic embedding with >= spacing clearance everywhere."""
    x0, x1, y0, y1 = FOOT
    x0_flat = x0 + 2.20 * spacing
    nx = max(4, int(round((x1 - x0_flat) / res)) + 1)
    ny = max(4, int(round((y1 - y0) / res)) + 1)
    xs_bot = np.linspace(x1, x0_flat, nx)
    xs_top = np.linspace(x0_flat, x1, nx)
    if y_fold == "far":
        ys_a0 = np.linspace(y0, y1, ny)   # alpha = 0 (outer skin of X-fold: L0 <-> L3), closed spine at y1
        ys_a1 = np.linspace(y1, y0, ny)   # alpha = 1 (inner skin of X-fold: L1 <-> L2), open hem at y0
    else:
        ys_a0 = np.linspace(y1, y0, ny)   # alpha = 0 (outer skin of X-fold: L0 <-> L3), closed spine at y0
        ys_a1 = np.linspace(y0, y1, ny)   # alpha = 1 (inner skin of X-fold: L1 <-> L2), open hem at y1
    yv = np.concatenate([ys_a0, ys_a1])
    av = np.concatenate([np.zeros(ny), np.ones(ny)])
    nv = len(yv)

    # Build station list: each station gives (x(alpha), z(alpha)) for all v
    # Inner horizontal offset >= 1.05*spacing keeps every non-incident corner pair >= spacing (> dhat)
    stations = []
    # 1. Bottom flat (L0 at alpha=0, L1 at alpha=1)
    for x in xs_bot:
        stations.append((np.full(nv, x), z0 + av * spacing))
    # 2. Left U-turn around x0 (1.0*spacing vertical, 1.15*spacing horizontal clearance)
    x_wall = x0_flat - (1.05 + 1.15 * (1.0 - av)) * spacing
    z_bot = z0 + av * spacing
    z_top = z0 + (3.0 - av) * spacing
    stations.append((x_wall, z_bot))
    stations.append((x_wall, z_top))
    # 3. Top flat (L3 at alpha=0, L2 at alpha=1)
    for x in xs_top:
        stations.append((np.full(nv, x), z0 + (3.0 - av) * spacing))

    nu = len(stations)
    V = np.zeros((nu * nv, 3), dtype=np.float64)
    for j, (xa, za) in enumerate(stations):
        sl = slice(j * nv, (j + 1) * nv)
        V[sl, 0] = xa
        V[sl, 1] = yv
        V[sl, 2] = za
    F = grid(nv, nu)
    if y_fold == "far":
        F = F[:, [0, 2, 1]].copy()
    layer = np.clip(np.round((V[:, 2] - z0) / spacing).astype(np.int32), 0, 3)
    return V, F, layer


def trifold_2x3(spacing, res, z0, y_fold="near"):
    """Real 2x3 hand-towel fold (6 layers): one continuous flat cloth grid folded in half along Y
    (spine at y0 if y_fold=='near' else y1), then C-folded into thirds along X (outer wrap at x0
    connects top L4/L5 directly into bottom L0/L1, cradling middle L2/L3 inside). 100% 2-manifold."""
    x0, x1, y0, y1 = FOOT
    x0_flat = x0 + 2.20 * spacing
    x1_flat = x1 - 2.20 * spacing
    x_mid_start = x0_flat + 0.15 * spacing   # >= 1.20*spacing clear of left inner wall (x0_flat - 1.05*s)
    nx_mid = max(4, int(round((x1_flat - x_mid_start) / res)) + 1)
    nx_full = max(4, int(round((x1_flat - x0_flat) / res)) + 1)
    ny = max(4, int(round((y1 - y0) / res)) + 1)

    if y_fold == "far":
        ys_a0 = np.linspace(y0, y1, ny)   # alpha = 0 (inner skin at both turns), closed spine at y1
        ys_a1 = np.linspace(y1, y0, ny)   # alpha = 1 (outer skin at both turns), open hem at y0
    else:
        ys_a0 = np.linspace(y1, y0, ny)   # alpha = 0 (inner skin at both turns), closed spine at y0
        ys_a1 = np.linspace(y0, y1, ny)   # alpha = 1 (outer skin at both turns), open hem at y1
    yv = np.concatenate([ys_a0, ys_a1])
    av = np.concatenate([np.zeros(ny), np.ones(ny)])
    nv = len(yv)

    stations = []
    # 1. Middle double-layer (L2 at alpha=0, L3 at alpha=1): x_mid_start -> x1_flat
    for x in np.linspace(x_mid_start, x1_flat, nx_mid):
        stations.append((np.full(nv, x), z0 + (2.0 + av) * spacing))
    # 2. Right turn DOWN at x1_flat: alpha=0 (L2->L1) inside at +1.05s, alpha=1 (L3->L0) outside at +2.20s
    x_rwall = x1_flat + (1.05 + 1.15 * av) * spacing
    z_rmid = z0 + (2.0 + av) * spacing
    z_rbot = z0 + (1.0 - av) * spacing
    stations.append((x_rwall, z_rmid))
    stations.append((x_rwall, z_rbot))
    # 3. Bottom double-layer (L1 at alpha=0, L0 at alpha=1): x1_flat -> x0_flat
    for x in np.linspace(x1_flat, x0_flat, nx_full):
        stations.append((np.full(nv, x), z0 + (1.0 - av) * spacing))
    # 4. Left outer wrap UP at x0_flat: alpha=0 (L1->L4) inside at -1.05s, alpha=1 (L0->L5) outside at -2.20s
    x_lwall = x0_flat - (1.05 + 1.15 * av) * spacing
    z_lbot = z0 + (1.0 - av) * spacing
    z_ltop = z0 + (4.0 + av) * spacing
    stations.append((x_lwall, z_lbot))
    for frac in (1.0 / 3.0, 2.0 / 3.0):
        stations.append((x_lwall, (1.0 - frac) * z_lbot + frac * z_ltop))
    stations.append((x_lwall, z_ltop))
    # 5. Top double-layer (L4 at alpha=0, L5 at alpha=1): x0_flat -> x1_flat
    for x in np.linspace(x0_flat, x1_flat, nx_full):
        stations.append((np.full(nv, x), z0 + (4.0 + av) * spacing))

    nu = len(stations)
    V = np.zeros((nu * nv, 3), dtype=np.float64)
    for j, (xa, za) in enumerate(stations):
        sl = slice(j * nv, (j + 1) * nv)
        V[sl, 0] = xa
        V[sl, 1] = yv
        V[sl, 2] = za
    F = grid(nv, nu)
    if y_fold == "far":
        F = F[:, [0, 2, 1]].copy()
    layer = np.clip(np.round((V[:, 2] - z0) / spacing).astype(np.int32), 0, 5)
    return V, F, layer


def quilted(thick, res, z0, stride=4):
    """Watertight 100% 2-manifold double-walled quilted cloth shell (genus g).
    Top and bottom grids separated by `thick`, sealed around the perimeter and stitched
    through the thickness by vertical square tubes every `stride` grid cells (every edge
    belongs to exactly 2 triangles, compatible with PrepareQuadBendingQ)."""
    x0, x1, y0, y1 = FOOT
    nx = int(round((x1 - x0) / res)) + 1
    ny = int(round((y1 - y0) / res)) + 1
    xs, ys = np.linspace(x0, x1, nx), np.linspace(y0, y1, ny)
    n_plane = nx * ny
    bot = np.array([[x, y, z0] for y in ys for x in xs], dtype=np.float64)
    top = np.array([[x, y, z0 + thick] for y in ys for x in xs], dtype=np.float64)
    V = np.vstack([bot, top])
    b = lambda i, j: j * nx + i
    t = lambda i, j: n_plane + j * nx + i
    holes = {(i, j) for j in range(2, ny - 3, stride) for i in range(2, nx - 3, stride)} if stride > 0 else set()
    F = []

    def add_quad(v0, v1, v2, v3, flip_diag=False):
        if not flip_diag:
            F.append([v0, v1, v2]); F.append([v0, v2, v3])
        else:
            F.append([v0, v1, v3]); F.append([v1, v2, v3])

    for j in range(ny - 1):
        for i in range(nx - 1):
            if (i, j) in holes:
                b00, b10, b11, b01 = b(i, j), b(i + 1, j), b(i + 1, j + 1), b(i, j + 1)
                t00, t10, t11, t01 = t(i, j), t(i + 1, j), t(i + 1, j + 1), t(i, j + 1)
                add_quad(b00, t00, t10, b10)
                add_quad(b10, t10, t11, b11)
                add_quad(b11, t11, t01, b01)
                add_quad(b01, t01, t00, b00)
            else:
                flip = ((i + j) % 2 == 1)
                add_quad(t(i, j), t(i + 1, j), t(i + 1, j + 1), t(i, j + 1), flip)
                add_quad(b(i, j), b(i, j + 1), b(i + 1, j + 1), b(i + 1, j), flip)
    for i in range(nx - 1):
        add_quad(b(i, 0), b(i + 1, 0), t(i + 1, 0), t(i, 0))
        add_quad(b(i + 1, ny - 1), b(i, ny - 1), t(i, ny - 1), t(i + 1, ny - 1))
    for j in range(ny - 1):
        add_quad(b(0, j + 1), b(0, j), t(0, j), t(0, j + 1))
        add_quad(b(nx - 1, j), b(nx - 1, j + 1), t(nx - 1, j + 1), t(nx - 1, j))
    layer = np.concatenate([np.zeros(n_plane, dtype=np.int32), np.ones(n_plane, dtype=np.int32)])
    return V, np.array(F, dtype=np.int32), layer


def foam(n, sheet, gap, res, z0, nz=1, fold="sheets"):
    """n soft slabs of thickness `sheet`, `gap` apart, each a grid of hexahedra cut into six tetrahedra.
    fold="accordion" glues neighbouring slabs along one element row at alternating y edges (a seam of thin elements).
    Returns nodes, tetrahedra, the layer of every node, the boundary triangles (for drawing)."""
    x0, x1, y0, y1 = FOOT
    nx, ny = int(round((x1 - x0) / res)) + 1, int(round((y1 - y0) / res)) + 1
    xs, ys = np.linspace(x0, x1, nx), np.linspace(y0, y1, ny)
    per = nx * ny * (nz + 1)
    idx = lambda k, i, j, m: k * per + m * nx * ny + j * nx + i
    V, T, layer = [], [], []

    def hexa(c):                                        # c: the 8 corners 000 100 110 010 001 101 111 011
        for a_, b_, d_ in ((1, 2, 6), (2, 3, 6), (3, 7, 6), (7, 4, 6), (4, 5, 6), (5, 1, 6)):
            T.append([c[0], c[a_], c[b_], c[d_]])

    for k in range(n):
        zb = z0 + k * (sheet + gap)
        for m in range(nz + 1):
            for y in ys:
                for x in xs:
                    V.append([x, y, zb + sheet * m / nz])
        layer += [k] * per
        for m in range(nz):
            for j in range(ny - 1):
                for i in range(nx - 1):
                    hexa([idx(k, i, j, m), idx(k, i + 1, j, m), idx(k, i + 1, j + 1, m), idx(k, i, j + 1, m),
                          idx(k, i, j, m + 1), idx(k, i + 1, j, m + 1), idx(k, i + 1, j + 1, m + 1), idx(k, i, j + 1, m + 1)])
        if fold in ("accordion", "book") and k < n - 1:  # the seam to the slab above, at the far edge (even k) or the near edge
            j = ny - 2 if (fold == "book" or k % 2 == 0) else 0      # book: every seam at the far edge (a spine)
            for i in range(nx - 1):
                hexa([idx(k, i, j, nz), idx(k, i + 1, j, nz), idx(k, i + 1, j + 1, nz), idx(k, i, j + 1, nz),
                      idx(k + 1, i, j, 0), idx(k + 1, i + 1, j, 0), idx(k + 1, i + 1, j + 1, 0), idx(k + 1, i, j + 1, 0)])
    V, T = np.array(V), np.array(T, np.int32)
    det = np.linalg.det(V[T][:, 1:] - V[T][:, :1])
    T[det < 0] = T[det < 0][:, [0, 2, 1, 3]]
    faces = T[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3)
    u, inv, cnt = np.unique(np.sort(faces, 1), axis=0, return_inverse=True, return_counts=True)
    return V, T, np.array(layer), faces[cnt[inv.ravel()] == 1].astype(np.int32)


def apply_waffle(V, foot, fold, y_fold="near", amp=0.0009, pitch=0.018, margin=0.014, z_floor=0.0019):
    """Conformal 2D waffle-weave micro-relief on flat panel interiors, tapering smoothly (C1 cosine)
    to 0 at all fold turns so 180-deg creases stay unstrained while panels gain geometric flexural stiffness."""
    x0, x1, y0, y1 = foot
    V2 = V.copy()
    x, y = V2[:, 0], V2[:, 1]
    tx_l = np.clip((x - (x0 + 0.005)) / margin, 0.0, 1.0)
    tx_r = np.clip(((x1 - 0.005) - x) / margin, 0.0, 1.0)
    wx = 0.25 * (1.0 - np.cos(np.pi * tx_l)) * (1.0 - np.cos(np.pi * tx_r))
    if fold in ("quarter_fold", "trifold_2x3"):
        ty = np.clip((y - y0) / margin, 0.0, 1.0) if y_fold == "near" else np.clip((y1 - y) / margin, 0.0, 1.0)
        wy = 0.5 * (1.0 - np.cos(np.pi * ty))
    else:
        wy = 1.0
    V2[:, 2] += amp * np.sin(2.0 * np.pi * (x - x0) / pitch) * np.sin(2.0 * np.pi * (y - y0) / pitch) * wx * wy
    if V2[:, 2].min() < z_floor:
        V2[:, 2] += (z_floor - V2[:, 2].min())
    return V2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--model", default="shell", choices=("shell", "foam"), help="thin cloth shells, or soft tetrahedral slabs")
    ap.add_argument("--sheet", type=float, default=0.007, help="foam: thickness of one slab (m)")
    ap.add_argument("--nz", type=int, default=1, help="foam: elements through a slab")
    ap.add_argument("--jaw", default="recorded", choices=("recorded", "servo"),
                    help="recorded: the measured gripper joint, prescribed; servo: the recorded COMMAND through the motor's spring")
    ap.add_argument("--jaw-k", type=float, default=38.2e3, help="servo: N/m per finger (kp 5 N m/rad over 8.091 mm/rad, two fingers)")
    ap.add_argument("--arm-k", type=float, default=0.0, help="stiffness of the arm that carries the hand, N/m (0 = rigid path)")
    ap.add_argument("--arm-kz", type=float, default=0.0,
                    help="if > 0, constant arm Z stiffness across ALL frames (anisotropic constant compliance, no phase switch)")
    ap.add_argument("--arm-kz-grasp", type=float, default=0.0,
                    help="if > 0, override arm Z stiffness during grasp frames (<= 3150) to prevent upward bounce")
    ap.add_argument("--preset", choices=("none", "f2b"), default="none",
                    help="f2b: apply the final selected F2b folded coral-fleece preset (explicit CLI flags still override)")
    ap.add_argument("--scene", default=os.path.join(REPO_ROOT, "service_frames_0001_3070.usdc"))
    ap.add_argument("--palm", default="recorded", choices=("recorded", "reference"))
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--dhat", type=float, default=0.004)
    ap.add_argument("--res", type=float, default=0.0055)
    ap.add_argument("--fold", default="sheets",
                    choices=("sheets", "accordion", "book", "zigzag", "zigzag_x", "spiral_x", "quarter_fold", "trifold_2x3", "quilted"))
    ap.add_argument("--quilt-thick", type=float, default=0.007, help="quilted shell: geometric thickness between top & bottom walls (m)")
    ap.add_argument("--quilt-stride", type=int, default=4, help="quilted shell: grid stride between through-thickness quilt tubes (0 = hollow pillow)")
    ap.add_argument("--free-ends", default="near", choices=("near", "far"),
                    help="accordion/zigzag with an even number of layers: the strip's two free ends lie at the edge the hand grasps (near, "
                         "as in every run so far) or, mirrored, at the far edge (far: the grasped edge has only folds)")
    ap.add_argument("--y-fold", default="near", choices=("near", "far"),
                    help="quarter_fold/trifold_2x3: place the closed Y-fold spine on near edge y0 (near, matching real G1 video) or far edge y1 (far)")
    ap.add_argument("--x-fold", default="left", choices=("left", "right"),
                    help="spiral_x/quarter_fold/trifold_2x3: place the main outer X-fold spine on left edge x0 (left) or right edge x1 (right, matching real G1 video)")
    ap.add_argument("--foot", type=float, nargs=4, default=None, metavar=("X0", "X1", "Y0", "Y1"),
                    help="explicit initial towel footprint (x0, x1, y0, y1) in table frame (m), overriding FOOT")
    ap.add_argument("--foot-dx", type=float, default=0.0, help="shift initial towel footprint X bounds by dx (m), e.g. -0.018 to match real camera left overhang")
    ap.add_argument("--foot-dy", type=float, default=0.0, help="shift initial towel footprint Y bounds by dy (m)")
    ap.add_argument("--spacing-scale", type=float, default=1.02, help="initial inter-layer spacing / dhat ratio (default 1.02; use ~1.12 with --waffle-amp)")
    ap.add_argument("--waffle-amp", type=float, default=0.0, help="2D conformal waffle-weave relief amplitude on flat panels (m), tapering to 0 at fold creases")
    ap.add_argument("--waffle-pitch", type=float, default=0.018, help="spatial period of 2D waffle-weave relief (m)")
    ap.add_argument("--thickness", type=float, default=0.002)
    ap.add_argument("--young", type=float, default=3e5)
    ap.add_argument("--bend", type=float, default=3e4)
    ap.add_argument("--mass", type=float, default=0.052)
    ap.add_argument("--poisson", type=float, default=0.3)
    ap.add_argument("--strain-rate", type=float, default=100.0,
                    help="Baraff-Witkin strain_rate (solver default 100): shear stiffness = 0.03 * strain_rate * stretch "
                         "stiffness, and the strength of the stiffening once a triangle is stretched")
    ap.add_argument("--mu-cloth", type=float, default=1.0)
    ap.add_argument("--mu-pad", type=float, default=1.35)
    ap.add_argument("--mu-table", type=float, default=0.3)
    ap.add_argument("--z-offset", type=float, default=0.0, help="shift the palm path up (+) or down (-), m")
    ap.add_argument("--z-until", type=int, nargs=2, default=(10**6, 10**6 + 1), help="frames between which --z-offset fades to zero")
    ap.add_argument("--x-offset", type=float, default=0.0, help="shift the palm path along table X (+ right / - left) during grasp, m")
    ap.add_argument("--x-until", type=int, nargs=2, default=(3210, 3290), help="frames between which --x-offset fades smoothly to zero")
    ap.add_argument("--driver", default=None, choices=("teleport", "set"), help="how the drivers are placed (default: teleport, or set with --props free)")
    ap.add_argument("--props", default="fixed", choices=("fixed", "free", "away"),
                    help="the plate (with the fruit), the pitcher and the cup: obstacles, bodies that can be pushed, or the same free bodies parked at the far end of the table (a control: nothing in the towel's way, same scene otherwise)")
    ap.add_argument("--prop-mass", type=float, nargs=3, default=(1.0, 0.8, 0.2), help="--props free: mass of the plate with the fruit, the pitcher, the cup (kg)")
    ap.add_argument("--joint", type=float, default=180.0, help="fixed-joint strength of the drivers")
    ap.add_argument("--stop", type=int, default=3170)
    ap.add_argument("--hold", type=int, default=None,
                    help="a hold test: from this frame on the hand (palm path and gripper command) stays where it is at that frame")
    ap.add_argument("--substeps", type=int, default=4)
    ap.add_argument("--buff", type=float, default=6.0)
    ap.add_argument("--epsv", type=float, default=1e-4, help="absolute_epsv: friction stiction threshold, m/s (solver default 1e-4)")
    ap.add_argument("--no-anchor", action="store_true", help="friction_anchor=False: the legacy per-step friction reset")
    ap.add_argument("--freeze-rot", type=int, default=None,
                    help="from this frame on the palm keeps its orientation of that frame (the path's translation is kept): a carry without turning")
    ap.add_argument("--save-hand-verts", action="store_true", help="every 5th frame, save the palm and finger bodies' vertices as the solver has them")
    ap.add_argument("--dry", default=None, help="build the scene, save the bodies' raw transforms after loading to this .npz, and stop")
    ap.add_argument("--save-forces", action="store_true",
                    help="every 5th frame from 3150 on, save the cloth's per-node contact forces (barrier; the friction the solver used), N")
    ap.add_argument("--settle", type=int, default=0, help="frames to let the stack settle before the hand moves")
    ap.add_argument("--newton-cap", type=int, default=42)
    ap.add_argument("--newton-vtol", type=float, default=0.0028)
    ap.add_argument("--pcg-tol", type=float, default=1e-6)
    ap.add_argument("--debug-newton", action="store_true", help="print the Newton iterations of every step")
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--preset", choices=("none", "f2b"), default="none")
    known_pre, _ = pre.parse_known_args()
    if known_pre.preset == "f2b":
        ap.set_defaults(
            model="shell", res=0.005, thickness=0.002, palm="reference", jaw="servo",
            arm_k=5000.0, arm_kz_grasp=50000.0, newton_vtol=0.05, props="free", buff=12.0,
            fold="trifold_2x3", x_fold="right", y_fold="near", layers=6, dhat=0.002,
            foot=(1.002, 1.202, 0.058, 0.262), young=2.0e6, bend=2.0e6,
            waffle_amp=0.00115, waffle_pitch=0.020, spacing_scale=1.12, stop=3944,
        )
    a = ap.parse_args()
    if a.driver is None:
        a.driver = "set" if a.props in ("free", "away") else "teleport"
    sp_compat.apply()
    a.scene = os.path.abspath(a.scene)
    w = os.path.abspath(a.out)
    os.makedirs(w, exist_ok=True)
    ns, start = a.substeps, 3070
    dt = 1.0 / (30 * ns)

    # ---- the scene, as examples/towel_replay/solve.py builds it ----------------------------------------------------------
    ref = np.load(os.path.join(REPO_ROOT, "examples", "towel_replay", "reference_motion.npz"))
    names, L = ref["links"], ref["link_table"]
    usd = Usd.Stage.Open(a.scene)
    tip = UsdGeom.XformCache(3070)
    T = np.array(tip.GetLocalToWorldTransform(usd.GetPrimAtPath("/World/TableFrame"))).T
    Ti = np.linalg.inv(T)
    robot = usd.GetPrimAtPath("/World/Robot")
    ik = ArmIK(names, ref["joints"], robot.GetAttribute("sim:kinematicURDF").Get(), use_waist=True)

    def group_mesh(prim, world_to_local):
        parts = []
        for child in Usd.PrimRange(prim):
            if not child.IsA(UsdGeom.Mesh) or child.GetDisplayName() == "Optional_Removable_Label":
                continue
            m = UsdGeom.Mesh(child)
            points = np.asarray(m.GetPointsAttr().Get())
            faces = np.asarray(m.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            transform = world_to_local @ np.array(tip.GetLocalToWorldTransform(child)).T
            parts.append(trimesh.Trimesh(points @ transform[:3, :3].T + transform[:3, 3], faces, process=True))
        return trimesh.util.concatenate(parts)

    def link_mesh(name):
        prim = usd.GetPrimAtPath("/World/Robot/" + str(name))
        return group_mesh(prim, np.linalg.inv(np.array(tip.GetLocalToWorldTransform(prim)).T))

    prop_meshes = {str(n): group_mesh(usd.GetPrimAtPath("/World/Objects/" + Tf.MakeValidIdentifier(str(n))), Ti)
                   for n in ref["props"]}
    pieces = [link_mesh(names[j]) for j in ik.fingers]
    palm_full = link_mesh(names[ik.palm])
    box = trimesh.creation.box((1.22951, 0.59881, 0.032))
    box.apply_translation([1.22951 / 2, 0.59881 / 2, -0.016])
    dirs = trimesh.creation.icosphere(subdivisions=1).vertices
    mount = trimesh.convex.convex_hull(HalfspaceIntersection(
        np.c_[dirs, -np.max(palm_full.vertices @ dirs.T, axis=0) - 0.00012], palm_full.vertices.mean(0)).intersections)

    def usd_pose(index):
        link = usd.GetPrimAtPath("/World/Robot/" + str(names[index]))
        return Ti @ np.asarray(tip.GetLocalToWorldTransform(link)).T

    p0 = usd_pose(ik.palm)
    jaws0 = np.asarray([usd_pose(j) for j in ik.fingers])
    axes = np.array([[0, -1, 0], [0, 1, 0]])
    J = np.repeat(np.eye(4)[None], 2, axis=0)
    J[:, 1, 3] = axes[:, 1] * float((np.linalg.inv(p0) @ jaws0)[1, 1, 3])
    reference_jaw = J[:, 1, 3] * axes[:, 1]
    settings = np.array([np.eye(4), p0, *(p0 @ J)])
    global FOOT
    if a.foot is not None:
        FOOT = tuple(float(v) for v in a.foot)
    if a.foot_dx != 0.0 or a.foot_dy != 0.0:
        FOOT = (FOOT[0] + a.foot_dx, FOOT[1] + a.foot_dx, FOOT[2] + a.foot_dy, FOOT[3] + a.foot_dy)
    os.chdir(w)
    area = (FOOT[1] - FOOT[0]) * (FOOT[3] - FOOT[2])
    spacing = a.spacing_scale * a.dhat
    if a.model == "shell" and a.fold in ("quilted", "zigzag_x", "spiral_x", "quarter_fold", "trifold_2x3"):
        if a.fold == "quilted":
            CV_pre, CF_pre, layer_pre = quilted(a.quilt_thick, a.res, 0.95 * a.dhat, a.quilt_stride)
        elif a.fold == "zigzag_x":
            CV_pre, CF_pre, layer_pre = zigzag_x(a.layers, spacing, a.res, 0.95 * a.dhat)
            if a.free_ends == "far":                    # mirror across x: folds 0-1, 2-3, 4-5 sit at x0 (nearest to pinch)
                CV_pre[:, 0] = FOOT[0] + FOOT[1] - CV_pre[:, 0]
                CF_pre = CF_pre[:, [0, 2, 1]].copy()
        elif a.fold == "spiral_x":
            CV_pre, CF_pre, layer_pre = spiral_x(a.layers, spacing, a.res, 0.95 * a.dhat)
        elif a.fold == "quarter_fold":
            CV_pre, CF_pre, layer_pre = quarter_fold(spacing, a.res, 0.95 * a.dhat, y_fold=a.y_fold)
            a.layers = 4
        elif a.fold == "trifold_2x3":
            CV_pre, CF_pre, layer_pre = trifold_2x3(spacing, a.res, 0.95 * a.dhat, y_fold=a.y_fold)
            a.layers = 6
        if a.fold in ("spiral_x", "quarter_fold", "trifold_2x3") and a.x_fold == "right":
            CV_pre[:, 0] = FOOT[0] + FOOT[1] - CV_pre[:, 0]
            CF_pre = CF_pre[:, [0, 2, 1]].copy()
        if a.waffle_amp > 0.0:
            CV_pre = apply_waffle(CV_pre, FOOT, a.fold, y_fold=a.y_fold, amp=a.waffle_amp, pitch=a.waffle_pitch, z_floor=0.95 * a.dhat)
        mesh_area = 0.5 * np.linalg.norm(
            np.cross(CV_pre[CF_pre[:, 1]] - CV_pre[CF_pre[:, 0]], CV_pre[CF_pre[:, 2]] - CV_pre[CF_pre[:, 0]]), axis=1
        ).sum()
        density = a.mass / (mesh_area * a.thickness)
    else:
        CV_pre = CF_pre = layer_pre = None
        density = a.mass / (a.layers * area * a.thickness)
    e = Engine(Config(dt=dt, gravity=(0, 0, -9.81), ground_normal=(0, 0, 1), ground_offset=-0.65, absolute_dhat=a.dhat,
                      friction_rate=0.78, gd_friction_rate=0.65, preconditioner_type=1, newton_iter_cap=a.newton_cap,
                      collision_detection_buff_scale=a.buff, velocity_damping=0.027, prismatic_strength_ratio=1e7,
                      prismatic_driving_strength_ratio=1.0e4, newton_velocity_tol=a.newton_vtol, pcg_tol=a.pcg_tol,
                      energy_abs_tol=1.0e-10, energy_rel_tol=1.0e-9, poisson_rate=a.poisson,
                      cloth_thickness=a.thickness, cloth_young_modulus=a.young, bend_young_modulus=a.bend,
                      cloth_density=density, absolute_epsv=a.epsv, friction_anchor=not a.no_anchor,
                      strain_rate=a.strain_rate))
    e.set_log_level(0)
    # The solver writes every loaded mesh to a fixed file, /tmp/stiffgipc_mesh_data/tmp_mesh_<load index>.obj
    # (StiffGIPC/sim_engine.cu:3853), and reads it back: runs that start together on one machine read each other's meshes.
    # So the loading, up to finalize(), takes a machine-wide lock.
    mesh_lock = open("/tmp/stiffgipc_mesh_data.lock", "w")
    fcntl.flock(mesh_lock, fcntl.LOCK_EX)
    parts = []
    for mesh in pieces:
        comps = sorted(mesh.split(only_watertight=False), key=lambda v: -v.area)
        parts.append(trimesh.util.concatenate([m if j in (0, 3) or len(m.faces) < 8 else m.convex_hull for j, m in enumerate(comps)]))
    for j, (mesh, X) in enumerate(zip([box, mount, *parts], settings)):
        e.load_mesh_from_data(mesh.vertices, mesh.faces, body_type="ABD", boundary_type=("Fixed" if j == 0 else "Free"),
                              transform=X, young_modulus=1e9)
        if j > 0:
            e.native.set_abd_body_mass(j, 0.19138 if j == 1 else 0.0867)
        if j >= 2:
            e.native.set_body_friction(j, a.mu_pad)
    e.native.set_body_friction(0, a.mu_table)
    hulls = {}
    for owner, m in prop_meshes.items():
        v = m.vertices
        if owner == "Plate":
            hull = trimesh.Trimesh(ref["plate_vertices"], ref["plate_faces"], process=False)
        elif owner == "Cup":
            hull = m.simplify_quadric_decimation(face_count=1100)
            hull.remove_unreferenced_vertices()
            hull.vertices += 0.00017 * hull.vertex_normals
        else:
            hull = trimesh.convex.convex_hull(HalfspaceIntersection(
                np.c_[dirs, -np.max(v @ dirs.T, axis=0) - 0.00012], v.mean(0)).intersections)
        hulls[owner] = hull
    owners = list(hulls)
    prop_ids, prop_owner = [], np.zeros(len(owners), np.int32)      # the movable bodies; which of them carries each prop (for the pictures)
    for j, owner in enumerate(owners, 4):
        hull = hulls[owner]
        if a.props == "fixed":                          # as examples/towel_replay/solve.py: obstacles that cannot be pushed
            e.load_mesh_from_data(hull.vertices, hull.faces, body_type="ABD", boundary_type="Fixed", young_modulus=1e9)
            for fixed in [0, 1, *range(4, j)]:
                e.native.add_collision_exclusion(fixed, j)
            continue
        if owner == "Plate":                            # the plate and the fruit on it: one rigid body
            group = [o for o in owners if o not in ("Pitcher_Body", "Cup")]
            mesh, mass = trimesh.util.concatenate([hulls[o] for o in group]), a.prop_mass[0]
        elif owner in ("Pitcher_Body", "Cup"):
            group, mesh, mass = [owner], hull, a.prop_mass[1 if owner == "Pitcher_Body" else 2]
        else:                                           # the fruit ride on the plate's body: a placeholder under the table keeps the body numbering
            dummy = trimesh.creation.box((0.02, 0.02, 0.02))
            dummy.apply_translation([0.2 + 0.1 * (j - 4), 0.3, -0.3])
            e.load_mesh_from_data(dummy.vertices, dummy.faces, body_type="ABD", boundary_type="Fixed", young_modulus=1e9)
            for other in [0, 1, 2, 3, *range(4, j), 14]:
                e.native.add_collision_exclusion(other, j)
            continue
        V = np.array(mesh.vertices)
        V[:, 2] += a.dhat - V[:, 2].min()               # resting on the table's contact layer
        if a.props == "away":                           # the control: the same free bodies, parked at the far (left) end of the table, out of
            V[:, :2] += {"Plate": (-0.444, 0.0), "Pitcher_Body": (-0.666, 0.203), "Cup": (-0.671, 0.291)}[owner]   # reach (the towel stays at x > 0.47 m)
        e.load_mesh_from_data(V, np.asarray(mesh.faces), body_type="ABD", boundary_type="Free", young_modulus=1e9)
        e.native.set_abd_body_mass(j, mass)
        e.native.add_collision_exclusion(1, j)          # as in the fixed scene: the palm's hull does not collide with the props
        for o in group:
            prop_owner[owners.index(o)] = len(prop_ids)
        prop_ids.append(j)
    prop_ids = np.array(prop_ids, dtype=np.int32)
    driver_ids = np.arange(11, 14, dtype=np.int32)
    cloth_id = 14
    for idx, driver in enumerate(driver_ids):
        physical = idx + 1
        pose = settings[physical]
        e.load_mesh_from_data(box.vertices, box.faces, body_type="ABD", boundary_type="Fixed", transform=pose, young_modulus=1e9)
        for other in range(int(driver)):
            e.native.add_collision_exclusion(int(driver), other)
        e.add_fixed_joint(int(driver), physical, pose[:3, 3], pose[:3, 0], pose[:3, 2])
    for driver in driver_ids:
        e.native.add_collision_exclusion(int(driver), cloth_id)
        e.add_ground_collision_skip(int(driver))

    # ---- the towel: layers of cloth --------------------------------------------------------------------------------------
    if a.model == "shell":
        if CV_pre is not None:
            CV, CF, layer = CV_pre, CF_pre, layer_pre
        elif a.fold == "sheets":
            CV, CF, layer = sheets(a.layers, spacing, a.res, 0.95 * a.dhat)
        else:                                           # one strip folded back and forth; "zigzag" folds sharply (no arc nodes)
            CV, CF, layer = accordion(a.layers, spacing, a.res, 0.95 * a.dhat, hairpin=(a.fold == "zigzag"))
            if a.free_ends == "far":                    # mirror across the footprint's middle (y): folds 0-1, 2-3, 4-5 come to the grasped edge
                CV[:, 1] = FOOT[2] + FOOT[3] - CV[:, 1]
                CF = CF[:, [0, 2, 1]].copy()
        e.load_mesh_from_data(CV, CF, verts_per_face=3, dimensions=2, body_type="FEM", young_modulus=a.young)
    else:
        CV, CT, layer, CF = foam(a.layers, a.sheet, spacing, a.res, 0.95 * a.dhat, a.nz, a.fold)
        e.load_mesh_from_data(CV, CT, verts_per_face=4, dimensions=3, body_type="FEM", young_modulus=a.young)
        volume = np.abs(np.linalg.det(CV[CT][:, 1:] - CV[CT][:, :1])).sum() / 6.0
        density = a.mass / volume
        e.native.set_soft_body_density(cloth_id, density)
    e.native.set_body_friction(cloth_id, a.mu_cloth)
    for p, q in [(0, 1), (1, 2), (1, 3), (2, 3)]:
        e.native.add_collision_exclusion(p, q)
    e.finalize()
    fcntl.flock(mesh_lock, fcntl.LOCK_UN)
    driver_cal = np.linalg.inv(settings[1:]) @ e.get_abd_body_transforms(driver_ids)
    for i in range(3):
        e.native.set_fixed_joint_strength(i, a.joint)
    keys = np.arange(4, dtype=np.int32)
    bodies = e.get_bodies()
    cloth, fingers = bodies[cloth_id], bodies[2:4]
    uncal = np.linalg.inv(np.linalg.inv(settings) @ e.get_abd_body_transforms(keys))
    if a.dry:
        # raw = without work/sp_compat.py's read flip (which flips back what it patched); for undoing that flip in saved runs
        raw = sp_compat._flip(e.get_abd_body_transforms(keys))
        np.savez(a.dry, raw_keys=raw, settings=settings, uncal=uncal, raw_drivers=sp_compat._flip(e.get_abd_body_transforms(driver_ids)))
        print("dry: saved", a.dry, flush=True)
        return
    if a.model == "shell":
        print(f"cloth: {a.fold}, {a.layers} layers, {len(CV)} nodes, {len(CF)} triangles, dhat {1e3 * a.dhat:.2f} mm, mass {1e3 * a.mass:.0f} g "
              f"(density {density:.0f} kg/m3 at {1e3 * a.thickness:.1f} mm); membrane E h = {a.young * a.thickness:.0f} N/m; "
              f"bending rigidity {a.bend * a.thickness ** 3 / (24 * (1 - a.poisson ** 2)):.2e} N m; friction cloth {a.mu_cloth} pad {a.mu_pad} table {a.mu_table}; "
              f"Baraff-Witkin: E {a.young:g} Pa, poisson {a.poisson}, strain_rate {a.strain_rate:g}", flush=True)
    else:
        print(f"foam: {a.fold}, {a.layers} slabs of {1e3 * a.sheet:.1f} mm, {len(CV)} nodes, {len(CT)} tetrahedra, dhat {1e3 * a.dhat:.2f} mm, "
              f"mass {1e3 * a.mass:.0f} g (density {density:.0f} kg/m3), E {a.young:.0f} Pa, poisson {a.poisson}; "
              f"stack height {1e3 * CV[:, 2].max():.1f} mm; friction cloth {a.mu_cloth} pad {a.mu_pad} table {a.mu_table}", flush=True)

    def contact(body):
        return e.get_pair_contact_force(cloth.vertex_offset, cloth.vertex_count, body.vertex_offset, body.vertex_count) / dt**2

    def vertices():
        return e.get_vertices()[cloth.vertex_offset:cloth.vertex_offset + cloth.vertex_count].copy()

    def place(T):
        """Put the three drivers at T. teleport_abd_bodies (what move_kinematic_bodies is mapped to on the public wheel) stops
        every OTHER free rigid body from moving (work/tests/teleport_freezes_free.py); set_abd_body_transforms does not."""
        if a.driver == "set":
            e.set_abd_body_transforms(driver_ids, T)
        else:
            e.move_kinematic_bodies(driver_ids, T)

    def poses_at(h, close):
        local = J.copy()
        local[:, :3, 3] += axes * close[:, None]
        return np.concatenate((h[None], h @ local), axis=0)

    # ---- the hand: a given palm path and the recorded gripper joint ---------------------------------------------------------
    REC = np.load(os.path.join(HERE, "recorded_telemetry_3070_3944.npz"))
    rn = [str(x) for x in REC["joints"]]
    rec_jaw = REC["rec_jaw"] if "rec_jaw" in REC.files else REC["q"][:, rn.index("right_dex1_finger_joint_1")]
    path = REC["palm"].copy() if a.palm == "recorded" else L[:, ik.palm].copy()
    # the height correction: in full up to frame --z-until[0], faded out (smoothstep) by --z-until[1]
    fz = np.arange(3070, 3070 + len(path))
    uz = np.clip((fz - a.z_until[0]) / max(1, a.z_until[1] - a.z_until[0]), 0.0, 1.0)
    path[:, 2, 3] += a.z_offset * (1.0 - uz * uz * (3 - 2 * uz))
    if a.x_offset != 0.0:
        u_in = np.clip((fz - 3070) / 6.0, 0.0, 1.0)
        w_in = u_in * u_in * (3.0 - 2.0 * u_in)
        u_out = np.clip((fz - a.x_until[0]) / max(1, a.x_until[1] - a.x_until[0]), 0.0, 1.0)
        w_out = 1.0 - u_out * u_out * (3.0 - 2.0 * u_out)
        path[:, 0, 3] += a.x_offset * w_in * w_out
    if a.freeze_rot is not None:
        path[a.freeze_rot - 3070:, :3, :3] = path[a.freeze_rot - 3070, :3, :3]
    base_q_all = (REC["q"] if a.palm == "recorded" else ref["arm_reference"]).copy()
    arm_joints_all = base_q_all[:, ik.indices].copy()
    if a.x_offset != 0.0 or a.z_offset != 0.0:
        prev_ik = np.zeros(len(ik.indices))
        for k_i in range(len(path)):
            _, ang_i, prev_ik, _, _ = ik.solve(L[k_i], base_q_all[k_i, ik.indices], path[k_i], prev_ik)
            arm_joints_all[k_i] = ang_i
    q_start = float(reference_jaw[0])
    # the gripper motor's COMMAND as a joint value per frame (joint = 8.091 mm/rad * motor - 20 mm)
    cmd_jaw = REC["cmd_jaw"]
    servo_q, servo_F = q_start, np.zeros(2)
    darm, Fh = np.zeros(3), np.zeros(3)                 # the arm's compliance: offset of the hand and the (filtered) force on it
    others = [bodies[0], *bodies[4:11]]                 # what the fingers can touch besides the towel: the table and the props

    def hand_force():
        """The contact force on the hand (palm + two fingers), N: get_pair_contact_force(A, B) is the force on B from A."""
        F = np.zeros(3)
        for b in (bodies[1], *fingers):
            F += e.get_pair_contact_force(cloth.vertex_offset, cloth.vertex_count, b.vertex_offset, b.vertex_count) / dt**2
        for b in fingers:
            for o in others:
                F += e.get_pair_contact_force(o.vertex_offset, o.vertex_count, b.vertex_offset, b.vertex_count) / dt**2
        return F
    for s in range(a.settle * ns):                      # the stack settles, the hand waits at its handoff pose
        place(poses_at(p0, np.zeros(2)) @ driver_cal)
        e.step()
    palm, jaws, CL, FF, SS, frames, OFF, FH, PT = [], [], [], [], [], [], [], [], []
    FN, FT, FFR = [], [], []
    HV, HVF = [], []
    PT0 = e.get_abd_body_transforms(prop_ids) if len(prop_ids) else np.zeros((0, 4, 4))
    t0 = time.time()
    prev_h, prev_q = p0, q_start
    for f in range(start + 1, a.stop + 1):
        g = f if a.hold is None else min(f, a.hold)       # --hold: the hand stops at frame a.hold
        h1 = path[g - 3070]
        q1 = float(np.clip(rec_jaw[g - 3070], -0.0198, 0.0245))
        measured = []
        c0, c1 = float(cmd_jaw[g - 3071]), float(cmd_jaw[g - 3070])
        if a.hold is not None and f > a.hold:
            c0 = c1
        for sub in range(1, ns + 1):
            u = sub / ns
            h = interpolate_rigid(prev_h[None], h1[None], u)[0]
            if a.arm_k > 0:
                # the arm yields: an admittance on the contact force on the hand (rate limited, as the jaw servo)
                kz = a.arm_kz if a.arm_kz > 0 else (a.arm_kz_grasp if (a.arm_kz_grasp > 0 and f <= 3150) else a.arm_k)
                k_vec = np.array([a.arm_k, a.arm_k, kz])
                darm += np.clip((Fh / k_vec - darm) * 0.36, -0.3 * dt, 0.3 * dt)
                h[:3, 3] += darm
            if a.jaw == "servo":
                # the motor is a position spring on its command: the fingers stop where the fold's push balances it
                target = c0 + (c1 - c0) * u + (0.65 * servo_F.mean() + 0.35 * servo_F.max()) / a.jaw_k
                servo_q += float(np.clip((target - servo_q) * 0.36, -0.10 * dt, 0.10 * dt))
                servo_q = float(np.clip(servo_q, -0.0198, 0.0245))
                close = np.full(2, servo_q) - reference_jaw
            else:
                close = np.full(2, prev_q + (q1 - prev_q) * u) - reference_jaw
            place(poses_at(h, close) @ driver_cal)
            t_step = time.time()
            e.step()
            if a.debug_newton:
                print("NEWTON", f, sub, f"{time.time() - t_step:.3f} s", flush=True)
            measured.append(np.array([-contact(b) for b in fingers]))
            servo_F = 0.42 * servo_F + 0.58 * np.abs(measured[-1] @ h[:3, 1])
            if a.arm_k > 0:
                Fh = 0.42 * Fh + 0.58 * hand_force()
        prev_h, prev_q = h1, q1
        if a.jaw == "servo":
            q1 = servo_q
        actual = e.get_abd_body_transforms(keys[1:]) @ uncal[1:]
        v = vertices()
        if not np.isfinite(v).all():
            print("NOT FINITE at frame", f, flush=True)
            break
        load = np.linalg.norm(measured, axis=-1).mean(0)
        ss = float(np.linalg.norm(contact(bodies[0])))
        frames.append(f); palm.append(actual[0]); jaws.append(actual[1:]); CL.append(v.astype(np.float32))
        FF.append(np.asarray(measured)); SS.append(ss); OFF.append(darm.copy()); FH.append(Fh.copy())
        if a.save_hand_verts and f % 5 == 0:
            allv = e.get_vertices()
            HV.append([allv[bodies[j].vertex_offset:bodies[j].vertex_offset + bodies[j].vertex_count].astype(np.float32) for j in (1, 2, 3)])
            HVF.append(f)
        if a.save_forces and f % 5 == 0 and f >= 3150:
            o_, n_ = cloth.vertex_offset, cloth.vertex_count
            FN.append(e.get_vertex_contact_forces(False, "normal")[o_:o_ + n_].astype(np.float32))
            FT.append(e.get_vertex_contact_forces(False, "friction_lagged")[o_:o_ + n_].astype(np.float32))
            FFR.append(f)
        if len(prop_ids):
            PT.append(e.get_abd_body_transforms(prop_ids))
            if os.environ.get("PROPS_DEBUG"):
                allv = e.get_vertices()
                print("PROPS", f, [(int(j), round(1e3 * float(allv[bodies[j].vertex_offset:bodies[j].vertex_offset + bodies[j].vertex_count][:, 2].min()), 4),
                                    np.round(e.get_pair_contact_force(bodies[0].vertex_offset, bodies[0].vertex_count, bodies[j].vertex_offset, bodies[j].vertex_count) / dt**2, 3).tolist())
                                   for j in prop_ids], flush=True)
        if f % 5 == 0 or f == a.stop:
            n_lay = int(layer.max()) + 1
            zl = [1e3 * v[layer == k, 2].mean() for k in range(n_lay)]
            print("CLOTH", f, "jaw N", load.round(2), "table N", round(ss, 2), "gap mm", round(2e3 * q1 + 45.9, 1),
                  "palm z", round(float(actual[0][2, 3]), 4), "arm offset mm", np.round(1e3 * darm, 1).tolist(),
                  *((["props moved mm", np.round(1e3 * np.linalg.norm(PT[-1][:, :3, 3] - PT0[:, :3, 3], axis=1), 1).tolist()]) if len(prop_ids) else []), "cloth z min/max mm", round(1e3 * float(v[:, 2].min()), 1), round(1e3 * float(v[:, 2].max()), 1),
                  "layer mean z mm", np.round(zl, 1).tolist(), f"{(time.time() - t0) / (len(frames) * ns):.2f} s/step", flush=True)
        if f % 10 == 0 or f == a.stop:
            np.savez_compressed(os.path.join(w, "cloth.pending.npz"), frames=np.array(frames), palm=np.array(palm), jaws=np.array(jaws),
                                cloth=np.array(CL), cloth_F=CF, cloth_layer=layer, contact_N=np.array(FF), table_support_N=np.array(SS),
                                rest=CV, args=np.array(str(vars(a))), substeps=ns, joint_columns=ik.indices,
                                arm_offset=np.array(OFF), hand_force_N=np.array(FH),
                                cloth_fn=np.array(FN), cloth_ft=np.array(FT), force_frames=np.array(FFR, dtype=np.int32),
                                hand_verts_palm=np.array([h[0] for h in HV]), hand_verts_f1=np.array([h[1] for h in HV]),
                                hand_verts_f2=np.array([h[2] for h in HV]), hand_verts_frames=np.array(HVF, dtype=np.int32),
                                prop_T=np.array(PT), prop_T0=PT0, prop_owner=prop_owner, prop_ids=prop_ids,
                                arm_joints=arm_joints_all[np.array(frames) - 3070])
            os.replace(os.path.join(w, "cloth.pending.npz"), os.path.join(w, "cloth.npz"))
    print("done", frames[-1] if frames else None, flush=True)


if __name__ == "__main__":
    main()
