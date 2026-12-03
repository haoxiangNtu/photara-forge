"""Static geometry of the handoff scene for drawing (venv_render): props, robot link meshes, room, towel skinning.

    python scene_assets.py SCENE.usdc OUT.npz

Everything is expressed in the table frame (/World/TableFrame at frame 3070: origin at a table corner, z up, the top
at z = 0). Per mesh: vertices, triangles and one colour (the bound material's diffuse colour, else displayColor).
"""
import sys

import numpy as np
from pxr import Usd, UsdGeom, UsdShade

FRAME = 3070


def tri(mesh):
    P = np.asarray(mesh.GetPointsAttr().Get(), np.float64)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), np.int64)
    idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), np.int64)
    if (counts == 3).all():
        return P, idx.reshape(-1, 3)
    out, k = [], 0
    for c in counts:
        out += [(idx[k], idx[k + i], idx[k + i + 1]) for i in range(1, c - 1)]
        k += c
    return P, np.asarray(out, np.int64)


def colour(prim):
    mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if mat:
        for sh in Usd.PrimRange(mat.GetPrim()):
            if sh.IsA(UsdShade.Shader):
                inp = UsdShade.Shader(sh).GetInput("diffuseColor")
                if inp and inp.Get() is not None and not inp.HasConnectedSource():
                    return np.asarray(inp.Get(), np.float64)
    dc = UsdGeom.Gprim(prim).GetDisplayColorAttr().Get()
    if dc:
        return np.asarray(dc[0], np.float64)
    return np.array([0.6, 0.6, 0.6])


def main():
    st = Usd.Stage.Open(sys.argv[1])
    cache = UsdGeom.XformCache(FRAME)
    T = np.array(cache.GetLocalToWorldTransform(st.GetPrimAtPath("/World/TableFrame"))).T
    Ti = np.linalg.inv(T)
    out = {"T_world_table": T}

    def group(root, to_local, key, skip=()):
        """All meshes under root, merged per colour, in the frame to_local @ world."""
        n = 0
        for child in Usd.PrimRange(root):
            if not child.IsA(UsdGeom.Mesh) or child.GetDisplayName() in skip:
                continue
            if UsdGeom.Imageable(child).ComputeVisibility(FRAME) == "invisible":
                continue
            P, F = tri(UsdGeom.Mesh(child))
            if len(F) == 0:
                continue
            M = to_local @ np.array(cache.GetLocalToWorldTransform(child)).T
            out[f"{key}/{n}/V"] = (P @ M[:3, :3].T + M[:3, 3]).astype(np.float32)
            out[f"{key}/{n}/F"] = F.astype(np.int32)
            out[f"{key}/{n}/C"] = colour(child).astype(np.float32)
            n += 1
        out[f"{key}/n"] = n
        return n

    names = []
    for prim in st.GetPrimAtPath("/World/Objects").GetChildren():
        k = group(prim, Ti, f"prop/{prim.GetName()}", skip=("Optional_Removable_Label",))
        names.append(prim.GetName())
        print("prop", prim.GetName(), "meshes", k, "faces", sum(len(out[f'prop/{prim.GetName()}/{i}/F']) for i in range(k)))
    out["props"] = np.array(names)
    links = []
    for prim in st.GetPrimAtPath("/World/Robot").GetChildren():
        to_link = np.linalg.inv(np.array(cache.GetLocalToWorldTransform(prim)).T)
        k = group(prim, to_link, f"link/{prim.GetName()}")
        links.append(prim.GetName())
        out[f"linkpose/{prim.GetName()}"] = Ti @ np.array(cache.GetLocalToWorldTransform(prim)).T
        if k:
            print("link", prim.GetName(), "meshes", k, "faces", sum(len(out[f'link/{prim.GetName()}/{i}/F']) for i in range(k)))
    out["links"] = np.array(links)
    k = group(st.GetPrimAtPath("/World/Environment"), Ti, "env")
    print("environment meshes", k, "faces", sum(len(out[f'env/{i}/F']) for i in range(k)))
    # the towel: render surface bound to the 448 handoff FEM nodes
    surf = UsdGeom.Mesh.Get(st, "/World/TableFrame/Towel/Surface")
    out["towel/F"] = np.asarray(surf.GetFaceVertexIndicesAttr().Get(), np.int32).reshape(-1, 3)
    out["towel/idx"] = np.asarray(surf.GetPrim().GetAttribute("sim:femVertexIndices").Get(), np.int32)
    out["towel/w"] = np.asarray(surf.GetPrim().GetAttribute("sim:femWeights").Get(), np.float32)
    out["towel/C"] = np.asarray(UsdGeom.Gprim(surf.GetPrim()).GetDisplayColorAttr().Get()[0], np.float32)
    fem = UsdGeom.TetMesh.Get(st, "/World/TableFrame/Towel/FEM")
    out["towel/fem_points_3070"] = np.asarray(fem.GetPointsAttr().Get(), np.float64)
    out["towel/fem_rest"] = np.asarray(fem.GetPrim().GetAttribute("sim:stressFreePoints").Get(), np.float64)
    out["towel/fem_tets"] = np.asarray(fem.GetTetVertexIndicesAttr().Get(), np.int32)
    water = st.GetPrimAtPath("/World/Water")
    pts = np.asarray(water.GetAttribute("points").Get(FRAME), np.float64)
    out["water/points_3070"] = (pts - T[:3, 3]) @ T[:3, :3]
    out["water/spilled"] = np.asarray(water.GetAttribute("sim:spilledParticleIds").Get(), np.int32)
    out["water/radius"] = float(water.GetAttribute("sim:radiusM").Get())
    ph = water.GetAttribute("sim:phase").Get(FRAME)
    out["water/phase_3070"] = np.asarray(ph, np.int32) if ph is not None else np.zeros(len(pts), np.int32)
    np.savez_compressed(sys.argv[2], **out)
    print("wrote", sys.argv[2], "towel surface", out["towel/idx"].shape, out["towel/F"].shape, "water", pts.shape,
          "phases", np.unique(out["water/phase_3070"], return_counts=True))


if __name__ == "__main__":
    main()
