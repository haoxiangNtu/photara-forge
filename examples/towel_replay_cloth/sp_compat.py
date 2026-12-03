"""The adaptations the public stiff-physics 0.8.5.5 wheel needs for the towel scripts (see run_towel.py for the details).

    import sp_compat; sp_compat.apply()

1. Engine.move_kinematic_bodies (missing) -> Engine.teleport_abd_bodies.
   Side effect (work/tests/teleport_freezes_free.py, 2026-12-01): a teleport before every step stops every OTHER free
   rigid body without joints from moving (a box hanging over a table does not fall). Harmless in the towel script,
   whose only free rigid bodies are the joint-driven palm and fingers; with free props the drivers must be placed
   with set_abd_body_transforms instead (work/cloth_towel.py --driver set).
2. The 4x4 body transforms carry the transposed rotation: transposed back on every read and write.
3. The METIS-sorted mesh cache (<package>/data/sorted_mesh/tmp_mesh_<load index>_sorted.16.*) is keyed by load index
   and vertex count only: cleared, so that a mesh with other node positions is not replaced by a cached one.
"""
import os

import numpy as np
import stiff_physics
from stiff_physics import Engine

_done = False


def _flip(m):
    m = np.array(m, dtype=np.float64, copy=True)
    m[..., :3, :3] = np.swapaxes(m[..., :3, :3], -1, -2)
    return m


def clear_mesh_cache():
    cache = os.path.join(os.path.dirname(stiff_physics.__file__), "data", "sorted_mesh")
    if os.path.isdir(cache):
        for name in os.listdir(cache):
            if name.startswith("tmp_mesh_") and "_sorted." in name:
                os.remove(os.path.join(cache, name))


def apply(verbose=True):
    global _done
    clear_mesh_cache()
    if _done:
        return
    _done = True
    if os.environ.get("TOWEL_RAW_CONVENTION") != "1":
        get_T, get_V = Engine.get_abd_body_transforms, Engine.get_abd_body_velocities
        tele, set_T, set_V = Engine.teleport_abd_bodies, Engine.set_abd_body_transforms, Engine.set_abd_body_velocities
        Engine.get_abd_body_transforms = lambda self, ids: _flip(get_T(self, ids))
        Engine.get_abd_body_velocities = lambda self, ids: _flip(get_V(self, ids))
        Engine.teleport_abd_bodies = lambda self, ids, T: tele(self, ids, _flip(T))
        Engine.set_abd_body_transforms = lambda self, ids, T: set_T(self, ids, _flip(T))
        Engine.set_abd_body_velocities = lambda self, ids, V: set_V(self, ids, _flip(V))
        if verbose:
            print("[sp_compat] public wheel: the rotation block of body transforms is transposed on read and write", flush=True)
    if not hasattr(Engine, "move_kinematic_bodies"):
        Engine.move_kinematic_bodies = lambda self, ids, T: self.teleport_abd_bodies(ids, T)
        if verbose:
            print("[sp_compat] Engine.move_kinematic_bodies is missing in this wheel: mapped to teleport_abd_bodies", flush=True)
