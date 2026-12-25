"""One solver checkout's results and speed: run it for main and for the branch, then compare the lines.

usage: python compare_solvers.py CHECKOUT DEVICE CASE...
Prints per case a SHA-256 over positions, velocities, ids and densities of the live particles at every tenth
step, then the median time of one substep. No Blender needed.
"""
import hashlib
import json
import statistics
import sys
import time

sys.path.insert(0, sys.argv[1])
import numpy as np
import warp as wp

from tests.scene_fixtures import box_mesh
from tests.test_scene_seam_cpu import plane, rot_z
from warp_sph_realtime.scene.description import ColliderMotion, EmitterData, SceneDescription
from warp_sph_realtime.sim.sim_core import RealtimeWCSPHSolver

GRAVITY = (0.0, 0.0, -9.81)
LO, HI = (-1.0, -0.5, 0.0), (1.0, 0.5, 1.2)
DAM = box_mesh((-0.95, -0.45, 0.01), (0.0, 0.45, 0.95), "dam")
PIVOT = (0.11, 0.0, 0.15)
PILLAR = box_mesh((0.02, -0.1, 0.0), (0.2, 0.1, 0.3), "pillar")


def spinning(frame):
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rot_z(0.4 * (frame - 1.0)), PIVOT
    return pose


tank = SceneDescription(LO, HI, GRAVITY, (DAM,), (PILLAR,))
moving = SceneDescription(LO, HI, GRAVITY, (DAM,), (PILLAR,),
                          collider_motion=(ColliderMotion(0, "pillar", np.eye(3), PIVOT),))
tap = EmitterData(plane((-0.3, -0.3), (0.3, 0.3), 1.0), speed=2.0, rate=0.0)
pour = SceneDescription(LO, HI, GRAVITY, (box_mesh((-0.95, -0.45, 0.01), (0.95, 0.45, 0.2), "pool"),), (PILLAR,),
                        emitters=(tap,), particle_budget=200_000)
CASES = {  # scene, spacing, steps compared, steps timed
    "small": (moving, 0.05, 30, 3),
    "moving-100k": (moving, 0.02, 400, 0),
    "emitter": (pour, 0.02, 600, 0),
    "tank-1M": (tank, 0.0093, 200, 40),
    "tank-2M": (tank, 0.0074, 100, 30),
    "tank-4M": (tank, 0.00577, 60, 30),
}

device = sys.argv[2]
for name in sys.argv[3:]:
    scene, spacing, steps, timed = CASES[name]
    solver = RealtimeWCSPHSolver.from_scene(scene, spacing, max_particles=5_000_000, device=device)
    out = wp.zeros(solver.num_particles, dtype=wp.vec3, device=device)

    def step(solver=solver, out=out):
        for frame in solver.collider_frames_needed():
            solver.set_collider_keyframe(frame, [spinning(frame)])
        solver.step(out)

    digest, first = hashlib.sha256(), solver.active_count
    for i in range(steps):
        step()
        if i % 10 == 9:
            for array in (out, solver.vel, solver.pid, solver.density_sorted):
                digest.update(array.numpy()[:solver.active_count].tobytes())
    speed = float(np.linalg.norm(solver.vel.numpy()[:solver.active_count], axis=1).max())
    times = []
    for _ in range(timed):
        wp.synchronize()
        start = time.perf_counter()
        step()
        wp.synchronize()
        times.append((time.perf_counter() - start) * 1e3 / solver.substeps)
    print(json.dumps({
        "case": name, "particles": solver.active_count, "particles_at_start": first, "steps": steps,
        "sha256": digest.hexdigest(), "max_speed": round(speed, 3),
        "substep_ms": round(statistics.median(times), 3) if times else None}), flush=True)
