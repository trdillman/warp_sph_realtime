"""Fixed against adaptive time step on the same scenes, without Blender.

usage: python compare_steps.py CHECKOUT DEVICE CASE...    (writes one JSON line per case and mode)
Every run covers the same simulated time. Wall time counts solver work only, not the sampling.
"""
import json
import math
import sys
import time

sys.path.insert(0, sys.argv[1])
import numpy as np
import warp as wp

from tests.scene_fixtures import box_mesh
from tests.test_scene_seam_cpu import rot_z
from warp_sph_realtime.scene.description import ColliderMotion, SceneDescription
from warp_sph_realtime.sim.sim_core import RealtimeWCSPHSolver

GRAVITY = (0.0, 0.0, -9.81)
LO, HI = (-1.0, -0.5, 0.0), (1.0, 0.5, 1.2)
PILLAR = box_mesh((0.02, -0.1, 0.0), (0.2, 0.1, 0.3), "pillar")
PIVOT = (0.4, 0.0, 0.15)
tank = SceneDescription(LO, HI, GRAVITY, (box_mesh((-0.95, -0.45, 0.01), (0.0, 0.45, 0.95), "dam"),), (PILLAR,))
drop = SceneDescription((-1, -1, 0), (1, 1, 4), GRAVITY, (box_mesh((-0.46, -0.46, 0.3), (0.46, 0.46, 1.24), "block"),),
                        (box_mesh((0.02, -0.2, 0.0), (0.4, 0.2, 0.25), "pillar"),))
paddle = SceneDescription(LO, HI, GRAVITY, (box_mesh((-0.95, -0.45, 0.01), (0.95, 0.45, 0.3), "pool"),),
                          (box_mesh((0.35, -0.35, 0.05), (0.45, 0.35, 0.4), "paddle"),),
                          collider_motion=(ColliderMotion(0, "paddle", np.eye(3), PIVOT),))
FALL = (0.0, 0.0, -10.0)  # the drop starts at 10 m/s, an impact at 0.4 of the sound speed
CASES = {  # scene, spacing, start velocity, simulated seconds
    "tank-small": (tank, 0.05, None, 1.0),
    "drop-small": (drop, 0.05, FALL, 0.4),
    "tank-1M": (tank, 0.0093, None, 1.5),
    "tank-4M": (tank, 0.00577, None, 0.8),
    "drop-1M": (drop, 0.0093, FALL, 0.4),
    "paddle-100k": (paddle, 0.0172, None, 1.5),
}
MODES = {"fixed": (0.4, False), "adaptive": (0.4, True), "fixed-0.7": (0.7, False)}


def finite_record(value):
    """Preserve failed measurements in strict JSON instead of emitting NaN/Infinity."""
    if isinstance(value, dict):
        return {key: finite_record(part) for key, part in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_record(part) for part in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def turning(frame):
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = rot_z(0.5 * (frame - 1.0)), PIVOT  # 12 rad/s
    return pose


def state(solver):
    n = solver.active_count
    pos, vel = solver.pos_sim.numpy()[:n], solver.vel.numpy()[:n]
    speed = np.linalg.norm(vel, axis=1)
    density = solver.density_sorted.numpy()[:n] / solver.rest_density
    return {"t": round(solver.sim_time, 4), "fastest": round(float(speed.max()), 2),
            "rms_speed": round(float(np.sqrt((speed.astype(np.float64) ** 2).mean())), 4),
            "mean_height": round(float(pos[:, 2].mean(dtype=np.float64)), 4),
            "front_x": round(float(np.percentile(pos[:, 0], 99)), 4),
            "density_median": round(float(np.median(density)), 4),
            "density_p999": round(float(np.percentile(density, 99.9)), 4)}


device = sys.argv[2]
for name in sys.argv[3:]:
    scene, spacing, start, seconds = CASES[name]
    for mode, (cfl, adaptive) in MODES.items():
        if mode == "fixed-0.7" and not name.startswith("drop"):
            continue  # shown once: the same longest step without following the speed
        solver = RealtimeWCSPHSolver.from_scene(scene, spacing, cfl_factor=cfl, adaptive_step=adaptive,
                                                max_particles=5_000_000, device=device)
        if start:
            solver.vel.fill_(wp.vec3(*start))
        out = wp.zeros(solver.num_particles, dtype=wp.vec3, device=device)
        samples, sizes, work, calls = [], [], 0.0, 0
        for k in range(1, 9):
            until = seconds * k / 8
            begin = time.perf_counter()
            while solver.sim_time < until:
                sizes.append(solver.dt)
                for frame in solver.collider_frames_needed():
                    solver.set_collider_keyframe(frame, [turning(frame)])
                solver.step(out)
                calls += 1
            wp.synchronize_device(device)
            work += time.perf_counter() - begin
            samples.append(state(solver))
            if not math.isfinite(samples[-1]["fastest"]) or samples[-1]["fastest"] > 1000:
                break  # blown up
        follower = solver.follower
        print(json.dumps(finite_record({
            "case": name, "mode": mode, "particles": solver.num_particles, "warp": wp.config.version,
            "substeps": calls * solver.substeps, "seconds": round(work, 3), "fixed_dt_ms": round(solver.fixed_dt * 1e3, 5),
            "dt_ms_min_median_max": [round(float(f(sizes)) * 1e3, 5) for f in (min, np.median, max)],
            "graphs": len(follower.graphs) if follower else 1, "samples": samples,
            "blown_up": not math.isfinite(samples[-1]["fastest"]) or samples[-1]["fastest"] > 1000}),
            allow_nan=False), flush=True)
        del solver
