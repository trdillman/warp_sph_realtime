"""The time step that follows the fluid's speed (sim/time_step.py), on the CPU device."""
import math

import numpy as np
import pytest
import warp as wp

from tests.scene_fixtures import box_mesh
from tests.test_scene_seam_cpu import plane, rot_z
from warp_sph_realtime.scene.description import ColliderMotion, EmitterData, SceneDescription
from warp_sph_realtime.sim.sim_core import VISCOSITY_RELAXATION_LIMIT, RealtimeWCSPHSolver
from warp_sph_realtime.sim.time_step import GAIN, SMALLEST, step_size

SPACING = 0.1
SOUND = (7.0 * 90000.0 / 1000.0) ** 0.5


def solver_for(lo=(-0.8, -0.8, 0.01), hi=(0.8, 0.8, 0.8), colliders=(), **options):
    desc = SceneDescription((-1, -1, 0), (1, 1, 2), (0, 0, -9.81), (box_mesh(lo, hi, "water"),), colliders, **options)
    return RealtimeWCSPHSolver.from_scene(desc, SPACING, adaptive_step=True, device="cpu")


def run(solver, calls):
    out = wp.zeros(solver.num_particles, dtype=wp.vec3, device="cpu")
    steps = []
    for _ in range(calls):
        steps.append(solver.dt)
        solver.step(out)
    return steps


def test_sizes_shrink_with_speed_and_never_exceed_the_bound():
    assert step_size(1.0, SOUND, 0.0) == 1.0
    sizes = [step_size(1.0, SOUND, v) for v in np.linspace(0.0, 60.0, 200)]
    assert all(a >= b for a, b in zip(sizes, sizes[1:], strict=False))
    for v in (0.5, 3.0, 12.0, 40.0):
        exact = SOUND / (SOUND + v)
        assert exact / 2 ** (1 / 8) < step_size(1.0, SOUND, v) <= exact * (1 + 1e-6)
    smallest = 2.0 ** (-SMALLEST / 8)
    assert step_size(1.0, SOUND, math.inf) == step_size(1.0, SOUND, math.nan) == smallest
    assert step_size(1.0, SOUND, 1e30) == smallest


def test_calm_fluid_takes_longer_steps_than_the_fixed_one():
    solver = solver_for()
    steps = run(solver, 6)
    assert steps[:2] == [solver.fixed_dt] * 2  # nothing measured yet
    assert steps[-1] == pytest.approx(GAIN * solver.fixed_dt * 2 ** (-1 / 8))
    assert solver.sim_time == pytest.approx(solver.substeps * sum(steps))


def test_fast_fluid_takes_shorter_steps_than_the_fixed_one():
    solver = solver_for()
    solver.vel.fill_(wp.vec3(0.0, 0.0, -30.0))
    steps = run(solver, 3)
    assert steps[2] < 0.9 * solver.fixed_dt


def test_the_same_run_takes_the_same_steps():
    a, b = solver_for(), solver_for()
    assert run(a, 40) == run(b, 40)
    assert a.pos_sim.numpy().tobytes() == b.pos_sim.numpy().tobytes()


def test_a_hard_impact_that_breaks_a_long_fixed_step_stays_calm():
    """A block falling at 10 m/s onto the floor. No outward jet may outrun what the fixed 0.4 step gives."""
    def fastest(adaptive, cfl):
        desc = SceneDescription((-1, -1, 0), (1, 1, 4), (0, 0, -9.81), (box_mesh((-.5, -.5, .2), (.5, .5, 1.2), "b"),), ())
        solver = RealtimeWCSPHSolver.from_scene(desc, SPACING, cfl_factor=cfl, adaptive_step=adaptive, device="cpu")
        solver.vel.fill_(wp.vec3(0.0, 0.0, -10.0))
        out, peak = wp.zeros(solver.num_particles, dtype=wp.vec3, device="cpu"), 0.0
        while solver.sim_time < 0.25:
            solver.step(out)
            peak = max(peak, float(np.linalg.norm(solver.vel.numpy(), axis=1).max()))
        return peak

    today = fastest(False, 0.4)
    assert fastest(True, 0.4) < 1.5 * today
    assert fastest(False, 0.7) > 3.0 * today  # the same longest step, but kept through the impact


def test_a_thick_fluid_keeps_its_viscosity():
    solver = solver_for()
    solver.viscosity = VISCOSITY_RELAXATION_LIMIT * solver.mass / (1.1 * solver.fixed_dt)  # binds just above fixed
    run(solver, 5)
    assert solver.fixed_dt < solver.dt <= 1.1 * solver.fixed_dt * (1 + 1e-6)
    assert not solver.viscosity_limited


def test_fast_colliders_and_nozzles_count():
    paddle = box_mesh((-0.1, -0.5, 1.2), (0.1, 0.5, 1.6), "paddle")
    calm = solver_for(colliders=(paddle,))
    moving = solver_for(colliders=(paddle,), collider_motion=(ColliderMotion(0, "paddle", np.eye(3), (0., 0., 1.4)),))

    def spin(frame):
        pose = np.eye(4)
        pose[:3, :3], pose[:3, 3] = rot_z(1.2 * (frame - 1.0)), (0.0, 0.0, 1.4)
        return pose

    out = wp.zeros(moving.num_particles, dtype=wp.vec3, device="cpu")
    for _ in range(4):
        for frame in moving.collider_frames_needed():
            moving.set_collider_keyframe(frame, [spin(frame)])
        moving.step(out)
    run(calm, 4)
    assert moving.dt < calm.dt

    nozzle = EmitterData(plane((-0.3, -0.3), (0.3, 0.3), 1.5), speed=20.0, rate=0.0)
    hose = solver_for(emitters=(nozzle,), particle_budget=5000)
    steps = run(hose, 3)
    assert steps[2] < step_size(GAIN * hose.fixed_dt, SOUND, 19.0)


@pytest.mark.parametrize("height, near", [(0.116, True), (0.5, False)])
def test_a_nozzle_close_to_a_wall_never_starts_particles_in_its_boundary_layer(height, near):
    nozzle = EmitterData(plane((-0.3, -0.3), (0.3, 0.3), height), velocity_mode="VECTOR", vector=(0.0, 0.0, -5.0))
    solver = solver_for(lo=(-0.9, -0.9, 1.0), hi=(-0.7, -0.7, 1.2), emitters=(nozzle,), particle_budget=5000)
    assert solver.nozzle_vel.numpy()[0][2] < 0.0 and (solver.emitter_max_dt == solver.fixed_dt) == near
    steps = run(solver, 12)
    travel = 5.0 * max(steps)
    assert height - travel >= SPACING - 1e-6
    assert (max(steps) == solver.fixed_dt) == near
    solver.emission_exhausted = True  # nothing starts any more: free to take longer steps
    assert max(run(solver, 4)) > solver.fixed_dt


def test_a_call_never_covers_more_than_the_frame():
    solver = solver_for()
    run(solver, 4)
    longest = 1.2 * solver.fixed_dt * solver.substeps
    solver.limit_adaptive_call(longest)
    assert solver.fixed_dt < solver.dt < longest / solver.substeps
    run(solver, 3)
    assert solver.dt * solver.substeps < longest
    solver.limit_adaptive_call(0.5 * solver.fixed_dt)
    assert solver.dt == solver.fixed_dt


def test_switching_off_returns_to_the_fixed_step():
    solver = solver_for()
    run(solver, 5)
    fixed = solver.fixed_dt
    assert solver.dt > fixed
    solver.set_adaptive_step(False)
    assert solver.dt == solver.fixed_dt == fixed and not solver.adaptive_step
    assert run(solver, 4) == [fixed] * 4


def test_changed_physics_starts_from_the_new_fixed_step():
    solver = solver_for()
    run(solver, 5)
    before = solver.fixed_dt
    solver.stiffness *= 4.0
    solver.update_time_step()
    assert solver.adaptive_step and solver.dt == solver.fixed_dt == pytest.approx(0.5 * before)


@pytest.mark.parametrize("lent", [False, True])
@pytest.mark.parametrize("use_graph", [False, True])
def test_adaptive_emission_keeps_fixed_clearance_and_authored_nozzles(lent, use_graph):
    import os

    device = "cuda:0" if os.environ.get("WARPSPH_TEST_CUDA") == "1" else "cpu"
    nozzle = EmitterData(plane((-0.3, -0.3), (0.3, 0.3), 0.116),
                         velocity_mode="VECTOR", vector=(0.0, 0.0, -5.0))
    desc = SceneDescription((-1, -1, 0), (1, 1, 2), (0, 0, -9.81), (), (),
                            emitters=(nozzle,), particle_budget=2000)
    solver = RealtimeWCSPHSolver.from_scene(desc, SPACING, adaptive_step=True, device=device)
    nozzles = solver.nozzle_pos.numpy().copy()
    out = wp.zeros(solver.num_particles, dtype=wp.vec3, device=device)
    buffers = [wp.zeros(solver.num_particles, dtype=wp.vec3, device=device) for _ in range(2)]
    if lent:
        solver.lend_positions(buffers)
    births = []
    emit = solver._emit

    def observe_birth():
        before = solver._next_id
        emit()
        ids = solver.pid.numpy()[:solver.active_count]
        positions = solver.pos_sim.numpy()[:solver.active_count]
        new = positions[ids >= before]
        if len(new):
            births.append(new.copy())
            assert np.isfinite(new).all()
            assert new[:, 2].min() >= SPACING - 1e-6

    solver._emit = observe_birth
    for call in range(30):
        solver.step(buffers[call % 2] if lent else out, use_graph=use_graph)
        assert solver.dt <= solver.fixed_dt * (1 + 1e-6)
    assert sum(map(len, births)) > 100
    np.testing.assert_array_equal(solver.nozzle_pos.numpy(), nozzles)


@pytest.mark.parametrize("near_collider", [False, True])
def test_adaptive_emitter_clearance_uses_world_space_for_moving_meshes(near_collider):
    import os

    device = "cuda:0" if os.environ.get("WARPSPH_TEST_CUDA") == "1" else "cpu"
    x = 10.0 if near_collider else 0.0
    nozzle = EmitterData(plane((x - 0.1, -0.1), (x + 0.1, 0.1), 0.416),
                         velocity_mode="VECTOR", vector=(0.0, 0.0, -5.0))
    collider = box_mesh((9.7, -0.3, -0.3), (10.3, 0.3, 0.3), "translated")
    motion = ColliderMotion(0, "translated", np.eye(3), (10.0, 0.0, 0.0))
    desc = SceneDescription((-20, -20, -10), (20, 20, 10), (0, 0, 0), (), (collider,),
                            emitters=(nozzle,), particle_budget=1000, collider_motion=(motion,))
    solver = RealtimeWCSPHSolver.from_scene(desc, SPACING, adaptive_step=True, device=device)
    assert solver.nozzle_pos.shape[0] > 0
    if near_collider:
        assert solver.emitter_max_dt == solver.fixed_dt
    else:
        assert math.isinf(solver.emitter_max_dt)
