"""The scene solver's own cell arrays against wp.HashGrid: same order, same density, same forces.

The reference is the raw solver's neighbour loop (particle_density / particle_forces on a HashGrid), which the
scene kernels used before. On the CPU the results must match bit for bit.
"""

import numpy as np
import pytest
import warp as wp

from tests.scene_fixtures import box_mesh
from warp_sph_realtime.cache.solver_replay import SolverReplay
from warp_sph_realtime.scene.description import SceneDescription
from warp_sph_realtime.sim.sim_core import (
    RealtimeWCSPHSolver,
    k_reorder_soa_id,
    particle_density,
    particle_forces,
    wrap_cell,
)

DEVICES = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else [])
SPACING = 0.05
WRAP = 128 * 2.0 * SPACING  # the grid repeats after this distance


@wp.kernel(enable_backward=False)
def k_reference(grid: wp.uint64, pos: wp.array[wp.vec3], vel: wp.array[wp.vec3], mass: float, h: float, rest: float,
                stiffness: float, viscosity: float, rho: wp.array[float], force: wp.array[wp.vec3]):
    tid = int(wp.tid())
    rho[tid] = wp.max(particle_density(grid, pos, pos[tid], mass, h), rest)


@wp.kernel(enable_backward=False)
def k_reference_forces(grid: wp.uint64, pos: wp.array[wp.vec3], vel: wp.array[wp.vec3], mass: float, h: float,
                       rest: float, stiffness: float, viscosity: float, rho: wp.array[float],
                       force: wp.array[wp.vec3]):
    tid = int(wp.tid())
    f_pressure, f_visc = particle_forces(grid, pos, vel, rho, mass, h, rest, stiffness, viscosity, 0, tid)
    force[tid] = f_pressure + f_visc


def make_solver(device, points, pool=None):
    """A scene solver holding `points` (moving at random), in a domain far too large for its walls to matter."""
    pool = pool or len(points)
    solver = RealtimeWCSPHSolver(num_particles=pool, h=2 * SPACING, substeps=1, enable_obstacles=0, device=device)
    solver.set_particle_spacing(SPACING)
    solver.set_scene(SceneDescription((-50.0,) * 3, (50.0,) * 3, (0.0, 0.0, 0.0),
                                      (box_mesh((-1, -1, -1), (1, 1, 1), "fluid"),), ()), active_count=len(points))
    positions = np.full((pool, 3), 1.0e6, dtype=np.float32)
    positions[:len(points)] = points
    solver.pos_sim.assign(positions)
    solver.vel.assign(np.random.default_rng(1).normal(0.0, 2.0, (pool, 3)).astype(np.float32))
    solver.rebuild_cuda_graph()
    return solver


def cloud(centre, count=1500, size=0.5):
    return np.random.default_rng(0).uniform(-size / 2, size / 2, (count, 3)).astype(np.float32) + np.float32(centre)


CLOUDS = {
    "inside the grid": cloud((1.0, 1.0, 1.0)),
    "across the grid edge at 0": cloud((0.0, 0.0, 0.0)),
    "across the repeat distance": cloud((WRAP, -WRAP, WRAP)),
    # 0 and WRAP share cells: the distance check, not the cell, must keep them apart.
    "two clouds in the same cells": np.concatenate([cloud((0.3, 0.3, 0.3)), cloud((0.3 + WRAP, 0.3, 0.3))]),
    "sparse, mostly empty cells": cloud((0.0, 0.0, 0.0), count=900, size=2.5),
    "one particle": cloud((0.2, 0.2, 0.2), count=1),
}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("spare", [0, 50])
@pytest.mark.parametrize("name", CLOUDS)
def test_same_neighbours_as_the_hash_grid(device, name, spare):
    points = CLOUDS[name]
    n = len(points)
    solver = make_solver(device, points, n + spare)

    # Reference: hash, reorder, hash again, then the raw neighbour loop.
    def zeros(dtype):
        return wp.zeros(n, dtype=dtype, device=device)

    pos, vel, pid, rho, force = zeros(wp.vec3), zeros(wp.vec3), zeros(wp.int32), zeros(float), zeros(wp.vec3)
    grid = wp.HashGrid(128, 128, 128, device=device)
    grid.build(points=solver.pos_sim[:n], radius=solver.h)
    wp.launch(k_reorder_soa_id, dim=n, inputs=[grid.id, solver.pos_sim, solver.vel, solver.pid, pos, vel, pid],
              device=device)
    grid.build(points=pos, radius=solver.h)
    inputs = [grid.id, pos, vel, solver.mass, solver.h, solver.rest_density, solver.stiffness,
              solver.effective_viscosity, rho, force]
    wp.launch(k_reference, dim=n, inputs=inputs, device=device)
    wp.launch(k_reference_forces, dim=n, inputs=inputs, device=device)
    acceleration = force.numpy() / np.float32(solver.mass)
    expected_velocity = vel.numpy() + acceleration * np.float32(solver.dt)

    solver.step(wp.zeros(solver.num_particles, dtype=wp.vec3, device=device))

    np.testing.assert_array_equal(solver.pid.numpy()[:n], pid.numpy())
    np.testing.assert_array_equal(solver.pos_sorted.numpy()[:n], pos.numpy())
    if device == "cpu":
        np.testing.assert_array_equal(solver.density_sorted.numpy()[:n], rho.numpy())
    else:  # a GPU compiler may round the two kernels differently
        np.testing.assert_allclose(solver.density_sorted.numpy()[:n], rho.numpy(), rtol=1e-5)
    if n >= 1000:
        assert rho.numpy().max() > solver.rest_density  # the cloud does have neighbours to find
    np.testing.assert_allclose(solver.vel.numpy()[:n], expected_velocity, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_speeds_match_the_positions_they_are_shown_with(device):
    solver = make_solver(device, CLOUDS["inside the grid"], 1600)
    solver.step(wp.zeros(solver.num_particles, dtype=wp.vec3, device=device))
    speeds = wp.zeros(solver.num_particles, dtype=float, device=device)
    solver.copy_speeds(speeds)
    np.testing.assert_allclose(speeds.numpy(), np.linalg.norm(solver.vel.numpy(), axis=1), rtol=1e-6)


@wp.kernel(enable_backward=False)
def k_wrap(cells: wp.array[int], out: wp.array[int]):
    out[wp.tid()] = wrap_cell(cells[wp.tid()])


@pytest.mark.parametrize("device", DEVICES)
def test_neighbouring_cells_stay_apart_at_any_distance(device):
    # wp.HashGrid puts every cell below -2^20 into cell 0, which counts a neighbour there several times.
    cells = np.concatenate([np.arange(c - 200, c + 200) for c in (0, -(1 << 20), -(1 << 24), 1 << 24)]).astype(np.int32)
    out = wp.zeros(len(cells), dtype=int, device=device)
    wp.launch(k_wrap, dim=len(cells), inputs=[wp.array(cells, dtype=int, device=device), out], device=device)
    np.testing.assert_array_equal(out.numpy(), cells % 128)


@pytest.mark.parametrize("device", DEVICES)
def test_cells_of_a_previous_step_are_forgotten(device):
    """A cell the particles have left must not keep its old range."""
    solver = make_solver(device, CLOUDS["inside the grid"])
    out = wp.zeros(solver.num_particles, dtype=wp.vec3, device=device)
    solver.step(out)
    solver.pos_sim.assign(CLOUDS["inside the grid"] + np.float32((3.0, 0.0, 0.0)))
    solver.step(out)
    n = solver.num_particles
    lengths = solver.cell_end.numpy() - solver.cell_start.numpy()
    assert lengths.min() == 0 and lengths.sum() == n
    cells = solver.cell_sorted.numpy()[:n]
    assert np.all(np.diff(cells) >= 0)
    np.testing.assert_array_equal(np.flatnonzero(lengths), np.unique(cells))


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA required")
def test_an_isolated_replay_copies_the_cell_arrays():
    solver = make_solver("cuda:0", CLOUDS["inside the grid"], 1600)
    out = wp.zeros(solver.num_particles, dtype=wp.vec3, device="cuda:0")
    solver.step(out)
    replay = SolverReplay.clone_current(wp, solver, expected_type=RealtimeWCSPHSolver, max_clone_bytes=1 << 30)
    try:
        assert replay.solver.cell_start.ptr != solver.cell_start.ptr
        replay.advance_steps(5, max_steps=5)
        replay.synchronize()
        copied = replay.solver.pos_sim.numpy()
    finally:
        replay.close()
    for _ in range(5):
        solver.step(out)
    np.testing.assert_allclose(copied, solver.pos_sim.numpy(), rtol=1e-5, atol=1e-5)
