"""Direct draw lends the solver the on-screen buffers: same results, and a shown buffer is never written."""
import dataclasses

import numpy as np
import pytest
import warp as wp
from test_emitter_ids import emitter_scene

from tests.scene_fixtures import box_mesh
from warp_sph_realtime.scene.description import SceneDescription
from warp_sph_realtime.sim.sim_core import RealtimeWCSPHSolver

DEVICE = "cpu"


def _raw():
    s = RealtimeWCSPHSolver(num_particles=4096, h=0.08, substeps=2, device=DEVICE)
    g = np.stack(np.meshgrid(*[np.arange(16) * 0.04] * 3, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
    s.pos_sim.assign(g + np.array([-0.5, -0.5, 0.05], np.float32))
    s.rebuild_cuda_graph()
    return s


def _dam():
    return SceneDescription((-0.5, -0.5, 0), (0.5, 0.5, 1.2), (0, 0, -9.81),
                            (box_mesh((-0.45, -0.45, 0), (0, 0.45, 0.6), "dam"),),
                            (box_mesh((0.1, -0.1, 0), (0.3, 0.1, 0.3), "pillar"),))


CASES = {
    "raw": _raw,
    "scene": lambda: RealtimeWCSPHSolver.from_scene(_dam(), 0.04, device=DEVICE),
    "unit_scale": lambda: RealtimeWCSPHSolver.from_scene(
        dataclasses.replace(_dam(), unit_scale=0.01), 0.04, substeps=3, device=DEVICE),
    "emitter": lambda: RealtimeWCSPHSolver.from_scene(emitter_scene(), 0.04, device=DEVICE),
}


class Display:
    """Two buffers and a screen: like the SDK, never offers the shown buffer for writing."""

    def __init__(self, solver):
        n = solver.num_particles
        self.buffers = [wp.zeros(n, dtype=wp.vec3, device=DEVICE) for _ in range(2)]
        solver.lend_positions(self.buffers)
        for b in self.buffers:
            wp.copy(b, solver.pos_sim)
        solver.show_in(self.buffers[0])
        self.newest, self.shown, self.seen = 0, None, None

    def draw(self):
        self.shown, self.seen = self.newest, self.buffers[self.newest].numpy().copy()

    def target(self):
        return 1 - self.newest if self.shown != 1 - self.newest else self.newest

    def step(self, solver, check=True):
        i = self.target()
        assert i != self.shown
        solver.step(self.buffers[i])
        self.newest = i
        if check and self.shown is not None:
            assert np.array_equal(self.buffers[self.shown].numpy(), self.seen), "the shown buffer changed"
        return self.buffers[i]


def _state(solver, positions):
    n = solver.active_count
    x = positions.numpy()[:n]
    return x, solver.vel.numpy()[:n], solver.pid.numpy()[:n], n, solver.sim_time


def _assert_same(expected, actual):
    for a, b in zip(expected, actual, strict=True):
        assert np.array_equal(a, b)


@pytest.mark.parametrize("case", CASES)
def test_lent_run_is_bit_identical_and_never_touches_the_shown_buffer(case):
    plain, lent = CASES[case](), CASES[case]()
    out = wp.zeros(plain.num_particles, dtype=wp.vec3, device=DEVICE)
    display = Display(lent)
    rng = np.random.default_rng(1)
    for _ in range(40):
        if rng.random() < 0.6:
            display.draw()
        # several steps per tick, as the live loop does (the later ones rewrite the hidden target in place)
        steps = int(rng.integers(1, 4))
        i = display.target()
        for _ in range(steps):
            plain.step(out)
            lent.step(display.buffers[i])
        display.newest = i
        if display.shown is not None:
            assert np.array_equal(display.buffers[display.shown].numpy(), display.seen)
    scale = 1.0 / lent.unit_scale
    positions = display.buffers[display.newest].numpy()
    assert np.array_equal(out.numpy(), positions * np.float32(scale) if scale != 1.0 else positions)
    n = plain.active_count
    # Emission runs ahead of the next step, so the lent solver may already hold the next particles.
    assert lent.active_count >= n
    assert np.array_equal(plain.vel.numpy()[:n], lent.vel.numpy()[:n])
    assert np.array_equal(plain.pid.numpy()[:n], lent.pid.numpy()[:n])
    if case == "emitter":
        assert lent.active_count > 0


@pytest.mark.parametrize("case", CASES)
def test_returning_the_positions_continues_bit_identically(case):
    plain, lent = CASES[case](), CASES[case]()
    out_a, out_b = (wp.zeros(plain.num_particles, dtype=wp.vec3, device=DEVICE) for _ in "ab")
    display = Display(lent)
    home = lent._home
    for _ in range(12):
        display.draw()
        plain.step(out_a)
        display.step(lent)
    lent.return_positions(display.buffers[display.newest])
    assert lent.pos_sim is home and not lent.positions_lent
    assert not any(name.startswith("_lent") or name == "_home" for name in vars(lent))
    for b in display.buffers:
        b.fill_(np.nan)  # the display's memory is gone: the solver must not look at it again
    for _ in range(12):
        plain.step(out_a)
        lent.step(out_b)
        _assert_same(_state(plain, out_a), _state(lent, out_b))


def test_a_lent_solver_refuses_other_targets_and_restores():
    s = _raw()
    display = Display(s)
    with pytest.raises(RuntimeError, match="lent"):
        s.step(wp.zeros(s.num_particles, dtype=wp.vec3, device=DEVICE))
    with pytest.raises(RuntimeError, match="return_positions"):
        s.restore_state(np.zeros((4096, 3)), np.zeros((4096, 3)), np.arange(4096))
    with pytest.raises(RuntimeError, match="already lent"):
        s.lend_positions(display.buffers)


def test_lend_rejects_unsuitable_buffers_and_return_is_a_no_op_when_unlent():
    s = _raw()
    with pytest.raises(ValueError):
        s.lend_positions([wp.zeros(1, dtype=wp.vec3, device=DEVICE)] * 2)
    assert not s.positions_lent
    s.return_positions()
    assert not s.positions_lent
