"""Several drawn particles per simulated one (sim/split.py and TransportSession.copies), on the CPU device."""
import numpy as np
import pytest
import warp as wp

from tests.scene_fixtures import box_mesh
from warp_sph_realtime.render import session as ts
from warp_sph_realtime.render.gpu_points import POINTS, SPHERES, DrawSettings
from warp_sph_realtime.render.transport import RecoverableTransportError
from warp_sph_realtime.scene.description import SceneDescription
from warp_sph_realtime.sim.sim_core import PARKED_POSITION, RealtimeWCSPHSolver

SPACING = 0.1


def solver_for(**options):
    desc = SceneDescription((-1, -1, 0), (1, 1, 2), (0, 0, -9.81), (box_mesh((-.5, -.5, .2), (.5, .5, .9), "w"),), (),
                            **options)
    return RealtimeWCSPHSolver.from_scene(desc, SPACING, device="cpu")


def split(solver, copies):
    n = solver.num_particles
    pos, speed = wp.zeros(n, dtype=wp.vec3, device="cpu"), wp.zeros(n, dtype=float, device="cpu")
    out, out_speed = wp.zeros(n * copies, dtype=wp.vec3, device="cpu"), wp.zeros(n * copies, dtype=float, device="cpu")
    solver.copy_positions(pos)
    solver.copy_speeds(speed)
    solver.split_particles(pos, speed, out, out_speed)
    return (pos.numpy(), speed.numpy(), solver.pid.numpy()[:n].copy(),
            out.numpy().reshape(n, copies, 3), out_speed.numpy().reshape(n, copies))


@pytest.mark.parametrize("copies", [4, 8])
def test_copies_fill_the_volume_around_their_particle(copies):
    solver = solver_for()
    solver.vel.fill_(wp.vec3(1.0, 2.0, 2.0))
    pos, _, _, out, speeds = split(solver, copies)
    assert np.allclose(out.mean(1), pos, atol=1e-6)  # centred: nothing drifts away from the simulated fluid
    gaps = np.linalg.norm(out[:, :, None] - out[:, None], axis=3) + 10 * np.eye(copies)
    assert np.allclose(gaps.min((1, 2)), SPACING * copies ** (-1 / 3), rtol=1e-3)
    assert np.linalg.norm(out - pos[:, None], axis=2).max() < 0.44 * SPACING
    assert np.allclose(speeds, 3.0)


def test_orientations_differ_and_stay_with_their_particle():
    solver = solver_for()

    def offsets():
        pos, _, ids, out, _ = split(solver, 8)
        return (out - pos[:, None])[np.argsort(ids)], ids

    before, ids = offsets()
    assert np.linalg.norm(before[1:] - before[:-1], axis=2).max(1).min() > 0.001 * SPACING
    out = wp.zeros(solver.num_particles, dtype=wp.vec3, device="cpu")
    for _ in range(20):
        solver.step(out)
    after, new_ids = offsets()
    assert (ids != new_ids).any()  # the solver reordered its arrays
    assert np.allclose(before, after, atol=1e-6)


def test_scene_units_and_parked_slots():
    solver = solver_for(unit_scale=0.01)  # a scene in centimetres; the solver works in metres
    pos, _, _, out, _ = split(solver, 8)
    assert np.linalg.norm(out - pos[:, None], axis=2).max() == pytest.approx(0.433 * SPACING * 100, rel=0.01)
    solver.pos_sim.fill_(wp.vec3(PARKED_POSITION))
    assert (split(solver, 4)[3] > 1e29).all()


def test_largest_number_that_fits():
    fits = ts.copies_that_fit
    assert [fits(8, n) for n in (1000, 524_288, 524_289, 1_048_576, 1_048_577, 4_000_000)] == [8, 8, 4, 4, 1, 1]
    assert fits(4, 1000) == 4 and fits(1, 1000) == 1


class Transport:
    zero_copy = True

    def __init__(self):
        self.published = []

    def can_publish(self):
        return True

    def publish(self, *arrays):
        self.published.append(arrays)
        return True

    def positions_texture(self):
        return None

    def capabilities(self):
        return self


class Renderer:
    def draw(self, frame, settings):
        self.size = settings.size
        return True


def test_session_publishes_the_copies(monkeypatch):
    monkeypatch.setattr(ts, "_device_positions", lambda n: f"{n} positions")
    monkeypatch.setattr(ts, "_device_values", lambda n: f"{n} values")
    session = ts.TransportSession(Transport(), "simulated", Renderer(), "VULKAN", count=10, copies=8)
    seen = []
    assert session.tick(lambda out: None, lambda out: None, lambda *arrays: seen.append(arrays))
    assert seen == [("simulated", "10 values", "80 positions", "80 values")]
    assert session.transport.published == [("80 positions", "80 values")]
    for mode, size, drawn in ((SPHERES, 1.0, 0.5), (POINTS, 5.0, 2.5), (POINTS, 1.5, 1.0)):
        session.draw(DrawSettings(mode, size, (1, 1, 1, 1), True))
        assert session.renderer.size == drawn


def test_transport_carries_every_copy_and_the_cpu_route_none(monkeypatch):
    monkeypatch.setattr(ts, "_device_positions", lambda n: n)
    monkeypatch.setattr(ts, "_device_values", lambda n: n)
    counts = []

    def create_gl(count):
        counts.append(count)
        return Transport()

    def open_gl(**options):
        return ts.open_session("OPENGL", 10, 1, create_gl=create_gl, alloc=lambda n: n, renderer_factory=Renderer,
                               copies=4, **options)

    session = open_gl()
    assert (counts, session.positions, session.count, session.copies) == ([40], 10, 10, 4)
    session = open_gl(interop_unavailable="broken", create_readback=lambda n, reason: counts.append(n) or Transport())
    assert (counts, session.count, session.copies) == ([40, 10], 10, 1)


def test_no_memory_for_the_copies_still_draws_without_a_cpu_copy(monkeypatch):
    monkeypatch.setattr(ts, "_device_positions", lambda n: n)
    monkeypatch.setattr(ts, "_device_values", lambda n: n)
    counts = []

    def create_gl(count):
        counts.append(count)
        if count > 10:
            raise RecoverableTransportError("needs more memory")
        return Transport()

    session = ts.open_session("OPENGL", 10, 1, create_gl=create_gl, alloc=lambda n: n, renderer_factory=Renderer, copies=8)
    assert counts == [80, 10] and session.copies == 1 and session.reason == ""


@pytest.mark.parametrize("message", ["CUDA out of memory", "Failed to allocate 960 bytes on device 'cuda:0'"])
@pytest.mark.parametrize("failing", ["positions", "drawn_values", "simulated_values"])
def test_split_oom_retries_one_copy_before_any_producer(monkeypatch, failing, message):
    counts = []
    def allocate(n, kind):
        if (kind == "positions" and failing == "positions") or (kind == "values" and
                ((n == 80 and failing == "drawn_values") or (n == 10 and failing == "simulated_values"))):
            raise RuntimeError(message)
        return (kind, n)
    monkeypatch.setattr(ts, "_device_positions", lambda n: allocate(n, "positions"))
    monkeypatch.setattr(ts, "_device_values", lambda n: allocate(n, "values"))
    session = ts.open_session("OPENGL", 10, 1, create_gl=lambda n: counts.append(n) or Transport(),
                              alloc=lambda n: n, renderer_factory=Renderer, copies=8)
    assert counts == [10] and session.copies == 1
    assert session._carried is None and session.speeds is None


def test_opengl_capacity_refusal_remains_retryable():
    def create(n):
        error = RecoverableTransportError("insufficient free memory")
        error.retryable = True
        raise error
    session = ts.open_session("OPENGL", 10, 1, create_gl=create,
                              create_readback=lambda n, reason: Transport(),
                              alloc=lambda n: n, renderer_factory=Renderer)
    assert session.retryable and "insufficient free memory" in session.reason


def test_uncertain_split_allocation_is_still_fatal(monkeypatch):
    def allocate(n):
        raise RuntimeError("CUDA illegal memory access")
    monkeypatch.setattr(ts, "_device_positions", allocate)
    with pytest.raises(ts.FatalTransportError, match="CUDA state unknown"):
        ts.open_session("OPENGL", 10, 1, create_gl=lambda n: pytest.fail("adapter must not open"),
                        alloc=lambda n: n, renderer_factory=Renderer, copies=8)
