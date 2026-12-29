"""The liquid surface mesh (sim/surface.py, render/gpu_surface.py and its way through TransportSession), on the CPU."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from tests.test_gpu_ssfr import Batch, Recorder, fake_gpu, frame
from tests.test_split import SPACING, solver_for
from warp_sph_realtime.render import session as ts
from warp_sph_realtime.render.gpu_points import POINTS, SPHERES, SSFR, SURFACE, DrawSettings
from warp_sph_realtime.render.gpu_ssfr import ViewportRenderer
from warp_sph_realtime.render.transport import MAX_COUNT, RecoverableTransportError
from warp_sph_realtime.sim import surface as module
from warp_sph_realtime.sim.sim_core import PARKED_POSITION
from warp_sph_realtime.sim.surface import LiquidSurface

SETTINGS = DrawSettings(SURFACE, 0.02, (0.1, 0.4, 0.9, 1.0), True)


def normals(code):
    o = np.stack([code // 4096, code % 4096], 1) / 4095.0 * 2.0 - 1.0
    z = 1.0 - np.abs(o).sum(1)
    t = np.maximum(-z, 0.0)[:, None]
    n = np.c_[o + np.where(o >= 0.0, -t, t), z]
    return n / np.linalg.norm(n, axis=1)[:, None]


def mesh(surface, points, length=200_000):
    """(vertices, normals, faces, left out) as the shader reads them."""
    points = wp.array(np.asarray(points, dtype=np.float32), dtype=wp.vec3, device="cpu")
    out, values = wp.full(length, -7.0, dtype=wp.vec3, device="cpu"), wp.full(length, -7.0, dtype=float, device="cpu")
    surface.build(points, out, values)
    out, values = out.numpy().astype(float), values.numpy().astype(float)
    vertices, faces, size = (int(v) for v in out[0])
    assert size == length and (out[1 + vertices:length - faces] == -7.0).all()  # nothing else is written
    faces = np.c_[out[length - faces:], values[length - faces:]].astype(int) - 1
    return out[1:1 + vertices], normals(values[1:1 + vertices]), faces, int(values[0])


def volume(vertices, faces):
    a, b, c = (vertices[np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]])[:, i]] for i in range(3))
    return float((a * np.cross(b, c)).sum() / 6.0)


def assert_closed(faces):
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 3]], faces[:, [3, 0]]])
    pairs = {}
    for a, b in edges:
        pairs[a, b] = pairs.get((a, b), 0) + 1
    assert all(pairs.get((b, a)) == n for (a, b), n in pairs.items())  # every edge is walked once in each direction


def test_a_block_of_liquid_has_a_closed_surface_with_the_right_volume_and_normals():
    solver = solver_for()
    vertices, normal, faces, missing = mesh(solver.prepare_surface(), solver.pos_sim.numpy())
    assert_closed(faces)
    assert missing == 0
    assert volume(vertices, faces) == pytest.approx(solver.num_particles * SPACING ** 3, rel=0.15)  # rounded edges
    low, high = np.array((-.5, -.5, .2)), np.array((.5, .5, .9))
    assert np.abs(vertices.min(0) - low).max() < 0.3 * SPACING and np.abs(vertices.max(0) - high).max() < 0.3 * SPACING
    top = (vertices[:, 2] > 0.85) & (np.abs(vertices[:, :2]) < 0.25).all(1)
    assert top.sum() > 9 and (normal[top] @ (0, 0, 1) > 0.99).all()
    out = np.einsum("ij,ij->i", normal, vertices - (low + high) / 2.0)
    assert (out > 0.0).all()


def test_a_ball_has_the_normals_of_a_ball():
    axis = np.arange(-1.0, 1.0, 0.05) + 0.025
    points = np.stack(np.meshgrid(axis, axis, axis), -1).reshape(-1, 3)
    points = points[np.linalg.norm(points, axis=1) < 0.7]
    vertices, normal, faces, _ = mesh(LiquidSurface((-1, -1, -1), (1, 1, 1), 0.05, "cpu"), points)
    assert_closed(faces)
    radii = np.linalg.norm(vertices, axis=1)
    assert np.abs(radii - 0.7).max() < 0.04
    assert volume(vertices, faces) == pytest.approx(len(points) * 0.05 ** 3, rel=0.02)
    assert (np.einsum("ij,ij->i", normal, vertices / radii[:, None]) > 0.85).all()


def test_drops_are_closed_and_unused_or_lost_particles_do_nothing():
    surface = LiquidSurface((0, 0, 0), (1, 1, 1), 0.1, "cpu")
    drops = [(.31, .32, .33), (.75, .75, .75)]  # the second is in the middle of a cell, as far from the nodes as can be
    vertices, _, faces, _ = mesh(surface, [*drops, (PARKED_POSITION,) * 3, (np.nan, 0, 0), (0.5, -40.0, 0.5)])
    assert_closed(faces)
    near = [np.linalg.norm(vertices - drop, axis=1) < 0.15 for drop in drops]
    assert near[0].any() and near[1].any() and (near[0] | near[1]).all()
    vertices, _, faces, _ = mesh(surface, [(PARKED_POSITION,) * 3])  # and the grid starts empty every time
    assert len(vertices) == len(faces) == 0


def test_decimal_cell_bounds_keep_every_face_inside_the_allocated_grid():
    # float32(.6)/float32(.1) rounds differently from the allocation's host ratio.
    # The last active cell must still fit the allocated density and vertex arrays.
    surface = LiquidSurface((0, 0, 0), (.6, .6, .6), .1, "cpu")
    vertices, _, faces, missing = mesh(surface, [(.31, .32, .33)])
    assert len(vertices) > 0 and len(faces) > 0 and missing == 0
    assert faces.min() >= 0 and faces.max() < len(vertices)
    assert_closed(faces)


@pytest.mark.parametrize("size", [1, 2, 8])
def test_loose_drops_are_drawn_wherever_they_are(size):
    rng = np.random.default_rng(1)
    grid = np.stack(np.meshgrid(*[np.arange(6)] * 3), -1).reshape(-1, 3) * 6 + 3
    drops = (grid + rng.random(grid.shape)) * 0.025
    clump = np.stack(np.meshgrid(*[np.arange(2)] * 3, indexing="ij"), -1).reshape(-1, 3)[:size] * 0.025
    points = (drops[:, None] + clump).reshape(-1, 3)
    vertices, _, faces, _ = mesh(LiquidSurface((0, 0, 0), (1, 1, 1), 0.025, "cpu"), points)
    assert_closed(faces)
    assert (np.linalg.norm(vertices[:, None] - drops[None], axis=2).min(0) < 0.05).all()  # none is missing
    if size == 1:
        assert volume(vertices, faces) == pytest.approx(len(points) * 0.025 ** 3, rel=0.2)


def test_too_little_room_leaves_faces_out_and_never_points_at_a_wrong_entry():
    solver = solver_for()
    surface = solver.prepare_surface()
    vertices, _, faces, _ = mesh(surface, solver.pos_sim.numpy())
    length = 1 + len(vertices) + len(faces) // 2
    solver.surface = None  # a new one: this one would now choose coarser cells
    surface = solver.prepare_surface()
    short, _, kept, missing = mesh(surface, solver.pos_sim.numpy(), length)
    assert len(short) == len(vertices) and len(kept) == len(faces) // 2 and len(kept) + missing == len(faces)
    assert kept.min() >= 0 and kept.max() < len(vertices)
    out, values = wp.zeros(20, dtype=wp.vec3, device="cpu"), wp.zeros(20, dtype=float, device="cpu")
    solver.surface = None
    solver.prepare_surface().build(solver.pos_sim, out, values)  # not even the vertices fit
    assert out.numpy()[0].tolist() == [len(vertices), 0, 20]


def test_faces_to_draw_covers_a_growing_surface():
    surface = LiquidSurface((0, 0, 0), (1, 1, 1), 0.1, "cpu")
    one = wp.array([(.31, .32, .33)], dtype=wp.vec3, device="cpu")
    out, values = wp.zeros(400_000, dtype=wp.vec3, device="cpu"), wp.zeros(400_000, dtype=float, device="cpu")
    assert surface.counts == (-1, -1)
    assert surface.build(one, out, values) == 399_999  # nothing known yet: all there can be
    assert surface.counts[1] > 0
    assert surface.build(one, out, values) == 399_999
    surface.skip()
    assert [surface.build(one, out, values) for _ in range(module.LATE + 1)] == [399_999] * (module.LATE + 1)


def test_surface_publication_never_reads_device_state(monkeypatch):
    surface = LiquidSurface((0, 0, 0), (1, 1, 1), 0.1, "cpu")
    positions = wp.array([(.31, .32, .33)], dtype=wp.vec3, device="cpu")
    out = wp.zeros(400_000, dtype=wp.vec3, device="cpu")
    values = wp.zeros(400_000, dtype=float, device="cpu")
    # Compile before tracing the production submission path.
    surface.build(positions, out, values)
    def forbidden(*_args, **_kwargs):
        raise AssertionError("Surface build attempted a CPU readback")
    with monkeypatch.context() as trace:
        trace.setattr(wp, "copy", forbidden)
        trace.setattr(wp.array, "numpy", forbidden)
        assert surface.build(positions, out, values) == len(out) - 1
    assert surface.counts[1] > 0  # the traced build really wrote a mesh


def test_a_huge_domain_gets_coarser_cells(monkeypatch):
    monkeypatch.setattr(module, "MAX_NODES", 40_000)
    small = LiquidSurface((0, 0, 0), (0.2, 0.2, 0.2), 0.01, "cpu")
    assert small.cell == pytest.approx(0.01) and small.radius == pytest.approx(0.75) and small.shape == (30, 30, 30)
    large = LiquidSurface((0, 0, 0), (1, 1, 1), 0.01, "cpu")
    assert 0.03 < large.cell < 0.05 and np.prod(large.shape) <= 40_000 and 0.65 < large.radius < 0.7


def test_a_growing_splash_gets_coarser_cells_before_there_is_no_room():
    solver = solver_for()
    surface = solver.prepare_surface()
    vertices, _, faces, _ = mesh(surface, solver.pos_sim.numpy())
    needed = len(vertices) + len(faces)
    mesh(surface, solver.pos_sim.numpy(), int(needed / 0.7))
    assert surface.cell == pytest.approx(SPACING)
    length = int(needed / 0.9)
    cells = []
    for _ in range(30):
        vertices, _, faces, missing = mesh(surface, solver.pos_sim.numpy(), length)
        cells.append(surface.cell)
        assert missing == 0
        assert_closed(faces)
    assert cells[:9] == pytest.approx([1.1 * SPACING] * 9)  # late counts of the old cells change nothing twice
    assert len(vertices) + len(faces) < 0.8 * length and cells[-1] == cells[-10] < 1.3 * SPACING
    assert volume(vertices, faces) == pytest.approx(solver.num_particles * SPACING ** 3, rel=0.15)


def test_the_solver_builds_in_scene_units():
    for scale in (1.0, 0.5):
        solver = solver_for(unit_scale=scale)
        positions = wp.zeros(solver.num_particles, dtype=wp.vec3, device="cpu")
        solver.copy_positions(positions)
        out, values = wp.zeros(100_000, dtype=wp.vec3, device="cpu"), wp.zeros(100_000, dtype=float, device="cpu")
        solver.build_surface(positions, out, values)
        assert solver.surface.cell == pytest.approx(SPACING / scale)
        vertices = out.numpy()[1:1 + solver.surface.counts[0]]
        assert np.abs(vertices.max(0) - positions.numpy().max(0)).max() < solver.surface.cell


def test_a_restored_state_forgets_the_face_count():
    solver = solver_for()
    positions = wp.clone(solver.pos_sim)
    out, values = wp.zeros(400_000, dtype=wp.vec3, device="cpu"), wp.zeros(400_000, dtype=float, device="cpu")
    solver.build_surface(positions, out, values)
    assert solver.build_surface(positions, out, values) == 399_999
    solver.restore_state(solver.pos_sim.numpy(), solver.vel.numpy(), solver.pid.numpy())
    assert solver.build_surface(positions, out, values) == 399_999


# -- the way to the screen ---------------------------------------------------------------------

class Transport:
    zero_copy = True

    def __init__(self):
        self.published, self.accept = [], True

    def can_publish(self):
        return True

    def publish(self, *arrays):
        if self.accept:
            self.published.append(arrays)
        return self.accept

    def positions_texture(self):
        return replace(frame(count=1000), frame=len(self.published) - 1)

    def capabilities(self):
        return self


class Screen:
    def draw(self, shown, settings):
        self.count, self.mode = shown.count, settings.mode
        return True


def session_of(monkeypatch, **options):
    monkeypatch.setattr(ts, "_device_positions", lambda n: list(range(n)))
    monkeypatch.setattr(ts, "_device_values", lambda n: list(range(n)))
    return ts.TransportSession(Transport(), "simulated", Screen(), "VULKAN", count=10, room=1000, **options)


def test_a_run_switches_between_the_mesh_and_the_particles(monkeypatch):
    session = session_of(monkeypatch, copies=4)
    seen = []

    def tick(*surface):
        return session.tick(lambda out: None, lambda out: None, lambda *a: seen.append([len(x) for x in a]), *surface)

    def drawn(mode):
        session.draw(replace(SETTINGS, mode=mode))
        return session.renderer.count, session.renderer.mode

    assert not session.shows_mesh and tick(lambda positions, out, values: 77)
    assert session.shows_mesh and drawn(SURFACE) == (77, SURFACE) and seen == []
    assert drawn(SPHERES) == (77, SURFACE)  # the mode has just changed: the mesh stays until the next frame
    assert tick() and not session.shows_mesh
    assert seen == [[9, 10, 40, 40]]  # len("simulated") = 9; four copies of ten particles
    assert [len(a) for a in session.transport.published[-1]] == [1000, 1000]  # always everything it carries
    assert drawn(SPHERES) == (40, SPHERES) and drawn(SURFACE) == (40, SSFR)
    session.transport.accept = False
    assert not tick(lambda *a: 5) and not session.shows_mesh and drawn(POINTS) == (40, POINTS)


def test_a_hidden_surface_does_not_pile_up_records(monkeypatch):
    session = session_of(monkeypatch)
    for _ in range(100):  # published but never drawn
        session.tick(lambda out: None, lambda out: None, lambda *a: None, lambda *a: 5)
    assert session.shows_mesh and len(session._meshes) == 8
    session.draw(SETTINGS)
    assert (session.renderer.count, session.renderer.mode) == (5, SURFACE)


def test_one_copy_is_the_particle_itself():
    solver = solver_for()
    n = solver.num_particles
    speeds = wp.full(n, 3.0, dtype=float, device="cpu")
    out, out_speeds = wp.zeros(n + 5, dtype=wp.vec3, device="cpu"), wp.zeros(n + 5, dtype=float, device="cpu")
    solver.split_particles(solver.pos_sim, speeds, out[:n], out_speeds[:n])
    assert out.numpy()[:n].tobytes() == solver.pos_sim.numpy().tobytes() and (out_speeds.numpy()[:n] == 3.0).all()


def test_room_for_the_mesh_is_only_reserved_on_a_gpu_route_that_has_it(monkeypatch):
    monkeypatch.setattr(ts, "_device_positions", lambda n: n)
    monkeypatch.setattr(ts, "_device_values", lambda n: n)
    counts = []

    def create_gl(count, limit=10 ** 9):
        counts.append(count)
        if count > limit:
            raise RecoverableTransportError("needs more memory")
        return Transport()

    def open_gl(count=10, **options):
        options = {"create_gl": create_gl, "copies": 4, "surface": True, **options}
        return ts.open_session("OPENGL", count, 1, alloc=lambda n: n, renderer_factory=Screen, **options)

    assert open_gl().room == counts[-1] == 20 + 65536
    assert open_gl(surface=False).room == 0 and counts[-1] == 40
    session = open_gl(create_gl=lambda n: create_gl(n, 10))
    assert (session.room, session.copies, counts[-1]) == (0, 1, 10)
    session = open_gl(interop_unavailable="broken", create_readback=lambda n, reason: counts.append(n) or Transport())
    assert (session.room, session.copies, counts[-1]) == (0, 1, 10)
    assert ts.surface_room(4_000_000) == MAX_COUNT
    session = open_gl(MAX_COUNT, copies=1)  # no spare entries, and still arrays for the mesh
    assert (session.room, session._carried, session.speeds) == (MAX_COUNT, (MAX_COUNT, MAX_COUNT), MAX_COUNT)


def test_the_mesh_is_drawn_with_its_own_normals_and_without_the_filter():
    rec = Recorder()
    renderer = ViewportRenderer(fake_gpu(rec), lambda s, k, a: Batch(rec, s, k, a))
    assert renderer.draw(frame(123), SETTINGS)
    assert [c for c in rec.calls if c[0] == "draw"] == [
        ("draw", "warp_sph_surface_depth", 123), ("draw", "warp_sph_surface_thickness", 123),
        ("draw", "warp_sph_ssfr_composite", 1), ("draw", "warp_sph_ssfr_composite", 1)]
    assert [c[3] for c in rec.of("alloc")] == ["RGBA32F", "DEPTH_COMPONENT32F", "RGBA32F"]
    assert {c[2]: c[3] for c in rec.of("sampler") if c[1] == "warp_sph_ssfr_composite"} == {
        "depth_tex": "tex0", "thick_tex": "tex2"}
    declared = {c[2] for c in renderer.surface._shaders["depth"].info.calls if c[0] == "push_constant"}
    assert {c[2] for c in rec.of("uniform") if c[1] == "warp_sph_surface_depth"} == declared  # OpenGL refuses others
    assert "dPdx" not in renderer.surface.COMPOSITE and ".yzw" in renderer.surface.COMPOSITE
    renderer.free()
    assert not rec.textures


def test_settings_map_the_mode():
    from warp_sph_realtime.render.gpu_points import settings_from_scene
    scene = SimpleNamespace(warp_sph=SimpleNamespace(render_mode="SURFACE", absorption=(1.0, 2.0, 3.0)))
    settings = settings_from_scene(scene, "VULKAN")
    assert settings.mode == SURFACE and settings.absorption == (1.0, 2.0, 3.0)
