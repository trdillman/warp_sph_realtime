# ruff: noqa: F821
"""Liquid Surface in the installed add-on: same simulation, a closed mesh of the right volume, live switching, cost.

DD_HELPERS: evidence/several-windows-20261224/windows_check.py. DD_PHASE: new. Run once per --gpu-backend (vulkan,
opengl). Never asks for extra redraws while timing."""
import hashlib
import os
from pathlib import Path

exec(Path(os.environ['DD_HELPERS']).read_text().split('\nOPEN = {')[0])

SMALL, LARGE, LARGEST = 100_000, 1_000_000, 4_000_000
VULKAN = gpu.platform.backend_type_get() == 'VULKAN'


def digest():
    state = snap()
    return {k: hashlib.sha256(state[k].tobytes()).hexdigest()[:16] for k in ('pos', 'vel', 'pid')}


def begin(count, mode):
    configure(False, count, mode)
    scene().warp_sph.color_by = 'SPEED'
    info = yield from start()
    assert info['running'] and 'Readback' not in str(info['label']), info
    scene().warp_sph.particle_radius = 0.6 * sess().solver.h / 2  # touching spheres
    return info


def ended(name):
    session = getattr(sess(), 'session', None) is not None  # none on the older OpenGL route
    result = yield from stop()
    check(name, (result['close'] == 'completed' or not session) and clean(), had_session=session, **result)


def look(name, mode):
    scene().warp_sph.render_mode = mode
    yield from pause(0.4)
    return (yield from capture(name))


def differs(a, b):
    return round(float((np.abs(a[..., :3].astype(int) - b[..., :3]).max(2) > 8).mean()), 4)


def mesh_facts():
    """The mesh as it was handed to the display."""
    s = sess()
    add_on('sim_session').runtime.wp.synchronize_device('cuda:0')
    out, values = (a.numpy().astype(np.float64) for a in s.session._carried)
    vertices, faces, length = (int(v) for v in out[0])
    points = out[1:1 + vertices]
    quads = np.c_[out[length - faces:], values[length - faces:]].astype(np.int64) - 1
    edges = np.concatenate([quads[:, [0, 1]], quads[:, [1, 2]], quads[:, [2, 3]], quads[:, [3, 0]]])
    walked = np.sort(edges[:, 0] * vertices + edges[:, 1])
    back = np.sort(edges[:, 1] * vertices + edges[:, 0])
    a, b, c = (points[np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])[:, i]] for i in range(3))
    volume = float((a * np.cross(b, c)).sum() / 6)
    spacing = 0.5 * s.solver.h / s.solver.unit_scale
    return {'vertices': vertices, 'faces': faces, 'length': length, 'left_out': int(values[0]),
            'closed': bool((walked == back).all()), 'volume_ratio': round(volume / (s.solver.active_count * spacing ** 3), 4),
            'grid': list(s.solver.surface.shape), 'cell_per_spacing': round(s.solver.surface.cell / spacing, 3)}


def body(facts, low, high):
    return facts['closed'] and facts['left_out'] == 0 and facts['faces'] > 1000 and low < facts['volume_ratio'] < high


def looks():
    scene().render.fps, scene().render.fps_base = 24, 1.0
    yield from begin(SMALL, 'SSFR_LIQUID' if VULKAN else 'POINTS')
    check('independent_particle_reference', sess().session is not None and sess().shows_speed and sess().session.room == 0)
    yield from to_frame(20)
    plain = digest()
    liquid = yield from look('ssfr', 'SSFR_LIQUID')
    spheres = yield from look('spheres', 'SPHERES')
    show = scene().warp_sph
    show.show_particles = False
    empty = yield from look('empty', 'SPHERES')
    show.show_particles = True
    if VULKAN:  # OpenGL started on the older route, which has no session
        asked_late = yield from look('surface_asked_after_start', 'SURFACE')
        check('without_room_it_shows_ssfr', sess().session.room == 0 and differs(asked_late, liquid) == 0.0)
    yield from ended('stop_ssfr')

    yield from begin(SMALL, 'SURFACE')
    s = sess()
    check('has_room', s.session.room == 2 * SMALL + 65536 == s.session.transport.count, label=s.session.label)
    yield from pause(0.4)
    facts = mesh_facts()
    check('mesh_at_rest', body(facts, 0.95, 1.05), **facts)
    yield from to_frame(20)
    check('same_simulation', digest() == plain, plain=plain, now=digest())
    # The legacy OpenGL route has no speed payload. Compare live switches on the
    # same capacity-backed transport, so SPEED colors do not become a route mismatch.
    capacity_output = s.session
    capacity_spheres = yield from look('surface_capacity_spheres', 'SPHERES')
    check('capacity_spheres_reference', s.session is capacity_output and not s.session.shows_mesh)
    capacity_liquid = yield from look('surface_capacity_ssfr', 'SSFR_LIQUID')
    check('capacity_ssfr_reference', s.session is capacity_output and not s.session.shows_mesh)
    tolerance = 0.0001 if VULKAN else 0.05
    check('independent_spheres_match_capacity', differs(capacity_spheres, spheres) < tolerance,
          difference=differs(capacity_spheres, spheres))
    check('independent_ssfr_match_capacity', differs(capacity_liquid, liquid) < tolerance,
          difference=differs(capacity_liquid, liquid))
    surface = yield from look('surface', 'SURFACE')
    facts = mesh_facts()
    # Spray adds volume: a loose particle is drawn as a small ball, larger than its share of the liquid. On the CPU, 20k
    # particles at this moment give 1.08, and 0.98 without the 6.5% that have fewer than 6 neighbours.
    check('mesh', s.session.shows_mesh and body(facts, 0.95, 1.2), **facts)
    check('surface_drawn', differs(surface, empty) > 0.02 and differs(surface, liquid) > 0.005,
          from_empty=differs(surface, empty), from_ssfr=differs(surface, liquid), ssfr_from_empty=differs(liquid, empty))
    for mode, wanted in (('SPHERES', capacity_spheres), ('SSFR_LIQUID', capacity_liquid)):  # paused, live
        px = yield from look(f'switched_to_{mode.lower()}', mode)
        # OpenGL drew the first pictures with its older route
        check(f'switch_to_{mode.lower()}', not s.session.shows_mesh and differs(px, wanted) < (0.0001 if VULKAN else 0.05),
              difference=differs(px, wanted))
        check(f'{mode.lower()}_drawn', differs(px, empty) > 0.02, from_empty=differs(px, empty))
    # The mesh is built again, and the GPU sums the particles in no fixed order: rims may move by a rounding error.
    again = yield from look('surface_again', 'SURFACE')
    check('switch_back', s.session.shows_mesh and differs(again, surface) < 0.005, difference=differs(again, surface))
    output = s.session  # `s` is the scene's session: it would follow a rebuilt output
    with ctx():
        bpy.ops.wm.warp_sph_reset()
    yield from pause(0.4)
    check('reset', sess().session is output and sess().session.shows_mesh and sess().solver.sim_time == 0.0)
    yield from capture('surface_start')
    yield from ended('stop_surface')


def play(seconds):
    s = sess()
    wp = add_on('sim_session').runtime.wp
    first, t = s.session.transport._frame, time.perf_counter()
    scene().frame_set(s.start_frame + round(24 * seconds))
    while s._timeline_seek_pending or s._timeline_elapsed + 1e-6 < seconds or s._output_pending:
        assert s.running and time.perf_counter() - t < 60, s.last_error
        yield 0.001
    wp.synchronize_device('cuda:0')
    return time.perf_counter() - t, s.session.transport._frame - first


def build_time():
    """Milliseconds for one surface, on its own."""
    s = sess()
    wp = add_on('sim_session').runtime.wp
    times = []
    for _ in range(10):
        wp.synchronize_device('cuda:0')
        t = time.perf_counter()
        s.solver.build_surface(s.session.positions, *s.session._carried)
        wp.synchronize_device('cuda:0')
        times.append((time.perf_counter() - t) * 1000)
    return round(float(np.median(times)), 2)


def cost():
    R['timing'] = []
    for mode in ('SSFR_LIQUID', 'SURFACE', 'SSFR_LIQUID', 'SURFACE'):
        yield from begin(LARGE, mode)
        took, published = yield from play(1.0)
        row = {'mode': mode, 'count': LARGE, 'seconds': round(took, 3), 'published': published}
        if mode == 'SURFACE':
            row |= {'build_ms': build_time(), **mesh_facts()}
            check(f'mesh_1M_{len(R["timing"])}', row['closed'] and row['left_out'] == 0)
        R['timing'].append(row)
        note(f'timing {row}')
        if len(R['timing']) < 3:
            yield from pause(0.4)
            yield from capture(f'1m_{mode.lower()}')
        yield from stop()
    yield from begin(LARGEST, 'SURFACE')
    yield from play(3 / 24)
    row = {'mode': 'SURFACE', 'count': LARGEST, 'build_ms': build_time(), **mesh_facts()}
    R['timing'].append(row)
    note(f'timing {row}')
    check('mesh_4M', row['closed'] and row['left_out'] == 0)
    yield from pause(0.4)
    yield from capture('4m_surface')
    yield from ended('stop_4m')


def main():
    import addon_utils
    addon_utils.enable(MOD, default_set=True)
    bpy.context.preferences.view.show_splash = False
    bpy.context.preferences.system.viewport_aa = 'OFF'
    window().event_simulate(type='MOUSEMOVE', value='NOTHING', x=600, y=400)
    yield 0.2
    window().event_simulate(type='ESC', value='PRESS')
    yield 0.2
    window().event_simulate(type='ESC', value='RELEASE')
    yield from pause(0.5)
    scene().frame_start, scene().frame_end = 1, 250
    note(f'gpu {gpu.platform.renderer_get()} {gpu.platform.backend_type_get()} {bpy.app.build_hash}')
    yield from guard('looks', looks())
    if VULKAN:
        yield from guard('cost', cost())
    R['status'] = 'PASS' if R['checks'] and all(c['ok'] for c in R['checks'].values()) else 'FAIL'
    save()


GEN = main()


def drive():
    try:
        return next(GEN)
    except StopIteration:
        pass
    except Exception:
        R['status'] = 'ERROR'
        R['error'] = traceback.format_exc()
        save()
        print(R['error'], flush=True)
    bpy.ops.wm.quit_blender()
    return None


bpy.app.timers.register(drive, first_interval=2.0, persistent=True)
