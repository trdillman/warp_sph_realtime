# ruff: noqa: F821
"""Drawn per Particle in the installed add-on: same simulation, right copies, every display mode, cost.

DD_HELPERS: evidence/several-windows-20261224/windows_check.py. DD_PHASE: new. Run once per --gpu-backend (vulkan,
opengl). Never asks for extra redraws while timing."""
import hashlib
import os
from pathlib import Path

exec(Path(os.environ['DD_HELPERS']).read_text().split('\nOPEN = {')[0])

SMALL, LARGE = 100_000, 1_000_000
VULKAN = gpu.platform.backend_type_get() == 'VULKAN'
MODES = ('SPHERES', 'POINTS', 'SSFR_LIQUID')


_capture = capture


def capture(name):
    yield from pause(0.4)  # the first liquid draw of a run cannot be read back
    return (yield from _capture(name))


def digest():
    state = snap()
    return {k: hashlib.sha256(state[k].tobytes()).hexdigest()[:16] for k in ('pos', 'vel', 'pid')}


def begin(count, copies, mode='SPHERES'):
    configure(False, count, mode)
    s = scene().warp_sph
    s.color_by, s.speed_max, s.drawn_per_particle = 'SPEED', 4.0, str(copies)
    info = yield from start()
    assert info['running'] and 'Readback' not in str(info['label']), info
    s.particle_radius = 0.6 * sess().solver.h / 2  # touching spheres at the simulated size
    return info


def ended(name):
    result = yield from stop()
    check(name, result['close'] == 'completed' and clean(), **result)


def copies_match(session, solver):
    """What was handed to the display is centred on the simulated particles, with their speed."""
    n, k = session.count, session.copies
    drawn, speeds = (a.numpy() for a in session._carried)
    pos, vel = solver.pos_sim.numpy()[:n], solver.vel.numpy()[:n]
    groups = drawn.reshape(n, k, 3)
    reach = np.linalg.norm(groups - pos[:, None], axis=2) / (solver.h / 2)
    off = float(np.abs(groups.mean(1) - pos).max())
    speed_off = float(np.abs(speeds.reshape(n, k) - np.linalg.norm(vel, axis=1)[:, None]).max())
    return {'centre_error_m': off, 'speed_error': speed_off, 'reach_in_spacings': [float(reach.min()), float(reach.max())],
            'ok': off < 1e-5 and speed_off < 1e-4 and 0.3 < reach.min() and reach.max() < 0.45}


def looks():
    scene().render.fps, scene().render.fps_base = 24, 1.0
    yield from begin(SMALL, 1)
    yield from to_frame(20)
    plain, pictures = digest(), {}
    for mode in MODES:
        scene().warp_sph.render_mode = mode
        pictures[mode] = yield from capture(f'x1_{mode.lower()}')
    yield from ended('stop_x1')
    for copies in (4, 8):
        yield from begin(SMALL, copies)
        s = sess()
        check(f'x{copies}_carried', s.session.copies == copies and s.session.transport.count == copies * SMALL
              and s.session.count == SMALL, label=s.session.label, count=s.session.transport.count)
        yield from to_frame(20)
        check(f'x{copies}_same_simulation', digest() == plain, plain=plain, now=digest())
        found = copies_match(s.session, s.solver)
        check(f'x{copies}_copies_right', found.pop('ok'), **found)
        for mode in MODES:
            scene().warp_sph.render_mode = mode
            px = yield from capture(f'x{copies}_{mode.lower()}')
            changed = float((np.abs(px[..., :3].astype(int) - pictures[mode][..., :3]).max(2) > 8).mean())
            check(f'x{copies}_{mode.lower()}_drawn', changed > 0.005, changed_pixels=round(changed, 4))
        output = s.session
        with ctx():
            bpy.ops.wm.warp_sph_reset()
        yield from pause(0.3)
        check(f'x{copies}_reset_reuses_output', sess().session is output and sess().session.copies == copies
              and sess().solver.sim_time == 0.0)
        yield from ended(f'stop_x{copies}')
    yield from begin(8 * SMALL, 1)  # what 8 copies stand in for
    yield from to_frame(20)
    for mode in MODES:
        scene().warp_sph.render_mode = mode
        yield from capture(f'simulated_800k_{mode.lower()}')
    yield from ended('stop_800k')


def cost():
    """One simulated second at 1 million, and the largest number that fits."""
    R['timing'] = []
    wp = add_on('sim_session').runtime.wp
    for wanted in (1, 8, 1):
        yield from begin(LARGE, wanted, 'POINTS')
        s = sess()
        if wanted == 8:
            check('x8_at_1M_uses_4', s.session.copies == 4 and s.session.transport.count == 4 * LARGE)
        target, t = s.start_frame + 24, time.perf_counter()
        first = s.session.transport._frame
        scene().frame_set(target)
        while s._timeline_seek_pending or s._timeline_elapsed + 1e-6 < 1.0 or s._output_pending:
            assert s.running and time.perf_counter() - t < 60, s.last_error
            yield 0.001
        wp.synchronize_device('cuda:0')
        took = time.perf_counter() - t
        row = {'wanted': wanted, 'copies': s.session.copies, 'seconds': round(took, 3), 'calls': s.step_count,
               'published': s.session.transport._frame - first}
        R['timing'].append(row)
        note(f'timing {row}')
        yield from stop()


def main():
    import addon_utils
    addon_utils.enable(MOD, default_set=True)
    bpy.context.preferences.view.show_splash = False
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
