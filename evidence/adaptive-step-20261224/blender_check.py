# ruff: noqa: F821
"""Adaptive Time Step in the installed add-on: same clock, repeatable, live switch, direct draw, bake. Speed: pace_check.py.

DD_HELPERS: evidence/several-windows-20261224/windows_check.py. Vulkan, one window."""
import hashlib
import os
from pathlib import Path

exec(Path(os.environ['DD_HELPERS']).read_text().split('\nOPEN = {')[0])

COUNT = 100_000


def to_frame(n, timeout=90.0):
    """The helpers' version waits for the status text, which says 'ready' for one tick only, then 'Paused'."""
    target = sess().start_frame + n
    scene().frame_set(target)
    end = time.time() + timeout
    while True:
        redraw()
        yield 0.001
        s = sess()
        if not s.running:
            raise RuntimeError(f'run stopped while stepping: {s.last_error}')
        if (s._timeline_target == target and not s._timeline_seek_pending and not s._output_pending
                and s._timeline_elapsed + 1e-6 >= n / 24):
            break
        if time.time() > end:
            raise RuntimeError(f'frame {n} not reached: {s.timeline_status}')
    yield from pause(0.4)


def set_up(direct, adaptive, count=COUNT):
    configure(direct, count)
    scene().warp_sph.adaptive_step = adaptive


def digest():
    state = snap()
    return {k: hashlib.sha256(state[k].tobytes()).hexdigest()[:16] for k in ('pos', 'vel', 'pid')}


def run(direct, adaptive, frames=20, count=COUNT):
    set_up(direct, adaptive, count)
    info = yield from start()
    assert info['running'] and 'Readback' not in str(info['label']), info
    t = time.perf_counter()
    yield from to_frame(frames)
    s = sess()
    return {'seconds': time.perf_counter() - t - 0.4, 'calls': s.step_count, 'time': s.solver.sim_time,
            'clock': s._timeline_elapsed, 'dt': s.solver.dt, 'fixed_dt': s.solver.fixed_dt,
            'graphs': len(s.solver.follower.graphs) if s.solver.follower else 1, 'direct': info['direct']}


def on_time(r, frames=20):
    """The simulation reached the frame, overshooting by less than one call."""
    due = frames / 24
    return abs(r['time'] - r['clock']) < 1e-6 and due - 1e-9 <= r['time'] < due + 1.751 * 2 * r['fixed_dt']


def ended(name):
    result = yield from stop()
    check(name, result['close'] == 'completed' and clean(), **result)


def live_checks():
    scene().render.fps, scene().render.fps_base = 24, 1.0
    fixed = yield from run(False, False)
    fixed_state = digest()
    yield from capture('fixed_frame_20')
    check('fixed_on_time', on_time(fixed) and fixed['dt'] == fixed['fixed_dt'], **fixed)
    yield from ended('fixed_stop')

    first = yield from run(False, True)
    first_state = digest()
    yield from capture('adaptive_frame_20')
    check('adaptive_on_time', on_time(first), **first)
    check('adaptive_needs_fewer_calls', first['calls'] < 0.9 * fixed['calls'], fixed=fixed['calls'],
          adaptive=first['calls'])
    scene().frame_set(sess().start_frame + 5)  # backwards: replays from the start
    yield from pause(0.5)
    yield from to_frame(20)
    check('rewind_repeats_exactly', digest() == first_state, first=first_state, again=digest())
    scene().warp_sph.adaptive_step = False
    yield from to_frame(22)
    s = sess()
    check('switched_off_live', s.running and not s.solver.adaptive_step and s.solver.dt == s.solver.fixed_dt)
    scene().warp_sph.adaptive_step = True
    yield from to_frame(26)
    s = sess()
    check('switched_on_live', s.running and s.solver.adaptive_step and s.solver.dt != s.solver.fixed_dt, dt=s.solver.dt)
    scene().warp_sph.substeps = 4
    yield from to_frame(30)
    s = sess()
    check('substeps_changed_live', s.running and abs(s.solver.sim_time - s._timeline_elapsed) < 1e-6
          and s._timeline_elapsed >= 30 / 24 - 1e-9, clock=s._timeline_elapsed)
    scene().warp_sph.substeps = 2
    yield from ended('adaptive_stop')
    again = yield from run(False, False)
    check('fixed_unchanged_afterwards', digest() == fixed_state and again['calls'] == fixed['calls'])
    yield from ended('fixed_again_stop')
    return first_state


def direct_checks(normal_state):
    """Direct draw computes into buffers that take turns: one captured graph per buffer and step size."""
    set_up(True, True)
    r = yield from run(True, True)
    state = snap()
    # Direct draw places the next emitted particles early; this demo has no emitters, so the states match as they are.
    got = {k: hashlib.sha256(state[k].tobytes()).hexdigest()[:16] for k in ('pos', 'vel', 'pid')}
    check('direct_equals_normal', r['direct'] and got == normal_state, **r)
    yield from ended('direct_stop')


def bake_check():
    import tempfile
    s = scene().warp_sph
    set_up(False, True)
    s.cache_dir = tempfile.mkdtemp(prefix='adaptive_', dir=str(OUT))
    s.bake_start, s.bake_end = 1, 5
    yield from start()
    with ctx():
        bpy.ops.wm.warp_sph_bake('EXEC_DEFAULT')
    dt = (sess().solver.dt, sess().solver.fixed_dt, sess().solver.adaptive_step)  # at once: the bake is short
    note(f'bake running at sample: {sess().bake is not None}')
    end = time.time() + 60
    while sess().bake is not None and time.time() < end:
        redraw()
        yield 0.02
    check('bake_uses_the_fixed_step', 'Baked frames 1-5' in str(sess().bake_result) and dt[0] == dt[1] and not dt[2],
          result=sess().bake_result, dt=dt)
    yield from pause(0.5)
    yield from ended('bake_stop')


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
    state = yield from guard('live', live_checks())
    yield from guard('direct', direct_checks(state))
    yield from guard('bake', bake_check())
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
