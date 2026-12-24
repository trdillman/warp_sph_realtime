# ruff: noqa: F821
"""Where the time goes in a 1M live run: solver work, or the way steps and drawing take turns on the GPU?

Same demo, same simulated second. Varied one at a time: the time step (fixed / adaptive), whether the script asks for
a redraw every millisecond (blender_check.py does; the add-on itself redraws only for a new frame), and whether the
CPU waits for the GPU after each solver call. DD_HELPERS as in blender_check.py.
DD_PHASE: why (those comparisons, one simulated second) | new (fixed against adaptive over three seconds)."""
import os
from pathlib import Path

exec(Path(os.environ['DD_HELPERS']).read_text().split('\nOPEN = {')[0])

RUNS = [  # name, adaptive, extra redraws, CPU waits after each call
    ('fixed', False, False, False),
    ('adaptive', True, False, False),
    ('adaptive_again', True, False, False),
    ('fixed_again', False, False, False),
] if PHASE == 'new' else [
    ('fixed', False, False, False),
    ('fixed_redraws', False, True, False),
    ('fixed_waits', False, False, True),
    ('adaptive', True, False, False),
    ('adaptive_redraws', True, True, False),
    ('fixed_again', False, False, False),
]
FRAMES = 72 if PHASE == 'new' else 24


def one(name, adaptive, spam, wait):
    configure(False, 1_000_000)
    scene().warp_sph.adaptive_step = adaptive
    info = yield from start()
    assert info['running'] and 'Readback' not in str(info['label']), info
    s = sess()
    wp = add_on('sim_session').runtime.wp
    solver, session = s.solver, s.session
    draws, calls, ticks = [], [], []
    first = session.transport._frame  # publications so far
    step, tick = solver.step, session.tick

    def timed_step(out, **kw):
        t = time.perf_counter()
        step(out, **kw)
        if wait:
            wp.synchronize_device('cuda:0')
        calls.append(time.perf_counter() - t)

    def timed_tick(produce, *more):
        t = time.perf_counter()
        result = tick(produce, *more)
        ticks.append(time.perf_counter() - t)
        return result

    solver.step, session.tick = timed_step, timed_tick
    handle = bpy.types.SpaceView3D.draw_handler_add(lambda: draws.append(1), (), 'WINDOW', 'POST_VIEW')
    target = s.start_frame + FRAMES
    begin = time.perf_counter()
    scene().frame_set(target)
    end = time.time() + 60
    # Not the status text: it says 'ready' for one tick only, then 'Paused'.
    while s._timeline_seek_pending or s._timeline_elapsed + 1e-6 < FRAMES / 24 or s._output_pending:
        if not s.running or time.time() > end:
            raise RuntimeError(f'{name}: {s.last_error} {s.timeline_status}')
        if spam:
            redraw()
        yield 0.001
    wp.synchronize_device('cuda:0')
    seconds = time.perf_counter() - begin
    bpy.types.SpaceView3D.draw_handler_remove(handle, 'WINDOW')
    del solver.step, session.tick
    count, drawn, published = len(calls), len(draws), session.transport._frame - first

    # The same solver from here on, with nothing drawn: what a call costs by itself.
    out = wp.zeros(solver.num_particles, dtype=wp.vec3, device='cuda:0')
    solver.step(out)
    wp.synchronize_device('cuda:0')
    t = time.perf_counter()
    for _ in range(60):
        solver.step(out)
    wp.synchronize_device('cuda:0')
    alone = (time.perf_counter() - t) / 60
    R.setdefault('runs', []).append({
        'run': name, 'seconds': round(seconds, 3), 'calls': count, 'ms_per_call': round(1e3 * seconds / count, 3),
        'ms_per_call_alone': round(1e3 * alone, 3), 'cpu_ms_per_call': round(1e3 * sum(calls) / count, 3),
        'cpu_seconds_in_tick': round(sum(ticks), 3), 'ticks': len(ticks), 'longest_tick_ms': round(1e3 * max(ticks), 1),
        'published': published,
        'calls_per_publish': round(count / published, 2), 'draws': drawn})
    note(f"run {R['runs'][-1]}")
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
    scene().render.fps, scene().render.fps_base = 24, 1.0
    note(f'gpu {gpu.platform.renderer_get()} {gpu.platform.backend_type_get()} {bpy.app.build_hash}')
    for run in RUNS:
        yield from one(*run)
    R['status'] = 'PASS' if clean() and len(R['runs']) == len(RUNS) else 'FAIL'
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
