"""Start, run and stop the installed add-on while other Blender windows are open.

DD_PHASE: new (every check must pass) | old (the same checks on a build without the fix, to show what it fixes).
Helpers are taken from evidence/direct-draw-addon-20261223/addon_check.py."""
import importlib
import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path

OUT = Path(os.environ['DD_OUT'])
PHASE = os.environ['DD_PHASE']
HARD = time.time() + float(os.environ['DD_TIMEOUT'])
threading.Thread(target=lambda: (time.sleep(max(1.0, HARD - time.time())), os._exit(9)), daemon=True).start()
T0 = time.time()
R = {'phase': PHASE, 'status': 'STARTED', 'checks': {}, 'log': []}


def save():
    (OUT / 'result.json').write_text(json.dumps(R, indent=1, default=str))


def note(msg):
    R['log'].append([round(time.time() - T0, 2), msg])
    print('DD', R['log'][-1], flush=True)
    save()


def check(name, ok, **info):
    R['checks'][name] = {'ok': bool(ok), **info}
    note(f'{"PASS" if ok else "FAIL"} {name} {info}')


import bpy  # noqa: E402
import gpu  # noqa: E402
import numpy as np  # noqa: E402

MOD = 'bl_ext.user_default.warp_sph_realtime'
assert bpy.app.version[:2] in ((5, 2), (5, 3)), bpy.app.version_string


def add_on(name):
    return importlib.import_module(f'{MOD}.{name}')


def window():
    return bpy.context.window_manager.windows[0]


def ctx(win=None):
    win = win or window()
    area = next(a for a in win.screen.areas if a.type == 'VIEW_3D')
    region = next(r for r in area.regions if r.type == 'WINDOW')
    return bpy.context.temp_override(window=win, area=area, region=region)


def scene():
    return window().scene


def sess():
    return add_on('sim_session').get(scene())


def redraw():
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()


def pause(seconds):
    end = time.time() + seconds
    while time.time() < end:
        redraw()
        yield 0.02


def states():
    out = {'addon_restart': '', 'addon_quarantine': 0, 'sdk_restart': ''}
    mod = sys.modules.get(f'{MOD}.render.transport')
    if mod:
        s = mod.process_state()
        out['addon_restart'], out['addon_quarantine'] = s.restart_required, len(s.quarantine)
    sdk = sys.modules.get('blender_vulkan_interop._impl.transport')
    if sdk:
        out['sdk_restart'] = sdk.process_state().restart_required
    return out


def clean():
    s = states()
    return not s['addon_restart'] and not s['sdk_restart'] and not s['addon_quarantine']


def configure(direct, count, mode='POINTS'):
    s = scene().warp_sph
    s.scene_source = 'DEMO'
    s.demo_scene = 'DOUBLE_DAM_PILLARS'
    s.particle_count = count
    s.render_mode = mode
    s.use_direct_draw = direct
    s.show_particles = True


def start():
    with ctx():
        result = bpy.ops.wm.warp_sph_start()
    yield from pause(0.3)
    s = sess()
    session = s.session
    info = {'op': str(result), 'running': s.running, 'direct': bool(getattr(session, 'is_direct', False)),
            'label': getattr(session, 'label', None), 'reason': getattr(session, 'reason', ''),
            'error': s.last_error}
    note(f'start {info}')
    return info


def stop():
    s = sess()
    with ctx():
        bpy.ops.wm.warp_sph_stop()
    end = time.time() + 10
    while (s.session is not None or s.solver is not None) and time.time() < end:
        redraw()
        yield 0.02
    yield from pause(0.2)
    return {'close': s.last_close, 'left': s.session is not None, **states()}


def to_frame(n, timeout=90.0):
    s = sess()
    target = s.start_frame + n
    scene().frame_set(target)
    end = time.time() + timeout
    while True:
        s = sess()
        if not s.running:
            raise RuntimeError(f'run stopped while stepping: {s.last_error}')
        due = n / s._timeline_fps
        if (s._timeline_target == target and not s._timeline_seek_pending
                and s._timeline_elapsed + 1e-6 >= due and not s._output_pending):
            break
        if time.time() > end:
            raise RuntimeError(f'frame {n} not reached: {s.timeline_status}')
        redraw()
        yield 0.001
    yield from pause(0.4)


def snap(emit_ahead=False):
    s = sess().solver
    wp = add_on('sim_session').runtime.wp
    wp.synchronize_device('cuda:0')
    if emit_ahead:  # direct draw places the next particles early; do the same on the normal solver
        s._emit()
        wp.synchronize_device('cuda:0')
    return {'pos': s.pos_sim.numpy().copy(), 'vel': s.vel.numpy().copy(), 'pid': s.pid.numpy().copy(),
            'active': int(s.active_count), 'time': float(s.sim_time)}


def same(a, b):
    out = {k: a[k].tobytes() == b[k].tobytes() for k in ('pos', 'vel', 'pid')}
    out['active'] = (a['active'], b['active'])
    out['all'] = all(out[k] for k in ('pos', 'vel', 'pid')) and a['active'] == b['active']
    return out


def capture(name, win=None, save_png=True):
    win = win or window()
    pointer = win.as_pointer()
    box = {}

    def cb():
        if box or bpy.context.window.as_pointer() != pointer:
            return
        try:
            v = gpu.state.viewport_get()
            buf = gpu.state.active_framebuffer_get().read_color(v[0], v[1], v[2], v[3], 4, 0, 'UBYTE')
            buf.dimensions = v[2] * v[3] * 4
            box['px'] = np.array(buf, dtype=np.uint8).reshape(v[3], v[2], 4)
            box['viewport'] = [int(x) for x in v]
        except Exception:
            box['error'] = traceback.format_exc()

    handle = bpy.types.SpaceView3D.draw_handler_add(cb, (), 'WINDOW', 'POST_VIEW')
    try:
        end = time.time() + 8
        while not box:
            redraw()
            yield 0.02
            if time.time() > end:
                raise RuntimeError('capture draw never ran')
    finally:
        bpy.types.SpaceView3D.draw_handler_remove(handle, 'WINDOW')
    if 'error' in box:
        raise RuntimeError(box['error'])
    px = box['px']
    if save_png:
        img = bpy.data.images.new(name, px.shape[1], px.shape[0], alpha=True)
        flat = (px.astype(np.float32) / 255.0)
        flat[..., 3] = 1.0
        img.pixels.foreach_set(flat.ravel())
        img.filepath_raw = str(OUT / f'{name}.png')
        img.file_format = 'PNG'
        img.save()
        bpy.data.images.remove(img)
    return px


def guard(name, gen):
    try:
        return (yield from gen)
    except Exception:
        check(name, False, error=traceback.format_exc()[-1500:])
        try:
            yield from stop()
        except Exception:
            note(traceback.format_exc()[-800:])
        return None


def lit(a, b):
    return int(np.count_nonzero(np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2) > 8))


def open_second_window():
    before = {w.as_pointer() for w in bpy.context.window_manager.windows}
    with ctx():
        bpy.ops.wm.window_new()
    yield from pause(1.2)
    extra = [w for w in bpy.context.window_manager.windows if w.as_pointer() not in before]
    assert extra, 'no second window'
    return extra[0]


def close_window(win):
    with bpy.context.temp_override(window=win):
        bpy.ops.wm.window_close()
    yield from pause(0.8)


def open_preferences():
    before = {w.as_pointer() for w in bpy.context.window_manager.windows}
    with ctx():
        bpy.ops.screen.userpref_show('INVOKE_DEFAULT')
    yield from pause(1.2)
    extra = [w for w in bpy.context.window_manager.windows if w.as_pointer() not in before]
    assert extra, 'no Preferences window'
    return extra[0]


OPEN = {'viewport': open_second_window, 'preferences': open_preferences}


def native():
    """The transport's own view of Blender, to record which window held the GPU context."""
    session = sess().session
    transport = getattr(getattr(session, 'handle', None), '_transport', None) or session.transport
    return getattr(transport, '_n', None)


def holder(n):
    if n is None:
        return 'unknown (CPU copy)'
    active = n.active_context()
    owner = window().as_pointer()
    names = {n.window_context(w): 'owner' if w == owner else 'other' for w in n.live_windows()}
    return names.get(active, 'none of the windows')


def let_other_draw_last(other):
    """Redraw only the other window, so that it is the one holding Blender's GPU context."""
    for _ in range(4):
        for area in other.screen.areas:
            area.tag_redraw()
        yield 0.03


def route(info):
    return info['running'] and 'Readback' not in str(info['label'])


def session_run(tag, direct, opener):
    """Open the other window first, then start, step, reset, resize, stop, start again."""
    other = yield from opener()
    configure(direct, 100_000)
    yield from let_other_draw_last(other)
    info = yield from start()
    check(f'{tag}_start', route(info) and info['direct'] == direct and clean(), held_by=holder(native()), **info)
    yield from to_frame(10)
    result = snap()
    scene().warp_sph.show_particles = False
    yield from pause(0.4)
    off = yield from capture(f'{tag}_off', save_png=False)
    scene().warp_sph.show_particles = True
    yield from pause(0.4)
    on = yield from capture(f'{tag}_on')
    check(f'{tag}_draws_in_owner', lit(on, off) > 500 and clean(), pixels=lit(on, off))
    t = getattr(sess().session, 'transport', None)
    uploads = {k: getattr(t, k, None) for k in ('uploads', 'timer_uploads', 'drops')}
    simulated = sess().solver.sim_time
    with ctx():
        ran = bpy.ops.wm.warp_sph_reset()
    yield from pause(0.6)
    s = sess()  # before the next frame change, which can reset the run by itself
    check(f'{tag}_reset', ran == {'FINISHED'} and s.running and s.solver.sim_time < simulated
          and s.session.transport.capabilities().zero_copy and clean(),
          result=sorted(ran), simulated=(simulated, s.solver.sim_time), **uploads)
    yield from to_frame(3)
    s = sess()
    check(f'{tag}_steps_after_reset', s.running and s.solver.sim_time > 0
          and s.session.transport.capabilities().zero_copy and clean())
    yield from let_other_draw_last(other)
    scene().warp_sph.particle_count = 150_000
    yield from pause(1.5)
    s = sess()
    check(f'{tag}_resize', s.running and s.solver.num_particles == 150_000
          and s.session.transport.capabilities().zero_copy and clean(), error=s.last_error)
    yield from let_other_draw_last(other)
    held = holder(native())
    end = yield from stop()
    s = sess()
    check(f'{tag}_stop', end['close'] == 'completed' and clean() and not s.interop_unavailable, held_by=held,
          no_copy_blocked=s.interop_unavailable, **end)
    configure(direct, 100_000)
    info = yield from start()
    check(f'{tag}_start_again', route(info) and info['direct'] == direct and clean(), **info)
    yield from to_frame(3)
    yield from stop()
    yield from close_window(other)
    return result


def opened_during_run(direct):
    """The other window opens after Start and is still open at Stop."""
    tag = f"{'direct' if direct else 'normal'}_opened_later"
    configure(direct, 100_000)
    info = yield from start()
    assert route(info), info
    yield from to_frame(3)
    other = yield from open_preferences()
    yield from to_frame(6)
    yield from let_other_draw_last(other)
    held = holder(native())
    end = yield from stop()
    s = sess()
    check(f'{tag}_stop', end['close'] == 'completed' and clean() and not s.interop_unavailable, held_by=held,
          no_copy_blocked=s.interop_unavailable, **end)
    info = yield from start()
    check(f'{tag}_start_again', route(info), **info)
    yield from stop()
    yield from close_window(other)


def reference():
    configure(False, 100_000)
    info = yield from start()
    assert route(info), info
    yield from to_frame(10)
    result = snap()
    end = yield from stop()
    check('one_window', end['close'] == 'completed' and clean(), **end)
    return result


def disable_from_preferences(direct):
    """Turning the add-on off happens in the Preferences window, so that window is the current one."""
    import addon_utils
    tag = f"{'direct' if direct else 'normal'}_disable_from_preferences"
    configure(direct, 100_000)
    info = yield from start()
    assert route(info), info
    yield from to_frame(3)
    other = yield from open_preferences()
    running = sess()
    session = running.session
    yield from let_other_draw_last(other)
    held = holder(native())
    with bpy.context.temp_override(window=other, area=other.screen.areas[0]):
        addon_utils.disable(MOD, default_set=True)
    result = session.close_result
    yield from pause(0.8)
    check(tag, result == 'completed' and not running.running and clean(), close=result, held_by=held, **states())
    yield from close_window(other)
    addon_utils.enable(MOD, default_set=True)
    yield from pause(0.8)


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
    if PHASE == 'old':  # one case per run: the first failure turns the no-copy route off until Blender restarts
        yield from guard('opened_later', opened_during_run(False))
    else:
        ref = yield from guard('reference', reference())
        for direct in (False, True):
            for name, opener in OPEN.items():
                tag = f"{'direct' if direct else 'normal'}_{name}"
                got = yield from guard(tag, session_run(tag, direct, opener))
                if ref is not None and got is not None:
                    result = same(got, ref)
                    check(f'{tag}_same_simulation', result['all'], **result)
            yield from guard('opened_later', opened_during_run(direct))
            yield from guard('disable', disable_from_preferences(direct))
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
