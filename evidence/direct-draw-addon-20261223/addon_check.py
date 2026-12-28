"""Direct-draw checks of the installed add-on in stock Blender 5.2 or 5.3. DD_PHASE: main|big|quit."""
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
    want = f'Timeline frame {target}: ready'
    while True:
        redraw()
        yield 0.001
        s = sess()
        if not s.running:
            raise RuntimeError(f'run stopped while stepping: {s.last_error}')
        if s.timeline_status == want and not s._output_pending:
            break
        if time.time() > end:
            raise RuntimeError(f'frame {n} not reached: {s.timeline_status}')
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


def shoot(tag, modes=('POINTS', 'SPHERES', 'SSFR_LIQUID')):
    out = {}
    for mode in modes:
        scene().warp_sph.render_mode = mode
        yield from pause(0.6)
        out[mode] = yield from capture(f'{tag}_{mode}')
    scene().warp_sph.show_particles = False
    yield from pause(0.4)
    out['BG'] = yield from capture(f'{tag}_bg')
    scene().warp_sph.show_particles = True
    scene().warp_sph.render_mode = 'POINTS'
    yield from pause(0.3)
    return out


def image_diff(a, b, bg):
    if a.shape != b.shape or a.shape != bg.shape:
        return {'shape_mismatch': [a.shape, b.shape, bg.shape]}
    delta = np.abs(a[..., :3].astype(np.int16) - b[..., :3].astype(np.int16)).max(axis=2)
    lit_a = np.abs(a[..., :3].astype(np.int16) - bg[..., :3]).max(axis=2) > 8
    lit_b = np.abs(b[..., :3].astype(np.int16) - bg[..., :3]).max(axis=2) > 8
    lit = int(np.count_nonzero(lit_a | lit_b))
    return {'lit_direct': int(np.count_nonzero(lit_a)), 'lit_normal': int(np.count_nonzero(lit_b)),
            'differ_over_8': int(np.count_nonzero(delta > 8)), 'differ_over_32': int(np.count_nonzero(delta > 32)),
            'differ_frac_of_lit': round(float(np.count_nonzero(delta > 8)) / max(lit, 1), 4),
            'mean_abs': round(float(delta[lit_a | lit_b].mean()) if lit else 0.0, 3)}


class Watch:
    """Independent check that the buffer on screen is never handed out or changed by a step."""

    def __init__(self):
        self.counts = {'checks': 0, 'changed': 0, 'handed_out_shown': 0, 'acquired': 0}
        t = sess().session.handle._transport
        wp = add_on('sim_session').runtime.wp
        acquire, commit = t.acquire, t.commit
        held = {}

        def watched_acquire():
            shown = t._current
            array = acquire()
            if array is not None:
                self.counts['acquired'] += 1
                if shown is not None:
                    self.counts['handed_out_shown'] += int(array is shown.array)
                    wp.synchronize_device('cuda:0')
                    held['slot'], held['bytes'] = shown, shown.array.numpy().copy()
            return array

        def watched_commit(array):
            commit(array)
            slot = held.pop('slot', None)
            if slot is not None:
                wp.synchronize_device('cuda:0')
                self.counts['checks'] += 1
                self.counts['changed'] += int(held.pop('bytes').tobytes() != slot.array.numpy().tobytes())

        t.acquire, t.commit = watched_acquire, watched_commit

    def ok(self):
        c = self.counts
        return c['checks'] > 0 and not c['changed'] and not c['handed_out_shown']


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


# ------------------------------------------------------------------ phases
def parity(count, frames, modes, tag):
    """Same run direct and normal: solver state bit for bit, then pictures."""
    configure(True, count)
    info = yield from start()
    check(f'{tag}_direct_starts', info['direct'] and info['running'], **info)
    if not info['direct']:
        yield from stop()
        return None
    watch = Watch()
    t = time.time()
    yield from to_frame(frames)
    direct_s = time.time() - t
    a = snap()
    pics_a = yield from shoot(f'{tag}_direct', modes)
    s = sess()
    draws = s.session.handle._transport.draws
    check(f'{tag}_shown_never_written', watch.ok(), **watch.counts, draws=draws, waits=s.session.waits)
    end = yield from stop()
    check(f'{tag}_direct_stop', end['close'] == 'completed' and not end['left'] and clean(), **end)
    configure(False, count)
    info = yield from start()
    check(f'{tag}_normal_starts', info['running'] and not info['direct'], **info)
    t = time.time()
    yield from to_frame(frames)
    normal_s = time.time() - t
    b = snap()
    pics_b = yield from shoot(f'{tag}_normal', modes)
    yield from stop()
    result = same(a, b)
    check(f'{tag}_solver_bit_identical', result['all'], **result, direct_s=round(direct_s, 1),
          normal_s=round(normal_s, 1))
    for mode in modes:
        d = image_diff(pics_a[mode], pics_b[mode], pics_b['BG'])
        check(f'{tag}_picture_{mode}', d.get('lit_direct', 0) > 500 and d.get('differ_frac_of_lit', 1) < 0.15, **d)
    return b


def resize_reset_bake_window():
    configure(True, 100_000)
    info = yield from start()
    assert info['direct'], info
    yield from to_frame(5)
    scene().warp_sph.particle_count = 200_000
    yield from pause(1.5)
    s = sess()
    d = bool(getattr(s.session, 'is_direct', False))
    check('resize_keeps_direct', s.running and d and s.solver.num_particles == 200_000 and clean(),
          direct=d, count=s.solver.num_particles if s.solver else None, error=s.last_error, **states())
    yield from to_frame(5)
    px = yield from capture('after_resize')
    check('resize_draws', s.session.handle._transport.draws > 0, draws=s.session.handle._transport.draws,
          shape=list(px.shape))
    with ctx():
        result = bpy.ops.wm.warp_sph_reset()
    yield from pause(0.8)
    s = sess()
    d = bool(getattr(s.session, 'is_direct', False))
    check('reset_keeps_direct', s.running and d and clean(), op=str(result), direct=d, error=s.last_error)
    yield from to_frame(5)
    settings = scene().warp_sph
    settings.cache_dir, settings.bake_start, settings.bake_end = str(OUT / 'cache'), 1, 5
    with ctx():
        result = bpy.ops.wm.warp_sph_bake('EXEC_DEFAULT')
    s = sess()
    during = bool(getattr(s.session, 'is_direct', False))
    baking = s.bake is not None
    end = time.time() + 60
    while sess().bake is not None and time.time() < end:
        redraw()
        yield 0.02
    s = sess()
    check('bake_uses_normal_route', baking and not during and s.bake is None and clean(), op=str(result),
          during_direct=during, outcome=s.bake_result, error=s.last_error)
    with ctx():
        bpy.ops.wm.warp_sph_reset()
    yield from pause(0.8)
    s = sess()
    d = bool(getattr(s.session, 'is_direct', False))
    check('reset_after_bake_returns_to_direct', s.running and d and clean(), direct=d, error=s.last_error)
    yield from to_frame(5)
    end = yield from stop()
    check('stop_before_windows', end['close'] == 'completed' and clean(), **end)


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


def two_windows(direct):
    """A second window opened during a run, on either route."""
    tag = 'direct' if direct else 'normal'
    configure(direct, 100_000)
    info = yield from start()
    assert info['running'] and info['direct'] == direct, info
    yield from to_frame(5)
    second = yield from open_second_window()
    for mode in ('POINTS', 'SSFR_LIQUID'):
        scene().warp_sph.render_mode = mode
        yield from pause(0.6)
        got = {}
        for on in (True, False):
            scene().warp_sph.show_particles = on
            yield from pause(0.4)
            for where, win in (('owner', window()), ('second', second)):
                try:
                    got[where, on] = yield from capture(f'two_{tag}_{mode}_{where}_{int(on)}', win)
                except Exception:
                    got[where, on] = traceback.format_exc()[-200:]
        scene().warp_sph.show_particles = True
        pixels = {w: lit(got[w, True], got[w, False]) if not isinstance(got[w, True], str)
                  and not isinstance(got[w, False], str) else str(got[w, True])[-120:] for w in ('owner', 'second')}
        check(f'two_windows_{tag}_{mode}', isinstance(pixels['owner'], int) and pixels['owner'] > 500
              and clean() and sess().running, **pixels)
    scene().warp_sph.render_mode = 'POINTS'
    yield from to_frame(8)
    yield from close_window(second)
    check(f'two_windows_{tag}_closed', sess().running and clean(), error=sess().last_error)
    yield from stop()


def start_with_two_windows(direct):
    tag = 'direct' if direct else 'normal'
    second = yield from open_second_window()
    configure(direct, 100_000)
    info = yield from start()
    check(f'start_with_two_windows_{tag}', info['running'] and info['direct'] == direct
          and 'Readback' not in str(info['label']), **info, **states())
    yield from stop()
    yield from close_window(second)


def load_and_disable():
    configure(True, 100_000)
    info = yield from start()
    assert info['direct'], info
    yield from to_frame(3)
    # Load a file while running.
    path = str(OUT / 'scene.blend')
    bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
    old = sess()
    old_session = old.session
    with ctx():
        bpy.ops.wm.open_mainfile(filepath=path)
    yield from pause(2.0)
    check('file_load_while_running', not old.running and old_session.close_result == 'completed' and clean(),
          close=old_session.close_result, **states())
    configure(True, 100_000)
    info = yield from start()
    check('direct_after_file_load', info['direct'], **info)
    yield from to_frame(3)
    # Disable the add-on while running.
    running = sess()
    running_session = running.session
    import addon_utils
    addon_utils.disable(MOD, default_set=True)
    yield from pause(1.0)
    check('disable_while_running', not running.running and running_session.close_result == 'completed' and clean(),
          close=running_session.close_result, **states())
    addon_utils.enable(MOD, default_set=True)
    yield from pause(1.0)
    configure(True, 100_000)
    info = yield from start()
    check('direct_after_reenable', info['direct'], **info)
    yield from to_frame(3)
    end = yield from stop()
    check('stop_after_reenable', end['close'] == 'completed' and clean(), **end)


def build_emitter_scene():
    for obj in list(scene().objects):
        bpy.data.objects.remove(obj)
    with ctx():
        bpy.ops.object.warp_sph_add_fluid_scene()
        bpy.ops.mesh.primitive_plane_add(size=0.4, location=(0.5, 0.0, 1.6))
    plane = bpy.context.view_layer.objects.active
    add_on('addon')._assign_role(plane, 'EMITTER')
    w = plane.warp_sph
    w.emit_rate = 20000.0
    w.emit_frame_start, w.emit_frame_end = 1, 250
    s = scene().warp_sph
    s.particle_spacing = 0.02
    s.max_particles = 200_000
    s.render_mode = 'POINTS'


def emitter():
    build_emitter_scene()
    scene().warp_sph.use_direct_draw = True
    info = yield from start()
    check('emitter_direct_starts', info['direct'], **info)
    first = int(sess().solver.active_count)
    watch = Watch()
    yield from to_frame(30)
    a = snap()
    check('emitter_emits', a['active'] > first, first=first, after=a['active'])
    check('emitter_shown_never_written', watch.ok(), **watch.counts)
    pics_a = yield from shoot('emitter_direct', ('POINTS',))
    end = yield from stop()
    check('emitter_stop', end['close'] == 'completed' and clean(), **end)
    scene().warp_sph.use_direct_draw = False
    info = yield from start()
    yield from to_frame(30)
    before_emit = int(sess().solver.active_count)
    pics_b = yield from shoot('emitter_normal', ('POINTS',))
    b = snap(emit_ahead=True)
    yield from stop()
    result = same(a, b)
    check('emitter_solver_bit_identical', result['all'], **result, normal_before_emit=before_emit)
    d = image_diff(pics_a['POINTS'], pics_b['POINTS'], pics_b['BG'])
    check('emitter_picture_POINTS', d.get('lit_direct', 0) > 500 and d.get('differ_frac_of_lit', 1) < 0.15, **d)


def forced_drop(reference):
    """Break direct draw mid-run: the run must continue on the normal route from the same state."""
    for obj in list(scene().objects):
        bpy.data.objects.remove(obj)
    configure(True, 100_000)
    info = yield from start()
    check('drop_direct_starts', info['direct'], **info)
    yield from to_frame(10)
    session = sess().session
    seam = session.handle._transport._seam

    def broken(*_args):
        raise RuntimeError('forced failure for this test')

    seam.draw = broken
    yield from pause(1.5)
    s = sess()
    d = bool(getattr(s.session, 'is_direct', False))
    check('drop_falls_back', s.running and not d and session.close_result == 'completed' and clean(),
          direct=d, reason=getattr(s.session, 'reason', ''), close=session.close_result, **states())
    del seam.draw
    yield from to_frame(30)
    result = same(snap(), reference)
    check('drop_kept_simulation', result['all'], **result)
    px = yield from capture('after_drop')
    end = yield from stop()
    check('drop_stop', clean() and not end['left'], shape=list(px.shape), **end)
    info = yield from start()
    check('start_after_drop_uses_normal', info['running'] and not info['direct'] and 'Direct draw off' in info['reason'],
          **info)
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
    if PHASE == 'main':
        reference = yield from guard('parity', parity(100_000, 30, ('POINTS', 'SPHERES', 'SSFR_LIQUID'), 'demo'))
        yield from guard('emitter', emitter())
        for obj in list(scene().objects):
            bpy.data.objects.remove(obj)
        yield from guard('lifecycle', resize_reset_bake_window())
        yield from guard('load_disable', load_and_disable())
        yield from guard('two_direct', two_windows(True))
        yield from guard('two_normal', two_windows(False))
        yield from guard('start_two_normal', start_with_two_windows(False))
        yield from guard('start_two_direct', start_with_two_windows(True))
        if reference is not None:
            yield from guard('drop', forced_drop(reference))
    elif PHASE == 'big':
        yield from guard('big', parity(4_000_000, 3, ('POINTS', 'SSFR_LIQUID'), 'big'))
    else:  # quit while a direct run is active
        configure(True, 100_000)
        info = yield from start()
        check('quit_direct_starts', info['direct'], **info)
        yield from to_frame(5)
        s = sess().session
        import atexit
        atexit.register(lambda: (OUT / 'at_exit.txt').write_text(json.dumps(
            {'close': s.close_result, **states()})))
        R['status'] = 'QUITTING'
        save()
        with ctx():
            bpy.ops.wm.quit_blender()
        return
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
