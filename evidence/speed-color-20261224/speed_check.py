# ruff: noqa: F821
"""Check Color By > Speed in the installed add-on.

DD_PHASE: base (a build without the feature: saves reference pictures and particle state) | new (Vulkan) |
shared (only the shared SDK output) | gl.
DD_BASE: output folder of the base run. DD_HELPERS: evidence/several-windows-20261224/windows_check.py."""
import hashlib
import os
from pathlib import Path

exec(Path(os.environ['DD_HELPERS']).read_text().split('\nOPEN = {')[0])

BASE = Path(os.environ.get('DD_BASE') or OUT)
RAMP = np.array([(0.02, 0.10, 0.45), (0.05, 0.60, 0.95), (1.0, 1.0, 1.0)])
COUNT = 100_000


def look(mode, color_by=None, speed_max=None):
    s = scene().warp_sph
    s.render_mode = mode
    if color_by:
        s.color_by = color_by
    if speed_max:
        s.speed_max = speed_max
    yield from pause(0.4)


def texels():
    """The drawn texture, read back inside a viewport draw (test only; the add-on never reads it)."""
    box = {}

    def cb():
        if box:
            return
        try:
            frame = sess().session.transport.positions_texture()
            data = frame.texture.read()
            data.dimensions = frame.width * frame.height * 4
            box['data'] = np.array(data, dtype=np.float32).reshape(-1, 4)[:frame.count]
        except Exception:
            box['error'] = traceback.format_exc()

    handle = bpy.types.SpaceView3D.draw_handler_add(cb, (), 'WINDOW', 'POST_VIEW')
    try:
        end = time.time() + 8
        while not box and time.time() < end:
            redraw()
            yield 0.02
    finally:
        bpy.types.SpaceView3D.draw_handler_remove(handle, 'WINDOW')
    if 'data' not in box:
        raise RuntimeError(box.get('error', 'texture draw never ran'))
    return box['data']


def check_texture(name):
    """Every texel holds its own particle's position and speed, as the solver has them."""
    got = yield from texels()
    solver, state = sess().solver, snap()
    n = state['active']
    speed = np.linalg.norm(state['vel'][:n].astype(np.float64), axis=1)
    where = state['pos'][:n] * np.float32(1.0 / solver.unit_scale)
    off = float(np.abs(got[:n, 3] - speed).max())
    check(name, n > 0 and speed.max() > 0.5 and off < 1e-4 * max(1.0, speed.max())
          and np.allclose(got[:n, :3], where, atol=1e-6), particles=n, fastest=float(speed.max()),
          median=float(np.median(speed)), largest_error=off, label=sess().session.label)
    return speed


def particle_pixels(on, off):
    changed = np.abs(on.astype(np.int16) - off.astype(np.int16)).max(axis=2) > 8
    return on[changed][:, :3].astype(np.float64) / 255.0


def off_ramp(px):
    """Distance of each pixel from the blue-cyan-white ramp, in the encoding the viewport uses."""
    t = np.linspace(0.0, 1.0, 1025)
    ramp = np.stack([np.interp(t, (0.0, 0.5, 1.0), RAMP[:, c]) for c in range(3)], axis=1)
    srgb = np.where(ramp <= 0.0031308, ramp * 12.92, 1.055 * ramp ** (1 / 2.4) - 0.055)
    best = None
    for name, curve in (('linear', ramp), ('srgb', srgb)):
        d = np.empty(len(px))
        at = np.empty(len(px))
        for i in range(0, len(px), 4096):
            gap = np.abs(px[i:i + 4096, None] - curve[None]).max(axis=2)
            at[i:i + 4096], d[i:i + 4096] = t[gap.argmin(axis=1)], gap.min(axis=1)
        if best is None or np.median(d) < np.median(best[1]):
            best = (name, d, at)
    return best


def pictures(prefix):
    out = {}
    scene().warp_sph.show_particles = False
    yield from pause(0.4)
    out['off'] = yield from capture(f'{prefix}_off', save_png=False)
    scene().warp_sph.show_particles = True
    for mode in ('POINTS', 'SPHERES', 'SSFR_LIQUID'):
        yield from look(mode)
        out[mode] = yield from capture(f'{prefix}_{mode}')
    return out


def state_hash(state):
    return {k: hashlib.sha256(state[k].tobytes()).hexdigest() for k in ('pos', 'vel', 'pid')}


def base_run():
    configure(False, COUNT)
    info = yield from start()
    check('start', route(info), **info)
    yield from to_frame(12)
    shots = yield from pictures('base')
    np.savez(OUT / 'pictures.npz', **shots)
    (OUT / 'state.json').write_text(json.dumps(state_hash(snap())))
    check('stop', (yield from stop())['close'] == 'completed' and clean())


def route(info):
    return info['running'] and 'Readback' not in str(info['label'])


def speed_pictures(prefix, off):
    """White at 1000 m/s: all blue. White at 0.01 m/s: all white. In between: on the ramp, many shades."""
    yield from look('POINTS', 'SPEED', 1000.0)
    space, far, at = off_ramp(particle_pixels((yield from capture(f'{prefix}_slow')), off))
    check(f'{prefix}_all_slow_is_blue', len(far) > 500 and np.mean(far < 0.02) > 0.98 and np.percentile(at, 99) < 0.05,
          pixels=len(far), on_ramp=float(np.mean(far < 0.02)), encoding=space)
    yield from look('POINTS', 'SPEED', 0.01)
    space, far, at = off_ramp(particle_pixels((yield from capture(f'{prefix}_fast')), off))
    check(f'{prefix}_all_fast_is_white', len(far) > 500 and np.mean(at > 0.98) > 0.9, white=float(np.mean(at > 0.98)))
    yield from look('POINTS', 'SPEED', 4.0)
    space, far, at = off_ramp(particle_pixels((yield from capture(f'{prefix}_speed_POINTS')), off))
    check(f'{prefix}_shades', np.mean(far < 0.02) > 0.98 and np.ptp(np.percentile(at, (2, 98))) > 0.1,
          on_ramp=float(np.mean(far < 0.02)), encoding=space, spread=np.percentile(at, (2, 50, 98)).tolist())
    yield from look('SPHERES', 'SPEED', 4.0)
    yield from capture(f'{prefix}_speed_SPHERES')


def new_run():
    configure(False, COUNT)
    info = yield from start()
    check('start', route(info) and sess().shows_speed, **info)
    yield from to_frame(12)
    shots = yield from pictures('new')
    ref = np.load(BASE / 'pictures.npz')
    for mode, px in shots.items():
        d = np.abs(px.astype(np.int16) - ref[mode].astype(np.int16)).max(axis=2)
        check(f'one_color_picture_unchanged_{mode}', np.count_nonzero(d) == 0, pixels=int(np.count_nonzero(d)),
              largest=int(d.max()))
    check('simulation_unchanged', state_hash(snap()) == json.loads((BASE / 'state.json').read_text()))
    yield from check_texture('texture_holds_speed')
    yield from speed_pictures('new', shots['off'])
    yield from to_frame(16)
    yield from check_texture('texture_follows_the_next_frames')
    with ctx():
        bpy.ops.wm.warp_sph_reset()
    yield from pause(0.6)
    got = yield from texels()
    state = snap()
    now = np.linalg.norm(state['vel'][:state['active']], axis=1)
    check('texture_after_reset', np.allclose(got[:len(now), 3], now, atol=1e-4), fastest=float(now.max()),
          shown=float(got[:len(now), 3].max()))
    scene().warp_sph.particle_count = 150_000
    yield from pause(1.5)
    yield from to_frame(12)
    yield from check_texture('texture_after_resize')
    check('stop', (yield from stop())['close'] == 'completed' and clean())


def direct_run():
    """Direct draw has positions only: Speed is chosen, one color is drawn."""
    configure(True, COUNT)
    yield from look('POINTS', 'SINGLE')
    info = yield from start()
    check('direct_start', info['direct'] and not sess().shows_speed, **info)
    yield from to_frame(12)
    one = yield from capture('direct_one', save_png=False)
    yield from look('POINTS', 'SPEED', 4.0)
    two = yield from capture('direct_speed', save_png=False)
    check('direct_keeps_one_color', lit(one, two) == 0, pixels=lit(one, two))
    check('direct_stop', (yield from stop())['close'] == 'completed' and clean())


def shared_run():
    """The shared SDK output has no speeds either: Speed is chosen, one color is drawn."""
    configure(False, COUNT)
    yield from look('POINTS', 'SINGLE')
    scene().warp_sph.use_shared_sdk = True
    try:
        info = yield from start()
        check('shared_start', info['running'] and getattr(sess().session, 'is_shared_sdk', False)
              and not sess().shows_speed, **info)
        yield from to_frame(12)
        scene().warp_sph.show_particles = False
        yield from pause(0.4)
        off = yield from capture('shared_off', save_png=False)
        scene().warp_sph.show_particles = True
        for mode in ('POINTS', 'SPHERES'):
            yield from look(mode, 'SINGLE')
            one = yield from capture(f'shared_one_{mode}')
            yield from look(mode, 'SPEED', 4.0)
            two = yield from capture(f'shared_speed_{mode}')
            check(f'shared_keeps_one_color_{mode}', lit(one, off) > 500 and lit(one, two) == 0,
                  particles=lit(one, off), pixels=lit(one, two))
        check('shared_stop', (yield from stop())['close'] == 'completed' and clean())
    finally:
        scene().warp_sph.use_shared_sdk = False


def cpu_copy_run():
    s = sess()
    s.interop_unavailable = 'speed check: CPU copy on purpose'
    try:
        configure(False, COUNT)
        info = yield from start()
        check('cpu_copy_start', info['running'] and 'Readback' in info['label'], **info)
        yield from to_frame(12)
        yield from check_texture('cpu_copy_holds_speed')
        yield from stop()
    finally:
        sess().interop_unavailable = ''


def cost_run():
    """GPU time of filling one 4-million-particle texture's data, with and without speeds, taking turns."""
    wp = add_on('sim_session').runtime.wp
    vk = add_on('render.transport_vulkan')
    n = 4_000_000
    dev = 'cuda:0'
    pos, vel = wp.zeros(n, dtype=wp.vec3, device=dev), wp.ones(n, dtype=wp.vec3, device=dev)
    out, speeds = wp.zeros(n, dtype=wp.vec4, device=dev), wp.zeros(n, dtype=float, device=dev)
    ops = vk.WarpOps(dev)
    k_speed = add_on('sim.sim_core').k_speed
    took = {'one_color': [], 'speed': []}
    for i in range(120):
        for kind, ms in took.items():
            wp.synchronize_device(dev)
            t = time.perf_counter()
            if kind == 'speed':
                wp.launch(k_speed, dim=n, inputs=[vel, speeds], device=dev)
                ops.pack(pos, out, n, speeds)
            else:
                ops.pack(pos, out, n)
            wp.synchronize_device(dev)
            if i >= 20:
                ms.append((time.perf_counter() - t) * 1000)
        if i % 20 == 0:
            yield 0.01
    R['cost_ms'] = {k: {'median': float(np.median(v)), 'p95': float(np.percentile(v, 95))} for k, v in took.items()}
    note(f"cost {R['cost_ms']}")


def gl_run():
    configure(False, COUNT, 'SPHERES')
    yield from look('SPHERES', 'SPEED', 4.0)
    info = yield from start()
    check('gl_spheres_start', route(info) and sess().shows_speed, **info)
    yield from to_frame(12)
    yield from check_texture('gl_texture_holds_speed')
    scene().warp_sph.show_particles = False
    yield from pause(0.4)
    off = yield from capture('gl_off', save_png=False)
    scene().warp_sph.show_particles = True
    yield from speed_pictures('gl', off)
    check('gl_stop', (yield from stop())['close'] == 'completed' and clean())
    configure(False, COUNT, 'SPHERES')
    yield from look('SPHERES', 'SINGLE')
    info = yield from start()
    yield from to_frame(4)
    one = yield from capture('gl_older_route', save_png=False)
    yield from look('SPHERES', 'SPEED')
    two = yield from capture('gl_older_route_speed', save_png=False)
    s = sess()
    check('gl_older_route_keeps_one_color', s.running and s.gl_buf is not None and not s.shows_speed
          and lit(one, two) == 0, pixels=lit(one, two), error=s.last_error)
    yield from stop()


RUNS = {'base': (base_run,), 'new': (new_run, direct_run, shared_run, cpu_copy_run, cost_run),
        'shared': (shared_run,), 'gl': (gl_run,)}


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
    for run in RUNS[PHASE]:
        yield from guard(run.__name__, run())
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
