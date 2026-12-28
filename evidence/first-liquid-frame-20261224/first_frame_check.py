# ruff: noqa: F821
"""The first liquid draw after Start and after a viewport resize must equal the later ones.

DD_HELPERS: evidence/several-windows-20261224/windows_check.py. DD_PHASE: old (records, may fail) | new (must pass).
Run once per --gpu-backend; on OpenGL the settings below select the texture route, which has the same renderer."""
import os
from pathlib import Path

exec(Path(os.environ['DD_HELPERS']).read_text().split('\nOPEN = {')[0])

SHOTS = []
ARMED = [0]


def shoot():
    """Runs after the add-on's own draw in the same callback list: what the viewport holds now."""
    region = bpy.context.region
    if not ARMED[0] or region.width != max(r.width for a in bpy.context.screen.areas if a.type == 'VIEW_3D'
                                           for r in a.regions if r.type == 'WINDOW'):
        return  # with two 3D views: the wider one
    ARMED[0] -= 1
    v = gpu.state.viewport_get()
    shot = {'viewport': list(v)}
    try:
        buf = gpu.state.active_framebuffer_get().read_color(v[0], v[1], v[2], v[3], 4, 0, 'UBYTE')
        buf.dimensions = v[2] * v[3] * 4
        shot['px'] = np.array(buf, dtype=np.uint8).reshape(v[3], v[2], 4)
    except Exception as exc:
        shot['error'] = str(exc)
    SHOTS.append(shot)


def three_draws(change):
    """The three draws that follow `change`."""
    SHOTS.clear()
    change()
    ARMED[0] = 3
    end = time.time() + 8
    while len(SHOTS) < 3:
        redraw()
        yield 0.05
        assert time.time() < end, 'the viewport was not drawn'
    return list(SHOTS)


def judge(name, shots, empty=None):
    first, last = shots[0], shots[-1]
    same = 'px' in first and 'px' in last and first['px'].shape == last['px'].shape
    info = {'viewports': [s['viewport'] for s in shots], 'errors': [s.get('error') for s in shots]}
    if same:
        info['different_pixels'] = int((np.abs(first['px'].astype(int) - last['px']).max(2) > 2).sum())
    if empty is not None and 'px' in last and last['px'].shape == empty.shape:
        info['liquid_pixels'] = int((np.abs(last['px'].astype(int) - empty).max(2) > 8).sum())
    check(name, same and info['different_pixels'] == 0 and info.get('liquid_pixels', 1000) > 500, **info)


def show(on):
    scene().warp_sph.show_particles = on


def split_area():
    with ctx():
        bpy.ops.screen.area_split(direction='VERTICAL', factor=0.35)


def formats():
    """Records how the liquid differs from the one drawn with GPUOffScreen, for every depth format."""
    module, renderer = add_on('render.gpu_ssfr'), sess().session.renderer.ssfr
    ours, pictures = module._Target, {}

    def textures(depth_format):
        class Target(ours):
            def __init__(self, gpu, size, fmt, depth=False):
                self.texture_color = gpu.types.GPUTexture(size, format=fmt)
                self._depth = gpu.types.GPUTexture(size, format=depth_format) if depth else None
                slots = {'depth_slot': self._depth} if depth else {}
                self._framebuffer = gpu.types.GPUFrameBuffer(color_slots=self.texture_color, **slots)
        return Target

    class OffScreen:
        def __init__(self, gpu, size, fmt, depth=False):
            self.offscreen = gpu.types.GPUOffScreen(*size, format=fmt)
            self.texture_color, self.bind = self.offscreen.texture_color, self.offscreen.bind

    with ctx():
        bpy.ops.screen.screen_full_area()  # one 3D view, so the targets are kept between draws
    yield from pause(0.5)
    kinds = {'offscreen': OffScreen, 'offscreen_again': OffScreen, 'ours': ours}
    kinds |= {f: textures(f) for f in ('DEPTH_COMPONENT24', 'DEPTH24_STENCIL8', 'DEPTH32F_STENCIL8')}
    for name, target in kinds.items():
        module._Target, renderer._targets = target, None
        try:
            yield from pause(0.3)
            pictures[name] = yield from capture(f'format_{name.lower()}')
        except Exception as exc:
            note(f'{name}: {exc}')
    module._Target, renderer._targets = ours, None
    R['formats'] = {name: {'different': int((np.abs(px.astype(int) - pictures['offscreen']).max(2) > 0).sum()),
                           'over_8': lit(px, pictures['offscreen'])} for name, px in pictures.items()}
    note(f"formats {R['formats']}")
    check('same_liquid_as_before', R['formats']['ours']['over_8'] < 20 and R['formats']['offscreen_again']['different'] == 0,
          **R['formats'])
    with ctx():
        bpy.ops.screen.back_to_previous()
    yield from pause(0.3)


def checks():
    scene().render.fps, scene().render.fps_base = 24, 1.0
    configure(False, 100_000, 'SPHERES')
    scene().warp_sph.color_by = 'SPEED'
    info = yield from start()
    assert info['running'] and 'Readback' not in str(info['label']), info
    yield from to_frame(12)
    handle = bpy.types.SpaceView3D.draw_handler_add(shoot, (), 'WINDOW', 'POST_VIEW')
    empty = (yield from three_draws(lambda: show(False)))[-1]['px']
    show(True)
    scene().warp_sph.render_mode = 'SPHERES'
    yield from pause(0.3)

    def liquid():
        scene().warp_sph.render_mode = 'SSFR_LIQUID'

    judge('first_liquid_draw', (yield from three_draws(liquid)), empty)
    # Two 3D views of different sizes from here on: the targets are remade for every draw.
    shots = yield from three_draws(split_area)
    empty = (yield from three_draws(lambda: show(False)))[-1]['px']
    judge('after_a_resize_with_two_views', shots, empty)
    show(True)
    if PHASE == 'new':
        yield from formats()
    bpy.types.SpaceView3D.draw_handler_remove(handle, 'WINDOW')
    result = yield from stop()
    check('stop', result['close'] == 'completed' and clean(), **result)


def main():
    import addon_utils
    addon_utils.enable(MOD, default_set=True)
    bpy.context.preferences.view.show_splash = False
    bpy.context.preferences.system.viewport_aa = 'OFF'  # it refines the wireframes over several redraws
    window().event_simulate(type='MOUSEMOVE', value='NOTHING', x=600, y=400)
    yield 0.2
    window().event_simulate(type='ESC', value='PRESS')
    yield 0.2
    window().event_simulate(type='ESC', value='RELEASE')
    yield from pause(0.5)
    scene().frame_start, scene().frame_end = 1, 250
    note(f'gpu {gpu.platform.renderer_get()} {gpu.platform.backend_type_get()} {bpy.app.build_hash}')
    yield from guard('checks', checks())
    R['status'] = 'PASS' if all(c['ok'] for c in R['checks'].values()) else 'FAIL'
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
