"""Where does the liquid picture get lost? No add-on, no Warp, no CUDA: the add-on's own renderer with a made-up ball of
particles. Reads every target back. Environment: PROBE_OUT (json file), RENDER (folder warp_sph_realtime/render)."""
import importlib
import json
import os
import sys
import threading
import time
import traceback
import types

import bpy
import gpu
import numpy as np
from gpu_extras.batch import batch_for_shader

threading.Thread(target=lambda: (time.sleep(60), os._exit(9)), daemon=True).start()
package = types.ModuleType('probe_render')
package.__path__ = [os.environ['RENDER']]
sys.modules['probe_render'] = package
points = importlib.import_module('probe_render.gpu_points')
ssfr = importlib.import_module('probe_render.gpu_ssfr')
R = {'blender': bpy.app.version_string, 'build': bpy.app.build_hash.decode(), 'backend': gpu.platform.backend_type_get(),
     'gpu': gpu.platform.renderer_get(), 'driver': gpu.platform.version_get(), 'steps': {}}
STATE = {'tick': 0, 'done': False}


class Frame:
    def __init__(self):
        rng = np.random.default_rng(1)
        p = rng.normal(size=(4096, 3))
        p *= (rng.random((4096, 1)) ** (1 / 3)) / np.linalg.norm(p, axis=1)[:, None]
        data = np.zeros((4096, 4), np.float32)
        data[:, :3] = p
        self.texture = gpu.types.GPUTexture((4096, 1), format='RGBA32F', data=gpu.types.Buffer('FLOAT', data.size, data.ravel()))
        self.count = 4096


def stats(pixels):
    a = np.asarray(pixels, dtype=np.float64)
    return {'nonzero': int((a != 0).sum()), 'of': int(a.size), 'min': float(a.min()), 'max': float(a.max()),
            'nan': int(np.isnan(a).sum())}


def target(t, w, h):
    """First channel of a target."""
    with t.bind():
        fb = gpu.state.active_framebuffer_get()
        buf = fb.read_color(0, 0, w, h, 4, 0, 'FLOAT')
    buf.dimensions = w * h * 4
    return stats(np.array(buf.to_list(), np.float32).reshape(-1, 4)[:, 0])


def screen():
    x, y, w, h = gpu.state.viewport_get()
    buf = gpu.state.active_framebuffer_get().read_color(x, y, w, h, 4, 0, 'FLOAT')
    buf.dimensions = w * h * 4
    return np.array(buf.to_list(), np.float32).reshape(h, w, 4)


def step(name, fn):
    before = screen()
    row = {}
    try:
        row['returned'] = fn()
    except Exception:
        row['error'] = traceback.format_exc()
        after = None
    try:
        row['screen_pixels_changed'] = int((np.abs(screen() - before).max(2) > 1e-3).sum())
    except Exception as exc:
        row['screen'] = str(exc)
    R['steps'][name] = row


def solid(depth_write=False, z=0.0):
    info = gpu.types.GPUShaderCreateInfo()
    info.vertex_in(0, 'VEC2', 'pos')
    info.push_constant('VEC4', 'color')
    info.fragment_out(0, 'VEC4', 'fragColor')
    if depth_write:
        info.depth_write('ANY')
    info.vertex_source(f'void main() {{ gl_Position = vec4(pos, {z}, 1.0); }}')
    info.fragment_source('void main() { fragColor = color; %s }' % ('gl_FragDepth = 0.4;' if depth_write else ''))
    shader = gpu.shader.create_from_info(info)
    return shader, batch_for_shader(shader, 'TRIS', {'pos': ssfr.FULLSCREEN})


def into(depth, fmt, depth_write, test, blend='NONE', clear=True):
    """A solid triangle into one kind of target."""
    t = ssfr._Target(gpu, (64, 32), fmt, depth=depth)
    shader, batch = solid(depth_write)
    with t.bind():
        gpu.state.viewport_set(0, 0, 64, 32)
        if clear:
            gpu.state.active_framebuffer_get().clear(color=(0.0, 0.0, 0.0, 0.0), **({'depth': 1.0} if depth else {}))
        gpu.state.depth_test_set(test)
        gpu.state.depth_mask_set(depth)
        gpu.state.blend_set(blend)
        shader.bind()
        shader.uniform_float('color', (0.5, 0.25, 0.125, 1.0))
        batch.draw(shader)
    gpu.state.blend_set('NONE')
    gpu.state.depth_test_set('NONE')
    gpu.state.depth_mask_set(False)
    return target(t, 64, 32)


def liquid(iterations):
    r = KEEP.setdefault('r', ssfr.SSFRRenderer())
    v = gpu.state.viewport_get()
    drew = r.draw(KEEP['frame'], points.DrawSettings(points.SSFR, 0.06, (.1, .4, .9, 1.), False, filter_iterations=iterations))
    t = r._targets
    (w, h), (hw, hh) = t.size, t.half
    out = {'drew': drew, 'viewport': list(v), 'viewport_after': list(gpu.state.viewport_get()), 'depth': target(t.depth, w, h),
           'thick': target(t.thick, hw, hh), 'ping': target(t.ping, w, h), 'pong': target(t.pong, w, h)}
    gpu.state.viewport_set(*v)
    return out


def dots():
    return points.PointRenderer().draw(KEEP['frame'], points.DrawSettings(points.SPHERES, 0.06, (.1, .4, .9, 1.), False))


KEEP = {}


def on_screen(depth_write, test):
    shader, batch = solid(depth_write)
    gpu.state.depth_test_set(test)
    shader.bind()
    shader.uniform_float('color', (0.1, 0.9, 0.1, 1.0) if depth_write else (0.9, 0.1, 0.1, 1.0))
    batch.draw(shader)
    gpu.state.depth_test_set('NONE')


def draw():
    if STATE['done'] or STATE['tick'] < 5:
        return
    STATE['done'] = True
    try:
        KEEP['frame'] = Frame()
        step('spheres_on_screen', dots)
        step('liquid', lambda: liquid(2))
        step('liquid_again', lambda: liquid(2))
        for depth in (False, True):
            for fmt in ('RGBA32F', 'RGBA16F'):
                for write in ((False, True) if depth else (False,)):
                    for test in (('NONE', 'LESS_EQUAL') if depth else ('NONE',)):
                        step(f'solid into {fmt} depth={depth} write={write} test={test}',
                             lambda: into(depth, fmt, write, test))
        step('solid added into RGBA16F', lambda: into(False, 'RGBA16F', False, 'NONE', 'ADDITIVE_PREMULT'))
        step('solid into RGBA32F without a clear', lambda: into(False, 'RGBA32F', False, 'NONE', clear=False))
        for write in (False, True):
            step(f'solid on screen write={write}', lambda: on_screen(write, 'NONE'))
    except Exception:
        R['error'] = traceback.format_exc()


HANDLE = bpy.types.SpaceView3D.draw_handler_add(draw, (), 'WINDOW', 'POST_VIEW')


def drive():
    STATE['tick'] += 1
    if STATE['done'] or STATE['tick'] > 100:
        with open(os.environ['PROBE_OUT'], 'w') as f:
            json.dump(R, f, indent=1)
        print('PROBE WRITTEN', flush=True)
        bpy.ops.wm.quit_blender()
        return None
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type == 'VIEW_3D':
                area.tag_redraw()
    return 0.05


bpy.app.timers.register(drive, first_interval=1.5)
