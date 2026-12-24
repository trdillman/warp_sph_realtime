"""Time and hash three timeline frames of the pillars demo in the installed add-on (stock Blender, normal route).

Environment: OUT (result file), COUNT (particles), LIMIT (seconds until a hard exit).
"""
import hashlib
import importlib
import json
import os
import threading
import time
import traceback
from pathlib import Path

import bpy

LIMIT = float(os.environ["LIMIT"])
threading.Thread(target=lambda: (time.sleep(LIMIT), os._exit(9)), daemon=True).start()
result = {"blender": bpy.app.version_string, "count": int(os.environ["COUNT"]), "status": "STARTED", "frames": []}


def add_on(name):
    return importlib.import_module(f"bl_ext.user_default.warp_sph_realtime.{name}")


def redraw():
    for area in bpy.context.window_manager.windows[0].screen.areas:
        if area.type == "VIEW_3D":
            area.tag_redraw()


def operator(run):
    window = bpy.context.window_manager.windows[0]
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    region = next(r for r in area.regions if r.type == "WINDOW")
    with bpy.context.temp_override(window=window, area=area, region=region):
        return run()


def session():
    return add_on("sim_session").get(bpy.context.window_manager.windows[0].scene)


def drive():
    yield 1.0
    scene = bpy.context.window_manager.windows[0].scene
    settings = scene.warp_sph
    settings.scene_source, settings.demo_scene = "DEMO", "DOUBLE_DAM_PILLARS"
    settings.particle_count, settings.render_mode, settings.show_particles = result["count"], "POINTS", True
    operator(bpy.ops.wm.warp_sph_start)
    yield 0.5
    s = session()
    wp = add_on("sim_session").runtime.wp
    result.update(running=s.running, route=getattr(s.session, "label", None), warp=wp.__version__, error=s.last_error,
                  package_file=add_on("sim.sim_core").__file__)
    for n in range(1, 4):
        target, before, start = s.start_frame + n, s.step_count, time.perf_counter()
        scene.frame_set(target)
        while s.timeline_status != f"Timeline frame {target}: ready" or s._output_pending:
            if not s.running:
                raise RuntimeError(f"run stopped: {s.last_error}")
            redraw()
            yield 0.001
        wp.synchronize_device("cuda:0")
        seconds = time.perf_counter() - start
        digest, solver = hashlib.sha256(), s.solver
        for array in (solver.pos_sim, solver.vel, solver.pid):
            digest.update(array.numpy().tobytes())
        result["frames"].append({"seconds": round(seconds, 3), "steps": s.step_count - before,
                                 "particles": solver.active_count, "sha256": digest.hexdigest()})
    operator(bpy.ops.wm.warp_sph_stop)
    yield 1.0
    result.update(close=s.last_close, status="DONE")


steps = drive()


def tick():
    try:
        return next(steps)
    except StopIteration:
        pass
    except Exception:
        result.update(status="FAILED", trace=traceback.format_exc())
    Path(os.environ["OUT"]).write_text(json.dumps(result, indent=1))
    bpy.ops.wm.quit_blender()
    return None


bpy.app.timers.register(tick, first_interval=2.0)
