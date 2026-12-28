"""Scene-authoring UI (roles, starter scene, panels) against a fake bpy in a separate interpreter.

Proves operator logic and registration only; the real Blender UI and mesh evaluation are proven live
(evidence/authoring-ui/).
"""
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

AUTHORING = r'''
import math, sys, types
from types import SimpleNamespace as NS
import numpy as np

class Operator:
    def report(self, level, message):
        self.reports = getattr(self, 'reports', []) + [(next(iter(level)), message)]
class Scene: pass
class Object: pass

registered, pointer_calls = [], []
def PointerProperty(**kw):
    pointer_calls.append([c.__name__ for c in registered])
    return kw
bpy = types.ModuleType('bpy')
bpy.types = NS(Operator=Operator, Panel=object, AddonPreferences=object, PropertyGroup=object, Scene=Scene,
               Object=Object, SpaceView3D=NS(draw_handler_add=lambda *a: None, draw_handler_remove=lambda *a: None))
bpy.props = types.ModuleType('bpy.props')
for name in ('BoolProperty', 'EnumProperty', 'FloatProperty', 'FloatVectorProperty', 'IntProperty', 'StringProperty'):
    setattr(bpy.props, name, lambda **kw: kw.get('default'))
bpy.props.PointerProperty = PointerProperty
bpy.utils = NS(register_class=registered.append, unregister_class=registered.remove)
bpy.app = NS(online_access=False, online_access_override=True, handlers=None)
sys.modules['bpy'] = bpy
sys.modules['bpy.props'] = bpy.props
gpu = types.ModuleType('gpu')
gpu.platform = NS(backend_type_get=lambda: 'VULKAN')
sys.modules['gpu'] = gpu

import warp_sph_realtime as ext
from warp_sph_realtime import addon, sim_session
from warp_sph_realtime.scene.description import MeshData, validate_closed_mesh

class FakeMesh:
    def __init__(self, name): self.name, self.updated = name, False
    def from_pydata(self, verts, edges, faces): self.verts, self.faces = verts, faces
    def update(self): self.updated = True

class FakeObj:
    def __init__(self, name, data=None, type='MESH', legacy=None):
        self.name, self.data, self.type = name, data, type
        self.warp_sph = NS(role='NONE')
        self.display_type = 'TEXTURED'
        self.location, self.rotation_euler = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        self._props = {} if legacy is None else {'warp_sph_role': legacy}
    def get(self, key, default=None): return self._props.get(key, default)
    def __delitem__(self, key): del self._props[key]

class Collection:
    def __init__(self, scene): self.objects = NS(link=lambda o: (self.linked.append(o), scene.objects.append(o)))
    linked = None

def make_context(objects=(), selected=()):
    scene = Scene()
    scene.objects = list(objects)
    scene.warp_sph = NS(scene_source='DEMO', particle_spacing=0.02, particle_count=1000,
                        demo_scene='DOUBLE_DAM_PILLARS', substeps=2, stiffness=90.0, time_step_scale=0.4, adaptive_step=False, viscosity=0.15,
                        use_cuda_graph=True, show_particles=True, render_mode='POINTS', color_by='SINGLE', speed_max=4.0, depth_test=True,
                        point_size=2.0, particle_radius=0.02, particle_color=(1, 1, 1, 1), filter_iterations=2,
                        filter_sigma=4.0, absorption=(0.85, 0.22, 0.05), max_particles=500_000)
    collection = Collection(scene)
    collection.linked = []
    return NS(scene=scene, selected_objects=list(selected), collection=collection, object=None)

bpy.data = NS(meshes=NS(new=FakeMesh), objects=NS(new=lambda name, data: FakeObj(name, data)))

def case(fn):
    fn()
    print('ok', fn.__name__)

# -- registration ---------------------------------------------------------------------------------
ext.register()
names = [c.__name__ for c in registered]
for cls in ('WARPSPH_ObjectSettings', 'WARPSPH_SceneSettings', 'OBJECT_OT_warp_sph_set_role',
            'OBJECT_OT_warp_sph_add_fluid_scene', 'OBJECT_PT_warp_sph', 'VIEW3D_PT_warp_sph',
            'VIEW3D_PT_warp_sph_advanced'):
    assert cls in names, cls
assert pointer_calls and 'WARPSPH_ObjectSettings' in pointer_calls[0]  # group registered before the pointer
assert 'WARPSPH_SceneSettings' in pointer_calls[1]
assert Object.warp_sph['type'] is addon.WARPSPH_ObjectSettings
from warp_sph_realtime import props
assert Scene.warp_sph['type'] is props.WARPSPH_SceneSettings
assert names.index('VIEW3D_PT_warp_sph') < names.index('VIEW3D_PT_warp_sph_advanced')  # parent first
assert addon.VIEW3D_PT_warp_sph_advanced.bl_parent_id == 'VIEW3D_PT_warp_sph'
assert addon.VIEW3D_PT_warp_sph_advanced.bl_options == {'DEFAULT_CLOSED'}
assert not [n for n in dir(Scene) if n.startswith('warp_sph_')]   # no flat scene properties any more
assert addon.OBJECT_OT_warp_sph_set_role.bl_idname == 'object.warp_sph_set_role'
assert addon.OBJECT_PT_warp_sph.bl_context == 'physics'
for helper in ('warp_sph_realtime.scene.blender_scene', 'warp_sph_realtime.scene.fill'):
    assert helper not in sys.modules, helper  # registration itself never needs the scene helpers

def set_role(ctx, role):
    op = addon.OBJECT_OT_warp_sph_set_role()
    op.role = role
    return op, op.execute(ctx)

@case
def set_role_tags_selected_meshes_and_skips_others():
    a, b, lamp = FakeObj('A'), FakeObj('B'), FakeObj('Lamp', type='LIGHT')
    ctx = make_context([a, b, lamp], [a, b, lamp])
    assert addon.OBJECT_OT_warp_sph_set_role.poll(ctx)
    op, result = set_role(ctx, 'FLUID')
    assert result == {'FINISHED'} and (a.warp_sph.role, b.warp_sph.role, lamp.warp_sph.role) == ('FLUID', 'FLUID', 'NONE')
    assert a.display_type == 'WIRE' and 'skipped' in op.reports[-1][1]
    op, result = set_role(ctx, 'COLLIDER')
    assert a.warp_sph.role == 'COLLIDER' and result == {'FINISHED'}
    assert not addon.OBJECT_OT_warp_sph_set_role.poll(make_context([lamp], [lamp]))
    op, result = set_role(make_context([lamp], [lamp]), 'FLUID')
    assert result == {'CANCELLED'} and op.reports[-1][0] == 'ERROR'

@case
def domain_is_unique_and_clear_removes_the_legacy_property():
    old, new, legacy = FakeObj('Old'), FakeObj('New'), FakeObj('Legacy', legacy='DOMAIN')
    old.warp_sph.role = 'DOMAIN'
    ctx = make_context([old, new, legacy], [old, new])
    op, result = set_role(ctx, 'DOMAIN')
    assert result == {'CANCELLED'} and 'exactly one' in op.reports[-1][1]   # two selected
    ctx.selected_objects = [new]
    op, result = set_role(ctx, 'DOMAIN')
    assert result == {'FINISHED'} and new.warp_sph.role == 'DOMAIN' and new.display_type == 'WIRE'
    assert old.warp_sph.role == 'NONE' and legacy.get('warp_sph_role') is None  # previous domains demoted
    ctx.selected_objects = [new]
    set_role(ctx, 'NONE')
    from warp_sph_realtime.scene.blender_scene import object_role
    assert object_role(new) is None

def world_box(obj, mesh):
    verts = np.array(mesh.verts)
    c, s = math.cos(obj.rotation_euler[2]), math.sin(obj.rotation_euler[2])
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    world = verts @ rot.T + np.array(obj.location)
    return world.min(axis=0), world.max(axis=0)

@case
def add_fluid_scene_creates_three_roled_closed_boxes():
    ctx = make_context()
    op = addon.OBJECT_OT_warp_sph_add_fluid_scene()
    assert op.execute(ctx) == {'FINISHED'} and ctx.scene.warp_sph.scene_source == 'CUSTOM'
    objs = {o.warp_sph.role: o for o in ctx.collection.linked}
    assert sorted(objs) == ['COLLIDER', 'DOMAIN', 'FLUID'] and len(ctx.collection.linked) == 3
    assert ctx.scene.objects == ctx.collection.linked
    assert objs['DOMAIN'].display_type == objs['FLUID'].display_type == 'WIRE'
    assert objs['COLLIDER'].display_type == 'TEXTURED'
    boxes = {}
    for role, obj in objs.items():
        mesh = obj.data
        assert mesh.updated
        tris = [t for q in mesh.faces for t in ((q[0], q[1], q[2]), (q[0], q[2], q[3]))]
        validate_closed_mesh(MeshData(np.array(mesh.verts), np.array(tris), obj.name), role)  # closed, outward
        boxes[role] = world_box(obj, mesh)
    (dlo, dhi), (flo, fhi), (clo, chi) = boxes['DOMAIN'], boxes['FLUID'], boxes['COLLIDER']
    assert (flo >= dlo).all() and (fhi <= dhi).all() and (clo >= dlo).all() and (chi <= dhi).all()
    assert fhi[0] < clo[0]                                  # fluid starts clear of the collider
    assert 50_000 < np.prod(fhi - flo) / 0.02 ** 3 < 200_000  # default spacing gives a light first run
    assert op.execute(ctx) == {'CANCELLED'} and 'already has' in op.reports[-1][1]  # no second domain

class Layout:
    def __init__(self, log): self.log = log
    def label(self, text='', icon='NONE'): self.log.append(('label', text, icon)); return self
    def operator(self, idname, **kw): self.log.append(('op', idname, kw.get('text'))); return NS()
    def prop(self, data, name, **kw): self.log.append(('prop', name)); return self
    def __getattr__(self, name): return lambda *a, **k: self

def draw_panel(ctx):
    log = []
    panel = addon.VIEW3D_PT_warp_sph()
    panel.layout = Layout(log)
    panel.draw(ctx)
    return log

class FullLayout(Layout):
    def prop(self, data, name, **kw): self.log.append(('prop', name, kw.get('index'), kw.get('text'))); return self

@case
def speed_colors_keep_the_opacity_and_say_how_to_get_them():
    ctx = make_context()
    session = sim_session.get(ctx.scene)
    def visual(**running):
        ctx.scene.warp_sph.color_by = 'SPEED'
        for name, value in running.items():
            setattr(session, name, value)
        log = []
        panel = addon.VIEW3D_PT_warp_sph()
        panel.layout = FullLayout(log)
        panel.draw(ctx)
        colors = [e[2:] for e in log if e[:2] == ('prop', 'particle_color')]
        labels = [e[1] for e in log if e[0] == 'label']
        at = [i for i, text in enumerate(labels) if 'one color' in text]
        notes = labels[at[0]:at[0] + 2] if at else []
        assert all(len(text) <= 34 for text in notes), notes  # longer ones are cut off in a sidebar of normal width
        return colors, notes
    before = session.running, session.session
    try:
        assert visual() == ([(3, 'Opacity')], [])
        output = dict(backend='VULKAN', label='', reason='',
                      transport=NS(capabilities=lambda: NS(zero_copy=True), drops=0), waits=0)
        for kind, words in (('is_direct', 'turn off Direct Draw'), ('is_shared_sdk', 'turn off Shared SDK')):
            colors, notes = visual(running=True, session=NS(**output, **{kind: True}))
            assert colors == [(None, '')] and words in notes[1], (kind, colors, notes)
        colors, notes = visual(session=None)             # the older OpenGL route, chosen by the display mode
        assert colors == [(None, '')] and 'Stop and Start' in notes[1], (colors, notes)
        session.interop_unavailable = 'registration failed'
        colors, notes = visual()
        assert 'Restart Blender' in notes[1], notes
    finally:
        session.running, session.session = before
        session.interop_unavailable = ''

@case
def view3d_panel_scene_box():
    ctx = make_context()
    log = draw_panel(ctx)
    assert ('prop', 'scene_source') in log and ('prop', 'particle_count') in log
    assert ('prop', 'stiffness') not in log and ('prop', 'use_cuda_graph') not in log   # in Advanced
    assert ('op', 'object.warp_sph_set_role', 'Domain') not in log                 # Demo source
    ctx.scene.warp_sph.scene_source = 'CUSTOM'
    log = draw_panel(ctx)
    assert ('prop', 'particle_spacing') in log and ('prop', 'particle_count') not in log
    assert [e[2] for e in log if e[:2] == ('op', 'object.warp_sph_set_role')] == ['Domain', 'Fluid', 'Collider', 'Emitter', 'Clear']
    assert ('op', 'object.warp_sph_add_fluid_scene', None) in log
    assert ('prop', 'max_particles') not in log                                  # no emitter: no budget
    errors = [e[1] for e in log if e[0] == 'label' and e[2] == 'ERROR' and not e[1].startswith('Runtime')]
    assert errors == ['No domain: mark a box as Domain', 'No fluid: mark a closed mesh as Fluid'], errors
    addon.OBJECT_OT_warp_sph_add_fluid_scene().execute(ctx)
    labels = [e[1] for e in draw_panel(ctx) if e[0] == 'label']
    assert 'Domain (1): WarpSPH Domain' in labels and 'Colliders (1): WarpSPH Collider' in labels
    assert not [e for e in draw_panel(ctx) if e[0] == 'label' and e[2] == 'ERROR' and not e[1].startswith('Runtime')]
    session = sim_session.get(ctx.scene)
    session.running, session.active_demo = True, addon.CUSTOM_SCENE             # running: changes apply on Reset
    session.solver = NS(num_particles=90000, dt=0.001, substeps=2)
    session.tracker = NS(pending={'COLLIDER': "collider 'WarpSPH Collider' moved"},
                         reset_reasons=lambda: ["collider 'WarpSPH Collider' moved"])
    try:
        log = draw_panel(ctx)
        labels = [e[1] for e in log if e[0] == 'label']
        assert 'Particles: 90,000 (from the fill)' in labels
        assert "Reset to apply: collider 'WarpSPH Collider' moved" in labels
        assert ('op', 'wm.warp_sph_reset', 'Reset') in log
        ctx.scene.name = 'Main'
        other = make_context()                                                  # another scene: one run per process
        labels = [e[1] for e in draw_panel(other) if e[0] == 'label']
        assert "Running in scene 'Main': stop it there first" in labels
        assert 'Particles: 90,000 (from the fill)' not in labels                # the other scene's own session
    finally:
        session.running, session.solver, session.active_demo = False, None, 'DOUBLE_DAM_PILLARS'
        session.tracker = None

@case
def view3d_panel_emitter_budget():
    ctx = make_context()
    ctx.scene.warp_sph.scene_source = 'CUSTOM'
    addon.OBJECT_OT_warp_sph_add_fluid_scene().execute(ctx)
    tap = FakeObj('Tap')
    tap.warp_sph.role = 'EMITTER'
    ctx.scene.objects.append(tap)
    log = draw_panel(ctx)
    assert ('prop', 'max_particles') in log and ('label', 'Emitters (1): Tap', 'NONE') in log
    assert not [e for e in log if e[0] == 'label' and e[2] == 'ERROR' and not e[1].startswith('Runtime')]
    session = sim_session.get(ctx.scene)
    session.running, session.active_demo = True, addon.CUSTOM_SCENE
    session.solver = NS(num_particles=500_000, active_count=1234, nozzle_pos=object(), emission_exhausted=False,
                        dt=0.001, substeps=2)
    try:
        labels = [e[1] for e in draw_panel(ctx) if e[0] == 'label']
        assert 'Particles: 1,234 of 500,000' in labels and not [t for t in labels if 'budget' in t]
        session.solver.emission_exhausted = True
        labels = [e[1] for e in draw_panel(ctx) if e[0] == 'label']
        assert 'Particle budget reached: emitters stopped' in labels
    finally:
        session.running, session.solver, session.active_demo = False, None, 'DOUBLE_DAM_PILLARS'

@case
def object_panel_shows_role():
    obj = FakeObj('Box')
    ctx = make_context([obj])
    ctx.object = obj
    assert addon.OBJECT_PT_warp_sph.poll(ctx)
    ctx.object = FakeObj('Cam', type='CAMERA')
    assert not addon.OBJECT_PT_warp_sph.poll(ctx)
    log = []
    panel = addon.OBJECT_PT_warp_sph()
    panel.layout = Layout(log)
    obj.warp_sph.role = 'COLLIDER'
    ctx.object = obj
    panel.draw(ctx)
    assert ('prop', 'role') in log and any('animated location' in e[1] for e in log if e[0] == 'label')
    assert ('prop', 'emit_rate') not in log
    log.clear()
    obj.warp_sph = NS(role='EMITTER', emit_velocity_mode='NORMAL')
    panel.draw(ctx)
    assert ('prop', 'emit_speed') in log and ('prop', 'emit_rate') in log and ('prop', 'emit_vector') not in log
    log.clear()
    obj.warp_sph.emit_velocity_mode = 'VECTOR'
    panel.draw(ctx)
    assert ('prop', 'emit_vector') in log and ('prop', 'emit_speed') not in log

def draw_advanced(ctx):
    log = []
    panel = addon.VIEW3D_PT_warp_sph_advanced()
    panel.layout = Layout(log)
    panel.draw(ctx)
    return log

@case
def advanced_panel_holds_solver_and_ssfr_tuning():
    ctx = make_context()
    log = draw_advanced(ctx)
    assert ('prop', 'stiffness') in log and ('prop', 'use_cuda_graph') in log
    assert ('prop', 'filter_sigma') not in log                                     # Raw Points mode
    ctx.scene.warp_sph.render_mode = 'SSFR_LIQUID'
    log = draw_advanced(ctx)
    for name in ('filter_iterations', 'filter_sigma', 'absorption'):
        assert ('prop', name) in log, name

def vram_warnings(log):
    return [e[1] for e in log if e[0] == 'label' and e[2] == 'ERROR' and 'may not fit' in e[1]]

@case
def vram_warning_follows_the_particle_estimate():
    ctx = make_context()
    ctx.scene.warp_sph.particle_count = 4_000_000
    assert not vram_warnings(draw_panel(ctx))                     # ~0.6 GB: under the 4 GB unknown-GPU limit
    sim_session._device_total_mb[:] = [1024.0]                    # a 1 GB GPU: warn above half of it
    try:
        assert vram_warnings(draw_panel(ctx)) == ["Needs about 0.6 GB of this GPU's 1 GB: may not fit"]
        ctx.scene.warp_sph.particle_count = 1_000_000
        assert not vram_warnings(draw_panel(ctx))
    finally:
        sim_session._device_total_mb.clear()
    ctx.scene.warp_sph.scene_source = 'CUSTOM'
    addon.OBJECT_OT_warp_sph_add_fluid_scene().execute(ctx)
    fluid = next(o for o in ctx.scene.objects if o.warp_sph.role == 'FLUID')
    fluid.dimensions = (2.0, 2.0, 2.0)
    ctx.scene.warp_sph.particle_spacing = 0.005                   # 8 m^3 / 0.005^3 = 64M particles
    assert vram_warnings(draw_panel(ctx)) == ['Needs about 9.0 GB of GPU memory: may not fit']
    ctx.scene.warp_sph.particle_spacing = 0.02                    # 1M particles
    assert not vram_warnings(draw_panel(ctx))

@case
def fresh_bake_confirms_before_replacing_any_frame_files():
    import tempfile
    from pathlib import Path
    from warp_sph_realtime import cache_ui
    from warp_sph_realtime.cache.disk import DiskCache
    tmp = tempfile.TemporaryDirectory()
    folder = Path(tmp.name) / 'cache'
    real_dir = cache_ui._cache_dir
    cache_ui._cache_dir = lambda scene: folder
    confirms = []
    ctx = make_context()
    ctx.window_manager = NS(invoke_confirm=lambda op, event, message: confirms.append(message) or {'RUNNING_MODAL'})
    op = cache_ui.WM_OT_warp_sph_bake()
    op.resume = False
    op.execute = lambda context: {'FINISHED'}
    try:
        assert op.invoke(ctx, None) == {'FINISHED'} and not confirms           # nothing on disk: no question
        disk = DiskCache(folder)
        disk.begin(1, {'particles': 2})
        for n in (1, 2):
            disk.write_frame(n, np.zeros((2, 3), np.float32), np.zeros((2, 3), np.float32), np.arange(2, dtype=np.int32))
        cache_ui._forget_status()
        assert op.invoke(ctx, None) == {'RUNNING_MODAL'} and confirms[-1] == 'Replace the 2 cached frames?'
        disk.manifest_path.write_text('{not json', encoding='utf-8')           # unreadable manifest
        cache_ui._forget_status()
        assert op.invoke(ctx, None) == {'RUNNING_MODAL'} and len(confirms) == 2, confirms
        disk.manifest_path.unlink()                                            # missing manifest, frames left
        cache_ui._forget_status()
        assert op.invoke(ctx, None) == {'RUNNING_MODAL'} and len(confirms) == 3, confirms
        op.resume = True                                                       # resume never replaces frames
        assert op.invoke(ctx, None) == {'FINISHED'} and len(confirms) == 3
    finally:
        cache_ui._cache_dir = real_dir
        tmp.cleanup()

@case
def export_warns_about_frames_that_held_an_older_frame():
    from pathlib import Path
    from warp_sph_realtime import cache_ui
    adapter = cache_ui._adapter()
    folder = Path('unused-cache-dir')
    real = cache_ui._cache_dir, cache_ui.cache_status, cache_ui._blender_output
    stale = {}
    def export_sequence(context, filepath, fmt, mesh, frames):
        adapter._failures.setdefault(str(folder), {}).update(stale)  # what the frame handler records
        return Path(filepath)
    cache_ui._cache_dir = lambda scene: folder
    cache_ui.cache_status = lambda directory, max_age=1.0: ((1, 10), 0)
    cache_ui._blender_output = lambda: NS(find_mesh_object=lambda scene: object(), export_sequence=export_sequence)
    adapter._failures[str(folder)] = {4: 'old failure from scrubbing'}  # cleared before the export
    try:
        op = cache_ui.WM_OT_warp_sph_cache_export()
        op.filepath, op.format = 'out.usdc', 'USD'
        assert op.execute(make_context()) == {'FINISHED'} and op.reports[-1][0] == 'INFO', op.reports
        stale.update({3: 'frame 3 is unreadable', 99: 'outside the export'})
        op = cache_ui.WM_OT_warp_sph_cache_export()
        op.filepath, op.format = 'out.usdc', 'USD'
        assert op.execute(make_context()) == {'FINISHED'}
        level, message = op.reports[-1]
        assert level == 'WARNING' and '1 cached frame(s) could not be read (3)' in message, op.reports
    finally:
        cache_ui._cache_dir, cache_ui.cache_status, cache_ui._blender_output = real
        adapter.clear_playback_failures(folder)

ext.unregister()
assert registered == [] and not hasattr(Object, 'warp_sph') and not hasattr(Scene, 'warp_sph')
print('AUTHORING_OK')
'''


class AuthoringUITest(unittest.TestCase):
    def test_authoring_operators_and_panels_with_fake_bpy(self):
        result = subprocess.run([sys.executable, '-c', AUTHORING], cwd=str(ROOT),
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('AUTHORING_OK', result.stdout)


if __name__ == '__main__':
    unittest.main()
