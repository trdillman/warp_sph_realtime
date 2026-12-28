import pytest

from warp_sph_realtime.timeline import needs_step


def test_initial_pause_and_frame_target_do_not_run_free():
    assert not needs_step(1, 1, 24, 0, 0.002)
    assert needs_step(2, 1, 24, 0, 0.002)
    assert not needs_step(2, 1, 24, 0.042, 0.002)


def test_full_solver_step_includes_substeps_and_skipped_frames():
    elapsed = 0.0
    steps = 0
    while needs_step(4, 1, 24, elapsed, 0.001 * 4):
        elapsed += 0.004
        steps += 1
    assert steps == 32
    assert 0 <= elapsed - 3 / 24 < 0.004
    assert not needs_step(2, 1, 24, elapsed, 0.004)


@pytest.mark.parametrize('fps,step', [(0, 0.1), (24, 0), (float('nan'), 0.1)])
def test_invalid_timing_rejects(fps, step):
    with pytest.raises(ValueError):
        needs_step(2, 1, fps, 0, step)


def test_step_longer_than_frame_rejects_instead_of_silent_zero_step():
    with pytest.raises(ValueError, match='exceeds a timeline frame'):
        needs_step(2, 1, 24, 0, 0.1)


def test_real_session_timeline_pause_seek_backpressure_and_reset():
    import subprocess
    import sys
    from pathlib import Path

    from test_transport_session import LIFECYCLE

    extra = r'''
ctx=reset()
ctx.screen.is_animation_playing=False
ctx.scene.frame_current=1
ctx.scene.frame_start=1
ctx.scene.frame_end=200
ctx.scene.render=NS(fps=25,fps_base=1.0)
Solver.fps=24.0  # real demo solver legacy field must not override accepted scene FPS
ctx.scene.frame_set=lambda f:setattr(ctx.scene,'frame_current',f)
op,result=start(ctx)
assert result=={'RUNNING_MODAL'}
rt=sim_session.get(ctx.scene)
for _ in range(4):rt.tick(ctx,lambda *a:None)
assert rt.solver.steps==0 and rt.paused
ctx.scene.frame_set(2)
rt.session.transport.ready=False
rt.tick(ctx,lambda *a:None)
assert rt.solver.steps==0 and rt._timeline_elapsed==0
rt.session.transport.ready=True
for _ in range(30):rt.tick(ctx,lambda *a:None)
assert rt.solver.steps==20,(rt.solver.steps,rt._timeline_elapsed)
ctx.screen.is_animation_playing=True
ctx.scene.frame_set(4)
for _ in range(60):rt.tick(ctx,lambda *a:None)
assert rt.solver.steps==60
ctx.scene.frame_set(100)
for _ in range(3):rt.tick(ctx,lambda *a:None)
before_pause=rt.solver.steps
assert before_pause==108  # bounded 16-step batches, not one publication per tiny step
ctx.screen.is_animation_playing=False
ctx.scene.frame_set(101)  # final playback frame can arrive together with Pause
for _ in range(30):rt.tick(ctx,lambda *a:None)
assert rt.solver.steps==before_pause,'timeline Pause must cancel unfinished playback catchup'
assert rt._timeline_elapsed==before_pause*0.002 or abs(rt._timeline_elapsed-before_pause*0.002)<1e-10
ctx.screen.is_animation_playing=True
ctx.scene.frame_set(102)
rt.tick(ctx,lambda *a:None)
before_pause=rt.solver.steps
def cancel_playback(**kwargs):ctx.screen.is_animation_playing=False;return {'FINISHED'}
def play_timeline():ctx.screen.is_animation_playing=True;return {'FINISHED'}
bpy.ops.screen=NS(animation_cancel=cancel_playback,animation_play=play_timeline)
assert addon.WM_OT_warp_sph_pause().execute(ctx)=={'FINISHED'}
ctx.scene.frame_set(103)
for _ in range(30):rt.tick(ctx,lambda *a:None)
assert rt.solver.steps==before_pause and rt.paused,'addon Pause must cancel physics backlog'
assert addon.WM_OT_warp_sph_pause().execute(ctx)=={'FINISHED'}
assert ctx.screen.is_animation_playing
rt.tick(ctx,lambda *a:None)
assert rt.solver.steps==before_pause+16,'addon Resume must use timeline playback'
assert addon.WM_OT_warp_sph_step_frame().execute(ctx)=={'FINISHED'}
before_step=rt.solver.steps
rt.tick(ctx,lambda *a:None)
assert rt.solver.steps==before_step+16 and not ctx.screen.is_animation_playing
ctx.screen.is_animation_playing=False
rt.tick(ctx,lambda *a:None)
ctx.scene.frame_set(4)  # explicit paused seek may evaluate the requested frame
for _ in range(65):rt.tick(ctx,lambda *a:None)
assert rt.solver.steps==60
ctx.screen.is_animation_playing=False
for _ in range(3):rt.tick(ctx,lambda *a:None)
assert rt.solver.steps==60
ctx.scene.warp_sph.particle_count=2000
for _ in range(65):rt.tick(ctx,lambda *a:None)
assert rt.start_frame==1 and ctx.scene.frame_current==4 and rt.solver.steps==60
ctx.scene.frame_set(2)
for _ in range(30):rt.tick(ctx,lambda *a:None)
assert rt.solver.steps==20 and ctx.scene.frame_current==2
rt._held_batch=(1,0.002)  # a batch held open for the next tick, then settings that no longer fit one frame
ctx.scene.frame_set(3)
ctx.scene.warp_sph.substeps=1000
rt.tick(ctx,lambda *a:None)
assert rt._held_batch==(0,0.0) and rt._output_pending,'refused settings hid the state already simulated'
ctx.scene.warp_sph.substeps=2
ctx.scene.frame_set(2)
for _ in range(30):rt.tick(ctx,lambda *a:None)
assert rt.solver.steps==20 and not rt._output_pending
rt._timeline_rebuild=True  # legacy bake completion invalidates the solver clock
ctx.screen.is_animation_playing=True
for _ in range(30):rt.tick(ctx,lambda *a:None)
assert rt.solver.steps==20 and not rt._timeline_rebuild
assert not ctx.screen.is_animation_playing
assert rt.reset(ctx,lambda *a:None) and ctx.scene.frame_current==1
assert rt.solver.steps==0
ctx.scene.render.fps=50  # reset-only edit must not retime the accepted run
ctx.scene.frame_set(2)
for _ in range(30):rt.tick(ctx,lambda *a:None)
assert rt.solver.steps==20,'FPS edit retimed timeline before Reset'
ctx.scene.frame_end=2
assert addon.WM_OT_warp_sph_step_frame().execute(ctx)=={'FINISHED'}
for _ in range(3):rt.tick(ctx,lambda *a:None)
assert not rt.step_once,'completed end-frame step left bake admission blocked'
assert rt.reset(ctx,lambda *a:None)
ctx.scene.frame_set(2)
for _ in range(20):rt.tick(ctx,lambda *a:None)
assert rt.solver.steps==10,'Reset failed to accept new FPS'
real_reset=rt.reset
attempts=[]
rt.reset=lambda context,report:attempts.append('attempt') or False
ctx.scene.frame_set(1)
ctx.screen.is_animation_playing=True
for _ in range(30):rt.tick(ctx,lambda *a:None)
assert len(attempts)==1 and rt._timeline_rebuild and rt._timeline_reset_failed
assert not ctx.screen.is_animation_playing
rt.reset=real_reset
assert rt.reset(ctx,lambda *a:None) and not rt._timeline_reset_failed
ctx.scene.frame_set(2)
for _ in range(20):rt.tick(ctx,lambda *a:None)
assert rt.solver.steps==10,'manual Reset did not recover failed rewind'
rt.stop(ctx)
ctx.scene.frame_current=10
op,result=start(ctx)
assert ctx.scene.frame_current==1 and sim_session.get(ctx.scene).start_frame==1
sim_session.get(ctx.scene).stop(ctx)
print('TIMELINE_OK')
'''
    script = LIFECYCLE.split("reset()\next.unregister()")[0] + extra
    result = subprocess.run([sys.executable, '-'], input=script, text=True, capture_output=True,
                            cwd=Path(__file__).resolve().parents[1], timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'TIMELINE_OK' in result.stdout


def test_admitted_batch_caps_colliders_and_partial_failure():
    import subprocess
    import sys
    from pathlib import Path

    from test_transport_session import LIFECYCLE

    extra = r'''
ctx=reset()
ctx.screen.is_animation_playing=False
ctx.scene.frame_current=ctx.scene.frame_start=1
ctx.scene.frame_end=200
ctx.scene.render=NS(fps=24,fps_base=1.0)
ctx.scene.frame_set=lambda f:setattr(ctx.scene,'frame_current',f)
Solver.dt=0.00165
op,result=start(ctx)
rt=sim_session.get(ctx.scene)
rt.tick(ctx,lambda *a:None)  # publish initial state
clock=[sim_session.time.perf_counter()]
real_time=sim_session.time
sim_session.time=NS(perf_counter=lambda:clock[0])
ctx.scene.frame_set(2)
rt.active_demo=sim_session.CUSTOM_SCENE
samples=[]
def sync(solver):
    samples.append(solver.steps)
    ctx.scene.frame_set(99)  # helper sampling must restore requested playhead
rt._sync_colliders=sync
rt.session.transport.ready=False
frame=rt.session.transport.frame
rt.tick(ctx,lambda *a:None)
assert rt.solver.steps==0 and not samples and rt._timeline_elapsed==0
rt.session.transport.ready=True
rt.tick(ctx,lambda *a:None)
assert rt.solver.steps==13 and rt.step_count==13
assert rt.session.transport.frame==frame+1,'13 physics steps must share one publication'
assert samples==list(range(13)) and ctx.scene.frame_current==2
assert abs(rt._timeline_elapsed-0.0429)<1e-10
rt.tick(ctx,lambda *a:None)
assert rt.solver.steps==13  # never run beyond requested target
ctx.scene.frame_set(3)
real_tick=rt.session.tick
def defer_output(produce, _speeds=None, _split=None):
    produce(rt.session.positions)
    return False
rt.session.tick=defer_output
rt.tick(ctx,lambda *a:None)
assert rt.solver.steps==26 and rt.step_count==26 and rt._output_pending
assert abs(rt._timeline_elapsed-0.0858)<1e-10,'admitted physics cannot vanish when output defers'
rt.session.tick=real_tick
rt.tick(ctx,lambda *a:None)
assert rt.solver.steps==26 and not rt._output_pending,'publication retry must copy, not repeat physics'
ctx.scene.frame_set(4)
rt._timeline_elapsed=3/24-0.001
rt.tick(ctx,lambda *a:None)
assert rt.solver.steps==27,'partial target needs only one step'
ctx.screen.is_animation_playing=True
ctx.scene.frame_set(100)
rt._timeline_elapsed=0
Solver.dt=0.00001
rt.tick(ctx,lambda *a:None)
assert rt.solver.steps==43,'hard cap must limit to16 even when CPU clock is frozen'
Solver.dt=0.005  # one frame needs5steps, stop at <one-step overshoot
rt.tick(ctx,lambda *a:None)
assert rt.solver.steps==48
# An adaptive step changes dt as each call returns: the clock adds what every call really covered.
real_step=rt.solver.step
sizes=iter([0.004,0.006,0.008]+[0.005]*20)
def adapting(out,use_graph=True):
    real_step(out,use_graph=use_graph)
    Solver.dt=next(sizes)
rt.solver.step=adapting
rt._timeline_elapsed=98/24  # playhead 100 is one frame away
rt.tick(ctx,lambda *a:None)
assert rt.solver.steps==52,rt.solver.steps  # 10+8+12+16 ms pass the frame's 41.7 ms
assert abs(rt._timeline_elapsed-98/24-0.046)<1e-10,rt._timeline_elapsed
rt.solver.steps=48
rt.solver.step=real_step
rt._timeline_elapsed=0
def expensive(out,use_graph=True):
    real_step(out,use_graph=use_graph)
    clock[0]+=0.02
rt.solver.step=expensive
Solver.dt=0.00165
rt.tick(ctx,lambda *a:None)
assert rt.solver.steps==49,'host budget must yield after one expensive step'
assert rt.frame_time_ms>0
# With an adaptive step the CPU waits for the GPU, so that budget ends most calls: the batch goes on over several
# ticks and is published once, not after every call.
rt.scene.warp_sph.adaptive_step=rt.solver.adaptive_step=True
frame,steps=rt.session.transport.frame,rt.solver.steps
for n in range(1,13):
    rt.tick(ctx,lambda *a:None)
    assert rt.solver.steps==steps+n and rt.session.transport.frame==frame and not rt._output_pending
rt.tick(ctx,lambda *a:None)
assert rt.solver.steps==steps+13 and rt.session.transport.frame==frame+1  # 13 calls fill the 41.7 ms frame
rt.tick(ctx,lambda *a:None)
assert rt.session.transport.frame==frame+1
ctx.screen.is_animation_playing=False  # pausing inside a batch still shows the state it reached
for _ in range(3):rt.tick(ctx,lambda *a:None)
assert rt.solver.steps==steps+14 and rt.session.transport.frame==frame+2
ctx.screen.is_animation_playing=True
rt.session.can_hold=False  # direct draw and the shared SDK publish what they were given
rt.tick(ctx,lambda *a:None)
assert rt.solver.steps==steps+15 and rt.session.transport.frame==frame+3
rt.scene.warp_sph.adaptive_step=rt.solver.adaptive_step=False
start_steps=rt.solver.steps
def fail_mid_batch(out,use_graph=True):
    if rt.solver.steps==start_steps+2:raise RuntimeError('mid-batch CUDA failure')
    real_step(out,use_graph=use_graph)
rt.solver.step=fail_mid_batch
frame=rt.session.transport.frame
assert not rt.tick(ctx,lambda *a:None)
assert not rt.running and rt.restart_required,'partial failed batch must stop and poison CUDA session'
sim_session.time=real_time
# Validation failure still publishes the last completed state held across timer ticks.
ctx=reset()
ctx.screen.is_animation_playing=False
ctx.scene.frame_current=ctx.scene.frame_start=1
ctx.scene.frame_end=200
ctx.scene.render=NS(fps=24,fps_base=1.0)
ctx.scene.frame_set=lambda f:setattr(ctx.scene,'frame_current',f)
op,result=start(ctx)
rt=sim_session.get(ctx.scene)
rt.tick(ctx,lambda *a:None)
ctx.scene.frame_set(5)
Solver.dt=1.0
shown=[]
rt._show_held=lambda:shown.append(True)
rt.tick(ctx,lambda *a:None)
assert shown==[True], 'invalid timeline settings must publish held physics'
print('BATCH_OK')
'''
    script = LIFECYCLE.split("reset()\next.unregister()")[0] + extra
    result = subprocess.run([sys.executable, '-'], input=script, text=True, capture_output=True,
                            cwd=Path(__file__).resolve().parents[1], timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'BATCH_OK' in result.stdout
