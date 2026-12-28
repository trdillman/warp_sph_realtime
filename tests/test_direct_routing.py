"""SimSession routes to direct draw and back: start, reset, bake, drop, fallback and fatal errors."""
import subprocess
import sys
from pathlib import Path

import pytest
from test_transport_session import LIFECYCLE

ROOT = Path(__file__).resolve().parents[1]
FAKE = r"""
from warp_sph_realtime import direct_session
made=[];blocked=[]
class Direct:
    is_direct=True;is_shared_sdk=False;backend='VULKAN';retryable=False;label='direct'
    def __init__(self,solver):
        self.solver=solver;self.count=solver.num_particles;self.transport=self;self.reason='';self.dropped=''
        self.close_result='';self.closes=0;self.ticks=0;self.waits=0;self.drops=0;self.fatal=None
    def tick(self,produce,_speeds=None,_split=None):
        if self.fatal:raise self.fatal
        self.ticks+=1;produce('lent');return True
    def draw(self,settings):return True
    def take_new_frame(self):return False
    def capabilities(self):return Capabilities('VULKAN_DIRECT_DRAW',True,self.count,True,'')
    fatal_reason=''
    def close(self):self.closes+=1;self.close_result='completed';return self.close_result
def open_direct(solver,window):
    if blocked:raise direct_session.DirectUnavailable(blocked[0])
    made.append(Direct(solver));return made[-1]
direct_session.open_session=open_direct
def run(**settings):
    ctx=reset();ctx.scene.warp_sph.use_direct_draw=True
    for k,v in settings.items():setattr(ctx.scene.warp_sph,k,v)
    op,result=start(ctx);assert result=={'RUNNING_MODAL'},op.reports
    return ctx,sim_session.get(ctx.scene)
reports=[]
def report(kind,msg):reports.append((next(iter(kind)),msg))
"""

SCENARIOS = r"""
ctx,actual=run()
first=made[-1];assert actual.session is first and len(made)==1
assert actual.tick(ctx,report) and first.ticks==1 and actual.solver.steps>=1
assert actual.reset(ctx,report)
assert len(made)==2 and actual.session is made[1] and first.closes==1,'reset must rebuild the lent buffers'
assert made[1].solver is actual.solver
ctx.scene.warp_sph.particle_count=actual.solver.num_particles*2
assert actual.tick(ctx,report)
assert len(made)==3 and made[1].closes==1 and actual.session is made[2],'resize must rebuild'
actual.stop(ctx);assert made[2].closes==1 and actual.session is None

# mid-run drop: the normal route takes over the same solver
made.clear();ctx,actual=run()
solver=actual.solver;made[0].dropped='Blender replaced the buffer'
assert actual.tick(ctx,report)
assert not getattr(actual.session,'is_direct',False) and made[0].closes==1 and actual.solver is solver
assert 'Blender replaced the buffer' in actual.session.reason
assert any(kind=='WARNING' and 'normal route' in msg for kind,msg in reports),reports
assert actual.reset(ctx,report) and len(made)==1,'a dropped route is not retried within the run'
actual.stop(ctx)

# unavailable at start: normal route with the reason shown
made.clear();blocked.append('requires Blender 5.2.0');ctx,actual=run()
assert not made and not getattr(actual.session,'is_direct',False)
assert 'requires Blender 5.2.0' in actual.session.reason and actual.running
assert actual.reset(ctx,report) and not made
actual.stop(ctx);blocked.clear()

# off by default
made.clear();ctx,actual=run(use_direct_draw=False)
assert not made and not getattr(actual.session,'is_direct',False);actual.stop(ctx)

# a bake runs on the normal route; the rebuild afterwards is direct again
made.clear();ctx,actual=run()
actual._start_bake=lambda *a,**k:True
assert actual.begin_bake(ctx,report,first=1,last=4,resume=False)
assert made[0].closes==1 and not getattr(actual.session,'is_direct',False) and actual.direct_paused
assert actual.reset(ctx,report) is False or len(made)==1
actual.direct_paused=False;actual.bake=None
assert actual.reset(ctx,report) and len(made)==2 and actual.session is made[1]
actual._start_bake=lambda *a,**k:False
assert not actual.begin_bake(ctx,report,first=1,last=4,resume=False)
assert not actual.direct_paused
actual.stop(ctx)

# fatal errors stop the run and ask for a restart
made.clear();ctx,actual=run()
made[0].fatal=FatalTransportError('device lost')
assert not actual.tick(ctx,report)
assert actual.restart_required=='device lost' and made[0].closes==0,'no cleanup calls after a fatal error'
print('DIRECT_ROUTING_OK')
"""


# the normal route fails to show its first frame while taking over: its memory must not be lost
TAKEOVER = r"""
normal=sim_session.transport_session.open_session;opened=[]
def failing(error):
    def open_session(*a,**k):
        session=normal(*a,**k);session.transport.publish_error=error;opened.append(session);return session
    return open_session
def drop():
    made.clear();opened.clear();ctx,actual=run()
    made[0].dropped='gone'
    return ctx,actual

ctx,actual=drop()
sim_session.transport_session.open_session=failing(RuntimeError('publish failed'))
assert not actual.tick(ctx,report)
assert opened[0].transport.closes==1 and made[0].closes==1 and not actual.restart_required

sim_session.transport_session.open_session=normal
ctx,actual=drop()
sim_session.transport_session.open_session=failing(FatalTransportError('event record failed'))
assert not actual.tick(ctx,report)
assert actual.restart_required=='event record failed'
assert opened[0] in sim_session._QUARANTINE,'queued work may still read its scratch array'
assert opened[0].transport.closes==0 and made[0].closes==0
print('DIRECT_ROUTING_OK')
"""


@pytest.mark.parametrize('scenarios', [SCENARIOS, TAKEOVER], ids=['routing', 'failed_takeover'])
def test_direct_draw_routing(scenarios):
    script = LIFECYCLE.split("reset()\next.unregister()")[0] + FAKE + scenarios
    result = subprocess.run([sys.executable, "-"], input=script, cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "DIRECT_ROUTING_OK" in result.stdout
