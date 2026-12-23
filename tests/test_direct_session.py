"""DirectSession with a real CPU solver and a fake SDK handle: hand-over, hand-back and failures."""
import numpy as np
import pytest
import warp as wp

from tests.test_lent_positions import CASES, DEVICE
from warp_sph_realtime import direct_session
from warp_sph_realtime.direct_session import DirectSession, DirectUnavailable
from warp_sph_realtime.render.transport import COMPLETED, FAILED, FatalTransportError, process_state


class SdkFatal(RuntimeError):
    pass


class Handle:
    """The SDK writable transport's contract, without a GPU."""

    def __init__(self, count):
        self.arrays = [wp.zeros(count, dtype=wp.vec3, device=DEVICE) for _ in range(2)]
        self.mode, self.mode_reason = 'direct', ''
        self.newest, self.pending, self.shown, self.frame = None, None, None, -1
        self.on_release, self.closed, self.busy, self.commit_error = None, '', False, None

    def lend(self, on_release):
        self.on_release = on_release
        return tuple(self.arrays)

    def seed(self, positions):
        for a in self.arrays:
            wp.copy(a, positions)

    def acquire(self):
        if self.busy or self.closed:
            return None
        free = [a for a in self.arrays if a is not self.shown]
        self.pending = next((a for a in free if a is not self.newest), free[0])
        return self.pending

    def commit(self, array):
        if self.commit_error:
            raise self.commit_error
        assert array is self.pending
        self.newest, self.pending, self.frame = array, None, self.frame + 1

    def newest_frame(self):
        return self.frame

    def draw(self, shader, *, advance=True):
        if advance:
            self.shown = self.newest
        return self.shown

    def drop(self, reason):
        self.mode, self.mode_reason = 'dropped', reason

    def close(self):
        if not self.closed:
            try:
                if self.on_release:
                    self.on_release(self.newest)
                self.closed = COMPLETED
                for a in self.arrays:
                    a.fill_(np.nan)  # freed memory: nothing may read it after this
            except Exception:
                self.closed = FAILED
        return self.closed


class Renderer:
    def __init__(self):
        self.drawn, self.freed = [], 0

    def draw(self, source, settings):
        self.drawn.append((source.count, source.scale))
        return source.draw('shader', True)

    def free(self):
        self.freed += 1


@pytest.fixture(autouse=True)
def _healthy(monkeypatch):
    state = process_state()
    monkeypatch.setattr(state, 'restart_required', '')
    monkeypatch.setattr(state, 'quarantine', [])


def make(case='emitter', handle=None):
    solver = CASES[case]()
    handle = handle or Handle(solver.num_particles)
    session = DirectSession(handle, solver, Renderer(), sdk_fatal=SdkFatal)
    return session, solver, handle


def test_attach_shows_the_current_state_without_touching_it():
    session, solver, handle = make('scene')
    home, before = solver.pos_sim, solver.pos_sim.numpy().copy()
    session.attach()
    assert solver.pos_sim is handle.newest and solver.pos_sim is not home
    assert np.array_equal(handle.newest.numpy(), before)
    assert session.take_new_frame() and not session.take_new_frame()


def test_ticks_match_a_normal_run_and_close_returns_the_state():
    session, solver, handle = make()
    plain = CASES['emitter']()
    out = wp.zeros(plain.num_particles, dtype=wp.vec3, device=DEVICE)
    session.attach()
    home = solver._home

    def produce(target):
        solver.step(target)
        solver.step(target)

    for i in range(10):
        if i % 3:
            session.draw(None)
        assert session.tick(produce)
        plain.step(out)
        plain.step(out)
    newest = handle.newest.numpy().copy()
    assert session.close() == COMPLETED and session.close() == COMPLETED
    assert solver.pos_sim is home and not solver.positions_lent and session.renderer.freed == 1
    assert np.array_equal(home.numpy(), newest)
    assert np.array_equal(home.numpy()[:plain.active_count], out.numpy()[:plain.active_count])


def test_a_busy_display_skips_the_tick_without_stepping():
    session, solver, handle = make()
    session.attach()
    handle.busy = True
    assert not session.tick(lambda target: pytest.fail('must not simulate'))
    assert session.waits == 1


def test_a_drop_stops_ticking_and_drawing_and_still_returns_the_state():
    session, solver, handle = make()
    session.attach()
    session.tick(solver.step)
    newest = handle.newest.numpy().copy()
    handle.drop('Blender replaced the buffer')
    assert session.dropped == 'Blender replaced the buffer'
    assert not session.tick(lambda target: pytest.fail('dropped'))
    assert not session.draw(None) and not session.capabilities().ready
    assert session.close() == COMPLETED
    assert np.array_equal(solver.pos_sim.numpy(), newest) and session.dropped == ''


@pytest.mark.parametrize('error', [RuntimeError('CUDA error'), SdkFatal('device lost')])
def test_a_failed_step_or_commit_is_fatal(error):
    session, solver, handle = make()
    session.attach()
    if isinstance(error, SdkFatal):
        handle.commit_error = error
        produce = solver.step
    else:
        def produce(target):
            raise error
    with pytest.raises(FatalTransportError):
        session.tick(produce)


def test_a_producer_that_does_not_write_the_lent_buffer_is_fatal():
    session, solver, handle = make()
    session.attach()
    with pytest.raises(FatalTransportError, match='lent buffer'):
        session.tick(lambda target: None)


def test_no_hand_back_once_cuda_state_is_unknown():
    session, solver, handle = make()
    session.attach()
    process_state().restart_required = 'device lost'
    assert session.close() == FAILED
    assert solver.positions_lent and not np.isnan(solver.pos_sim.numpy()).any()


def test_unavailable_at_attach_gives_the_solver_its_memory_back():
    session, solver, handle = make()
    home = solver.pos_sim
    handle.busy = True
    with pytest.raises(DirectUnavailable):
        session.attach()
    assert solver.pos_sim is home and handle.closed == COMPLETED and not solver.positions_lent


def test_an_unexpected_attach_error_is_fatal_and_keeps_everything():
    session, solver, handle = make()
    handle.commit_error = ValueError('boom')
    with pytest.raises(FatalTransportError):
        session.attach()
    assert not handle.closed and session in process_state().quarantine


def test_unit_scale_is_applied_when_drawing_not_by_copying():
    session, solver, handle = make('unit_scale')
    session.attach()
    session.draw(None)
    assert session.renderer.drawn == [(solver.num_particles, pytest.approx(100.0))]


def test_a_drawing_error_drops_to_the_normal_route_instead_of_stopping_the_run():
    session, solver, _handle = make()
    session.attach()

    def broken(source, settings):
        raise TypeError('shader rejected a uniform')

    session.renderer.draw = broken
    assert session.draw(None) is False
    assert 'shader rejected a uniform' in session.dropped
    assert session.tick(solver.step) is False  # nothing more is computed into the lent buffers
    assert session.close() == COMPLETED and not solver.positions_lent


def test_another_window_runs_no_drawing_passes(monkeypatch):
    session, _solver, _handle = make()
    session.attach()
    session._window = 7
    monkeypatch.setattr(direct_session, '_current_window', lambda: 8)
    assert session.draw(None) is False and session.renderer.drawn == []
    assert not session.dropped
