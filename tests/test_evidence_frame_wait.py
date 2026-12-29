"""Exercise the installed-window helper's modal acknowledgement without Blender."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest


def helper(session, *, now=None):
    path = Path(__file__).parents[1] / 'evidence/several-windows-20261224/windows_check.py'
    tree = ast.parse(path.read_text(encoding='utf8'))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'to_frame')
    requested = []
    scene = SimpleNamespace(frame_set=requested.append,
                            render=SimpleNamespace(fps=120, fps_base=1))
    pauses = []

    def pause(seconds):
        pauses.append(seconds)
        yield 'settle'

    env = dict(sess=lambda: session, scene=lambda: scene, redraw=lambda: None,
               time=SimpleNamespace(time=now or (lambda: 0)), pause=pause)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), 'exec'), env)
    return env['to_frame'], requested, pauses


def state(**changes):
    values = dict(start_frame=1, running=True, last_error='stopped', timeline_status='waiting',
                  _timeline_fps=24, _timeline_target=1, _timeline_seek_pending=False,
                  _timeline_elapsed=0., _output_pending=False)
    values.update(changes)
    return SimpleNamespace(**values)


def test_scene_fps_edit_does_not_complete_session_early():
    s = state(_timeline_target=25, _timeline_elapsed=.25)
    to_frame, requested, pauses = helper(s)
    run = to_frame(24)
    assert next(run) == .001
    assert requested == [25]
    assert not pauses
    s._timeline_elapsed = 1.
    assert next(run) == 'settle'


def test_stopped_completed_session_is_rejected():
    s = state(running=False, _timeline_target=6, _timeline_elapsed=1.)
    to_frame, _, pauses = helper(s)
    with pytest.raises(RuntimeError, match='run stopped while stepping: stopped'):
        next(to_frame(5))
    assert not pauses


def test_backward_seek_waits_for_acknowledgement_replay_and_publication():
    s = state(_timeline_target=21, _timeline_elapsed=20 / 24)
    to_frame, requested, pauses = helper(s)
    run = to_frame(5)
    assert next(run) == .001
    assert requested == [6]
    assert not pauses
    s._timeline_target = 6
    s._timeline_seek_pending = True
    s._timeline_elapsed = 0.
    assert next(run) == .001
    s._timeline_seek_pending = False
    s._timeline_elapsed = 5 / 24
    s._output_pending = True
    assert next(run) == .001
    s._output_pending = False
    assert next(run) == 'settle'


def test_unacknowledged_seek_times_out():
    s = state(_timeline_target=21, _timeline_elapsed=20 / 24)
    ticks = iter([0., 2.])
    to_frame, _, _ = helper(s, now=lambda: next(ticks))
    with pytest.raises(RuntimeError, match='frame 5 not reached: waiting'):
        next(to_frame(5, timeout=1.))


def test_backward_reset_adopts_new_session_fps_before_completion():
    s = state(_timeline_target=21, _timeline_elapsed=20 / 24)
    to_frame, _, _ = helper(s)
    run = to_frame(5)
    assert next(run) == .001
    # SimSession.reset keeps the object but rebases its captured clock.
    s._timeline_fps = 120
    s._timeline_target = 6
    s._timeline_elapsed = 5 / 120
    assert next(run) == 'settle'
