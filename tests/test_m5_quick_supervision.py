import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.mark.skipif(sys.platform != "win32", reason="uses the Windows Job API")
def test_m5_assignment_failure_kills_and_reaps_uncontained_child(tmp_path, monkeypatch):
    harness = Path(__file__).resolve().parents[1] / "evidence/vulkan-zero-copy/quick-check/harness"
    monkeypatch.syspath_prepend(str(harness))
    spec = importlib.util.spec_from_file_location("m5_run_test", harness / "m5_run.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)

    (tmp_path / "package.json").write_text(
        json.dumps({"blender": "blender.exe", "lanes": {"vulkan": {"env": {}}}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(runner.m5_quickdir, "run_dir", lambda: tmp_path)
    monkeypatch.setattr(runner.c.windll.kernel32, "SetThreadExecutionState", Mock())
    child = Mock(pid=123, **{"poll.return_value": None})
    monkeypatch.setattr(runner.subprocess, "Popen", Mock(return_value=child))
    monkeypatch.setattr(runner.sup, "open_process", Mock(return_value=101))
    monkeypatch.setattr(runner.sup, "create_job", Mock(return_value=202))
    monkeypatch.setattr(runner.sup, "set_info", Mock(return_value=True))
    monkeypatch.setattr(runner.sup, "assign", Mock(side_effect=OSError("assignment failed")))
    close = Mock()
    monkeypatch.setattr(runner.sup, "close", close)

    with pytest.raises(OSError, match="assignment failed"):
        runner.main("vulkan", quick=True)

    child.kill.assert_called_once_with()
    child.wait.assert_called_once_with(timeout=10)
    assert [call.args for call in close.call_args_list] == [(101,), (202,)]
    assert runner.subprocess.Popen.call_args.kwargs["stdout"].closed
