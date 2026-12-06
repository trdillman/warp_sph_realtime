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


def test_quick_build_rejects_pinned_run_without_changing_latest(tmp_path, monkeypatch):
    harness = Path(__file__).resolve().parents[1] / "evidence/vulkan-zero-copy/quick-check/harness"
    monkeypatch.syspath_prepend(str(harness))
    import m5_quickdir  # pyright: ignore[reportMissingImports]

    monkeypatch.setattr(m5_quickdir, "BASE", tmp_path)
    latest = tmp_path / "latest.txt"
    latest.write_text("recent", encoding="utf-8")
    monkeypatch.setenv("M5_QUICK_RUN", "older")
    assert m5_quickdir.run_dir() == tmp_path / "runs" / "older"
    with pytest.raises(RuntimeError, match="Clear M5_QUICK_RUN"):
        m5_quickdir.run_dir(create=True)
    assert latest.read_text(encoding="utf-8") == "recent"
    assert not (tmp_path / "runs").exists()


def test_full_verifier_points_to_nested_run_evidence(tmp_path, monkeypatch):
    harness = Path(__file__).resolve().parents[1] / "evidence/vulkan-zero-copy/quick-check/harness"
    monkeypatch.syspath_prepend(str(harness))
    import m5_quickdir  # pyright: ignore[reportMissingImports]

    rel = Path("evidence/vulkan-zero-copy/quick-check/runs/20261205-224400")
    out = tmp_path / rel
    out.mkdir(parents=True)
    monkeypatch.setattr(m5_quickdir, "run_dir", lambda: out)
    monkeypatch.setattr(sys, "argv", ["m5_verify.py"])
    spec = importlib.util.spec_from_file_location("m5_full_verify_test", harness / "m5_verify.py")
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    monkeypatch.setattr(verifier, "ROOT", tmp_path)
    monkeypatch.setattr(verifier, "BENCH", tmp_path / "reports")
    assert verifier.main() == 1  # no lane evidence was supplied
    report = next(verifier.BENCH.glob("*.md")).read_text(encoding="utf-8")
    assert f"Source: `{rel.as_posix()}/runs/`." in report
