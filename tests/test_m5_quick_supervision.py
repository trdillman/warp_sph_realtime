import ast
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


@pytest.mark.parametrize(
    ("samples", "lease", "exit_code", "timing_unverified"),
    [
        (3000, ("exclusive", "clean"), 0, False),
        (3000, ("exclusive", "contaminated"), 0, True),
        (2999, ("exclusive", "clean"), 1, False),
        (2999, ("exclusive", "contaminated"), 1, False),
        (None, ("exclusive", "clean"), 1, False),
        (3000, ("shared", "clean"), 1, False),
        (3000, None, 1, False),
    ],
)
def test_quick_verdict_requires_complete_sample_count(
    tmp_path, monkeypatch, capsys, samples, lease, exit_code, timing_unverified
):
    harness = Path(__file__).resolve().parents[1] / "evidence/vulkan-zero-copy/quick-check/harness"
    monkeypatch.syspath_prepend(str(harness))
    import m5_quickdir  # pyright: ignore[reportMissingImports]

    monkeypatch.setattr(m5_quickdir, "run_dir", lambda: tmp_path)
    monkeypatch.setattr(sys, "argv", ["m5_verify.py", "--quick"])
    spec = importlib.util.spec_from_file_location("m5_quick_verify_test", harness / "m5_verify.py")
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)

    lane = tmp_path / "quick/vulkan"
    lane.mkdir(parents=True)
    timing = {
        "kind": "interop", "count": 4194304, "status": "COMPLETE", "drops": 0,
        "completed_missing": 0, "completed_latency_ms": {"p95": 10.0},
    }
    if samples is not None:
        timing["samples"] = samples
    receipts = {
        "bench.json": [timing],
        "probe.json": {"status": "DONE"},
        "supervisor.json": {"reason": "natural_exit", "exit_code": 0},
        "parity.json": [{"kind": "interop", "exact": True, "padding_zero": True, "close": "completed"}],
        "faults.json": {"all_pass": True},
        "fatal.json": {"pass": True},
    }
    if lease:
        receipts["bgate-report.json"] = dict(zip(("cls", "verdict"), lease, strict=True))
    for name, receipt in receipts.items():
        (lane / name).write_text(json.dumps(receipt), encoding="utf-8")
    monkeypatch.setattr(verifier, "images", lambda: ([{"pass": True}], {"vulkan": 1}))
    monkeypatch.setattr(verifier, "envelope", lambda _: {"pass": True})

    assert verifier.main() == exit_code
    output = capsys.readouterr().out
    assert ("QUICK FAIL" if exit_code else "QUICK PASS") in output
    assert ("TIMING UNVERIFIED" in output) is timing_unverified
    verdict = json.loads((tmp_path / "m5-quick-verdict.json").read_text(encoding="utf-8"))
    assert verdict["m5_pass"] is (exit_code == 0)
    assert verdict["timing_unverified"] is timing_unverified
    assert verdict["gates"]["latency_gate"] is (samples == 3000)


def test_quick_probe_pack_override_takes_what_the_transport_passes():
    root = Path(__file__).resolve().parents[1]

    def pack_arguments(path, class_name):
        tree = ast.parse((root / path).read_text(encoding="utf-8"))
        owner = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == class_name)
        pack = next(n for n in owner.body if isinstance(n, ast.FunctionDef) and n.name == "pack")
        return [a.arg for a in pack.args.args], [ast.literal_eval(d) for d in pack.args.defaults]

    probe = pack_arguments("evidence/vulkan-zero-copy/quick-check/harness/m5_probe.py", "TimedOps")
    assert probe == pack_arguments("warp_sph_realtime/render/transport_vulkan.py", "WarpOps")
