# M5 quick check (everyday, gate-only)

A shorter version of the M5 requalification harness in `../20261126-requal/`. Use it for regular regression checks.
Use the full harness when preparing a release: **a quick pass is not a requalification.**

## What it runs
Vulkan lane only. It keeps every pass/fail gate except the cross-backend image comparison:
texture parity, same-backend images, the 50-cycle lifecycle checks, the fault matrix, the mocked fatal case,
and the 4M zero-copy latency gate (completed-transport p95 <= 16.67 ms, 3000 samples after 300 warm-up, zero drops).

## What it skips (all report-only in the full protocol)
The OpenGL lane and cross-backend images, the Readback (CPU copy) baselines, and the 0.5M / 1M / 2M benchmark sizes
(so the informational 2 ms figure at <= 1M is not produced). Expect roughly 20 minutes instead of about 45.

## How to run (Windows GPU PC, blender-gate lease, PC otherwise idle)
    python harness/m5_build.py
    python harness/m5_run.py vulkan --quick
    python harness/m5_verify.py --quick

Output goes to `quick/vulkan/`; the verdict is `m5-quick-verdict.json` with a note saying it is a quick check.
Counts, sample sizes and thresholds are the same as the full protocol; the harness files are copies of the frozen
ones with only the `--quick` switches added (`M5_QUICK` in `m5_probe.py`, `--quick` in `m5_run.py` and `m5_verify.py`).
