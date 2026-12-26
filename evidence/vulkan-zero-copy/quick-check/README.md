# M5 quick check (everyday, gate-only)

A shorter version of the M5 requalification harness in `../20261126-requal/`. Use it for regular regression checks.
Use the full harness when preparing a release: **a quick pass is not a requalification.**

## What it runs
Vulkan lane only. It keeps every pass/fail gate except the cross-backend image comparison:
texture parity, same-backend images, the 50-cycle lifecycle checks, the fault matrix, the mocked fatal case,
and the 4M zero-copy latency gate (completed-transport p95 <= 16.67 ms, 3000 samples after 300 warm-up, zero drops).

## What it skips (all report-only in the full protocol)
The OpenGL lane and cross-backend images, the Readback (CPU copy) baselines, and the 0.5M / 1M / 2M benchmark sizes
(so the informational 2 ms figure at <= 1M is not produced). Measured on Tyler's PC: 7.7 minutes from build to verdict, against about 45 for the full run.

## Prerequisites (paths are Tyler's PC; edit them in `m5_build.py` and `m5_probe.py` for another machine)
Windows GPU PC with blender-gate; the exact Blender 5.2.0 `fbe6228777e7` build and its `.pdb` at the `EXE` path in
`m5_build.py` (the build refuses any other build); the locked Warp 1.17.0 wheel at the `WHEEL` path in `m5_probe.py`;
Python with NumPy for `m5_verify.py`; the PC otherwise idle.

## How to run
    python harness/m5_build.py
    python harness/m5_run.py vulkan --quick
    python harness/m5_verify.py --quick

Every check gets its own folder, `runs/<timestamp>/` (named in `latest.txt`), so repeating the three commands never collides and earlier evidence is kept. To re-verify an older one, set `M5_QUICK_RUN=<timestamp>`. A contaminated lease (other programs briefly used the GPU) with every other gate passing prints `QUICK PASS, TIMING UNVERIFIED` and sets `timing_unverified` in the verdict (`lease_clean_exclusive` still reads false in the gates list, which is accurate); rerun if the timing matters. A missing or non-exclusive lease report, or any other failed gate, is `QUICK FAIL`. The full release requalification stays strict.
Output is in `runs/<timestamp>/quick/vulkan/`; the verdict is `runs/<timestamp>/m5-quick-verdict.json` with a note saying it is a quick check.
`m5_run.py --quick` sets `BGATE_SPEED=1` itself, so the Blender window is on the visible desktop. Do not cover or touch it while it runs: a covered window collects no timing samples.
Counts, sample sizes and thresholds are the same as the full protocol; the harness files are copies of the frozen
ones with only the `--quick` switches added (`M5_QUICK` in `m5_probe.py`, `--quick` in `m5_run.py` and `m5_verify.py`) and
`TimedOps.pack` following the add-on's `WarpOps.pack`, which takes a value per particle since shared core 1.6. The next
release freeze of the full harness needs that same line.
