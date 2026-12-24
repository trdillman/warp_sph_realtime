# Faster neighbour loop: GPU checks, 2026-12-24

`old` is main at 5802ad1, `new` is d2e320a. RTX 4080 SUPER, Windows. Raw lines are in `results.jsonl`.

## Same results

Positions, velocities, particle ids and densities are identical between old and new. The runs outside Blender
hash every tenth step and were repeated, with the same hashes. The run inside Blender hashes positions, velocities
and ids once per timeline frame (3 frames) and was done once per version.

| Scene | Particles | Steps (2 substeps each) |
|---|---|---|
| Collapsing block with a fixed pillar | 1.01, 1.97 and 4.17 million | 200, 100, 60 |
| Same with a spinning pillar | 95,128 | 400 |
| Emitter pouring into a pool | 36,036 growing to 104,823 | 600 |
| Pillars demo inside Blender, 3 timeline frames (positions, velocities, ids) | 1 and 4 million | 82, 123 |

## Speed

| Case | Old | New | Speed-up |
|---|---|---|---|
| One substep, 1.01 million | 5.07 ms | 3.59 ms | 1.41x |
| One substep, 1.97 million | 7.06 ms | 5.11 ms | 1.38x |
| One substep, 4.17 million | 14.24 ms | 11.44 ms | 1.24x |
| One timeline frame in Blender, 1 million | 0.59 s | 0.34 s | 1.73x |
| One timeline frame in Blender, 4 million | 5.32 s | 3.71 s | 1.43x |

Substep figures are the mean of two runs, each the median of 30 or 40 steps, order old, new, old, new. Blender
figures are the mean of three frames of one run each, on blender-gate's hidden desktop. The gate recorded no other
GPU use during the timed runs.

## Tests

The CUDA-related test files: 125 passed, 0 failed, 0 skipped on Warp 1.19.0. An earlier run picked up Warp 1.16.0,
which the add-on does not support (124 passed, 1 refused that version), and is not counted.

## Setup

- Headless: Warp 1.19.0, Python 3.13.13. `compare_solvers.py`.
- Blender: stock 5.2.0 LTS with its own Warp 1.18.0, Vulkan, isolated profiles. `blender_timing.py`. Zip SHA-256: old
  `824be1db0b49e0a317c155338b2b375542bebd6952df757da4024d6d08b6e955`, new
  `5f9dd2c3759435036d18ce38cd0051b377de8fb731da28c91833799661e9c943`.
- GPU time: about 8 minutes in total.

Not run: Warp 1.20 on the GPU (CPU tests only), Blender 5.3, the M5 check, a long run.
