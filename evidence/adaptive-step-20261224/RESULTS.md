# Adaptive Time Step: PC results, 2026-12-24

RTX 4080 SUPER, Windows, shared GPU lease, no other GPU load seen. Headless runs: Warp 1.19.0. Blender runs: stock
5.2 (fbe6228777e7), Vulkan, its bundled Warp 1.18.0, isolated profile. One run per row unless it says otherwise.

## Solver alone (`compare_steps.py`)

| Case | Particles | Step | Substeps | Solver time | Outcome |
|---|---|---|---|---|---|
| paddle-100k, 1.5 s | 86,536 | fixed | 2738 | 1.46 s | |
| | | adaptive | 2110 | 1.32 s | same motion |
| tank-1M, 1.5 s | 1,009,091 | fixed | 5062 | 17.21 s | |
| | | adaptive | 3972 | 13.75 s | same motion |
| tank-4M, 0.8 s | 4,170,192 | fixed | 4352 | 67.19 s | |
| | | adaptive | 3834 | 60.98 s | same motion |
| drop-small, 10 m/s | 6,156 | fixed | 252 | | holds |
| | | adaptive | 252 | | holds |
| | | fixed at 0.7 | 144 | | blows up (362 m/s) |
| drop-1M, 10 m/s | 989,901 | fixed | 170 | | **blows up** before 0.05 s |
| | | adaptive | 2868 | 8.93 s | holds, see below |
| | | fixed at 0.7 | 98 | | blows up |

"Same motion": at all eight sample times mean height within 0.0004 m, wave front within 0.002 m, RMS speed within 0.4 %.

The 1M drop is an impact today's fixed step (Time Step 0.4) does not survive. The adaptive step does, but not
perfectly: the fastest particle reached 209 m/s just after the impact, then slowed to 20 m/s by 0.4 s while the block
spread normally. It costs many short steps (down to 0.22 of the fixed one).

## In Blender (`blender_check.py`)

Build 1 (zip 6b284b21…) and build 2 (zip e08d6349…, with batches kept open across ticks): every check passes in both:
right clock, exact repeat after a rewind, switching on and off and changing Substeps during a run, the fixed step
unchanged afterwards, direct draw bit-identical to the normal route, bakes on the fixed step, clean stops. Both
builds give the same simulation (same digests) and the same pictures (0 pixels different). Fixed and adaptive
pictures at frame 20 show the same splash; single droplets differ.

The bake check failed once in build 1 because the script looked 0.3 s after the start, when the short bake had already
ended. It now looks at once.

## Speed in Blender (`pace_check.py`, Double Dam with Pillars, 1M particles)

Build 1, one simulated second:

| Run | Wall time | Calls | Published | Draws |
|---|---|---|---|---|
| fixed (twice) | 4.71, 4.71 s | 654 | 55, 52 | 55, 52 |
| fixed, script redraws every ms | 11.93 s | 654 | 55 | 4822 |
| fixed, CPU waits after each call | 7.38 s | 654 | 585 | 586 |
| adaptive | 5.26 s | 624 | 255 | 255 |
| adaptive, script redraws every ms | 6.94 s | 624 | 304 | 1482 |

An earlier timing (12.1 s fixed, 6.8 s adaptive) had measured the script's own redraws, not the add-on. Without them
the adaptive step was 12 % **slower**: it reads the fluid's speed back from the GPU, so the 8 ms tick limit ended each
batch after 2 to 3 calls and every one of those was published and drawn.

Build 2 keeps the batch open across ticks. Three simulated seconds:

| Run | Wall time | Calls | Published | Longest tick |
|---|---|---|---|---|
| fixed | 14.41, 14.48 s | 1961 | 153, 148 | 11 ms |
| adaptive | 12.97, 12.90 s | 1737 | 109, 109 | 18 to 22 ms |

10 % faster. The add-on's timer holds Blender's main thread for most of that time (11.9 of 12.9 s, against 1.9 of
14.4 s with the fixed step), in pieces of at most 22 ms.

One run of the script waited for a status text that is shown for a single tick and timed out; it now checks the clock.

## The version for review, 2026-12-28

On top of the merged speed colors (main 4d66d2d). `blender_check.py` at c28edb4 (zip 4f4d8339…): 15 of 15, 217 solver calls
against 253 with the fixed step. The seven test files that touch the change: 98 passed with CUDA, 0 failed. The next
commits change only the wording of a panel hint and these notes.

`pace_check.py` at c4e4627 (zip 2f96e2e5…), clean exclusive GPU lease, three simulated seconds at 1M:

| Run | Wall time | Calls |
|---|---|---|
| fixed | 14.37, 14.66 s | 1961 |
| adaptive | 13.51, 13.48 s | 1737 |

7 % faster, not the 10 % of the first round: the fixed step took the same time as before, the adaptive one 0.6 s longer,
and the cause was not looked into. Two runs before this one shared the GPU with another program and are not used.

## Not run

Blender 5.3, OpenGL, 4M in Blender, emitters and moving colliders in Blender (covered on the CPU device by
`tests/test_adaptive_step.py`; the paddle headless on the GPU).
