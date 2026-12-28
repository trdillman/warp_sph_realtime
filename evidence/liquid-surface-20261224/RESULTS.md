# Liquid Surface display mode

RTX 4080 SUPER, driver 621.14, stock Blender 5.2.0 (fbe6228777e7) with its bundled Warp 1.18.0. 2026-12-24.
`surface_check.py`, viewport smoothing off. Package as in bcf952f, zip SHA-256
5843d1b422d6f6f2642c0a97eca623f99f287454fe6ca126d9177763b22e1293.

- **Vulkan 16 of 16, OpenGL 11 of 11 pass.** The simulation is bit-identical to a run without the surface. Live
  switching to and from the other display modes, reset and stop are clean. Every mesh is closed and nothing is left out.
- **Volume of the mesh** against the particles' volume: 0.998 at rest, 1.11 in the 100k splash, 1.14 in the 1M splash.
  The surplus is spray: sheets and clumps of loosely packed particles are drawn larger than their share. In a 20k
  CPU run at the same moment the ratio is 1.08, and 0.98 without the 6.5% of particles with fewer than 6 neighbours.

| Vulkan, 1 s simulated at 1M | Run 1 | Run 2 |
| --- | --- | --- |
| SSFR Liquid | 4.837 s | 4.804 s |
| Liquid Surface | 5.052 s | 4.978 s |

About 4% slower. Building one surface takes 2.3 ms at 1M (567k faces) and 6.1 ms at 4M (207k faces, near rest).

Earlier rounds the same day: the first was drawn without a depth test (see `first-liquid-frame-20261224`), the second
passed but showed white dots on drops, rims and sharp edges. The composite now fades reflections where the surface
bends within a pixel. Near-white pixels fell from 43 to 0 (4M), 917 to 121 (1M) and 917 to 199 (100k).

Not covered: Blender 5.3, emitters and authored scenes in this mode, a 4M splash in full motion, a long run.

## The version for review, 2026-12-28

Commit ab183e6 on main 25ac460, zip dd90d030…, same card and Blender. No other GPU job was running.

- `surface_check.py`: Vulkan 16 of 16, OpenGL 11 of 11. Volume 0.998 at rest, 1.11 at 100k, 1.14 at 1M, 0.995 at 4M.
- One simulated second at 1M on Vulkan: 5.05 and 5.04 s as SSFR Liquid, 5.13 and 5.16 s as Liquid Surface, about 2 %
  slower. Building one surface: 2.5 ms at 1M, 6.2 ms at 4M.
- `split_check.py`: Vulkan 19 of 19, OpenGL 18 of 18. `first_frame_check.py` on Vulkan: 4 of 4.
- The memory for the mesh is now reserved at Start. A real refused request for 36 GB makes Start open without the mesh
  (SSFR Liquid is shown), and the GPU keeps working.
- Six related test files with CUDA: 119 passed, none skipped.
- Pictures: smooth and in the right place. A few near-white specks remain, 19 pixels at 100k and 24 at 1M in the liquid
  area.

## After the review fixes, 2026-12-28

Commit 43f84d4, zip c867281c…, same card and Blender (Warp 1.18.0). Other GPU jobs shared the card, so these runs say
nothing about frame times.

- `surface_check.py`: Vulkan 16 of 16, OpenGL 11 of 11. `split_check.py`: Vulkan 19 of 19, OpenGL 18 of 18.
- **Lone drops.** Before, a particle in the middle of a cell was not drawn (18 of 1,728 at random places) and the others
  had 8% of their volume. Now all 1,000 of 1,000 are drawn, with 0.89 of their volume.
- The price is a larger mesh in a splash. Volume against the particles': 1.000 at rest, 1.19 at 100k (was 1.11), 1.21 at
  1M (was 1.14), 0.995 at 4M. The script limits it to 1.2 at 100k and does not limit it at 1M.
- Building one surface: 2.4 ms at 1M, 6.1 ms at 4M, as before.
- A real solver on the GPU can be copied for a bake before and after its surface is prepared.
- A real refused allocation: Start opens without the mesh, asks for no restart, and the GPU keeps working.
- Six related test files with CUDA: 127 passed, none skipped. On Linux without a GPU: 928 passed, 84 skipped.
- Pictures: smooth and in the right place, no holes or stray triangles. More loose drops than before, blocky at a few
  pixels. White specks did not increase.
