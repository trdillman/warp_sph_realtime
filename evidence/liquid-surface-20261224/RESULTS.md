# Liquid Surface display mode

RTX 4080 SUPER, driver 621.14, stock Blender 5.2.0 (fbe6228777e7) with its bundled Warp 1.18.0. 2026-12-24.
`surface_check.py`, viewport smoothing off. Package as in bcf952f, zip SHA-256
5843d1b422d6f6f2642c0a97eca623f99f287454fe6ca126d9177763b22e1293.

- **Vulkan 16 of 16, OpenGL 11 of 11 pass.** The simulation is bit-identical to a run without the surface. Live
  switching to and from the other display modes, reset and stop are clean. Every mesh is closed and nothing is left out.
- **Volume of the mesh** against the particles' volume: 0.998 at rest, 1.11 in the 100k splash, 1.14 in the 1M splash.
  The surplus is spray: a loose particle is drawn as a small ball that is larger than its share of the liquid. In a 20k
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
