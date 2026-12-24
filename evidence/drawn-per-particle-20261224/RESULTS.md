# Drawn per Particle: PC results, 2026-12-24

RTX 4080 SUPER, Windows, stock Blender 5.2 (fbe6228777e7) with its bundled Warp 1.18.0, isolated profile, shared GPU
lease, no other GPU load seen. `split_check.py`, pillars demo at frame 20.

| Run | Zip | Result |
|---|---|---|
| Vulkan | 2053682c… | 19 of 19 checks |
| OpenGL | 2053682c… | 18 of 18 checks |
| Vulkan, with smaller points | 25dcc757… | 19 of 19 checks |

- The simulation is bit-identical with 1, 4 and 8 drawn per particle (positions, velocities, ids).
- The display carries 400,000 and 800,000 particles from 100,000 simulated ones, on the GPU copy route. They are centred
  on their particles within 5e-7 m and carry their speed within 1e-6 m/s.
- Reset keeps the output, every Stop closes cleanly, and asking for 8 at 1 million gives 4.
- Vulkan and OpenGL pictures differ in under 0.05 % of the pixels.
- Cost, one simulated second at 1 million on Vulkan: 4.69 and 4.81 s with 1 drawn, 4.86 s with 4. In the second build
  4.72 and 4.72 s against 4.89 s. About 2 to 4 %.

What the pictures show, against a real 800,000 particle simulation:

- Liquid: the clearest gain. White speckle and pinholes in the body disappear and it comes close to the real one.
- Spheres: slightly finer. The row pattern of the start lattice becomes fine grain.
- Points: finer once the point size shrinks too (second build). The other pictures are unchanged by that.
- In every mode the spray stays that of the 100,000 particle simulation: bolder and sparser than the real one. 4 and 8
  look much alike.

The first run on each backend stopped in the script: the first liquid draw of a run could not be read back. That is an
older fault of the liquid renderer, not of this option: creating a `GPUOffScreen` inside a viewport draw leaves another
framebuffer bound, so the first liquid frame after Start or a resize goes to the wrong place. The script now waits.

Not run: Blender 5.3, scenes with emitters (parked particles are covered on the CPU device by `tests/test_split.py`).
