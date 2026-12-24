# Color by speed: PC checks, 2026-12-24

RTX 4080 SUPER, stock Blender 5.2.0 (fbe6228777e7), its bundled Warp 1.18.0, isolated profiles, blender-gate shared
class, 94 s of GPU gate in total. Script: `speed_check.py`. All three runs passed.

Tested code: the add-on with the several-windows fix (64eff31) plus the color-by-speed change, zip SHA-256
951f2b81db646a4351896b51563d7473d2267e101316da27279637480218e6eb. Reference build without the change:
f782d21bd801ab49a2a9c29a00125dca887645ce8292f8b2544615117bac58e6. The far-away-cells fix in `sim_core.py`
(5c956cb) was not in the tested build.

| Check | Vulkan | OpenGL |
|---|---|---|
| Speed in the drawn texture against the solver, 100,000 particles | largest error 6.6e-7 m/s at up to 18.5 m/s | same |
| Same after more frames, after Reset, after a resize to 150,000 | passes | not run |
| White At 1000 m/s: every particle pixel blue; at 0.01 m/s: every one white | passes | passes |
| White At 4 m/s: every particle pixel on the blue-cyan-white ramp | passes | passes |
| One Color picture against the reference build (points, spheres, liquid) | 0 pixels differ | not run |
| Particle state against the reference build | identical | not run |
| Direct Draw / the older OpenGL route with Speed chosen | keeps one color, no error | keeps one color, no error |
| CPU copy route carries speeds too | largest error 6.6e-7 m/s | not run |

Filling the texture data for 4 million particles took 0.322 ms with speeds and 0.216 ms without (medians of 100,
taking turns on a shared card). The speeds are always computed, so switching Color By needs no restart.

Not covered: Blender 5.3, Linux, a long run.
