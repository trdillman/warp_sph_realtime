# Color by speed: PC checks, 2026-12-24 and 2026-12-25

RTX 4080 SUPER, stock Blender 5.2.0 (fbe6228777e7), its bundled Warp 1.18.0, isolated profiles, blender-gate shared
class, 94 s of GPU gate in total. Script: `speed_check.py`. All three runs passed.

Tested code: the add-on with the several-windows fix (64eff31) plus the color-by-speed change, zip SHA-256
951f2b81db646a4351896b51563d7473d2267e101316da27279637480218e6eb. Reference build without the change:
f782d21bd801ab49a2a9c29a00125dca887645ce8292f8b2544615117bac58e6.

The same three runs passed again on 2026-12-25 with the version for review (2b3cefb, SDK b59a468, zip
f361e72367a9f553355b1b0d2dd69173377bf769056ccfcc3d3b73ece45298fb) against main dbdd824 (zip
e55acf9b69b79634eaba1e788d9b0c297b180520e92be3c9a6dba7e125abc2c4): Vulkan 19 of 19, OpenGL 7 of 7, 85 s of GPU gate.
The largest speed error was 7.3e-7 m/s, and filling the texture data took 0.321 ms with speeds and 0.216 ms without.
The scene-neighbour, transport, session and points test files passed there with CUDA enabled: 180 passed, 0 failed.
The table and timings below are from the first round.

Review found that with the experimental Shared SDK Output, choosing Speed drew every particle in the "slow" blue. The new
`shared` run shows it before the fix (fc1f342: 21,782 of 21,782 particle pixels changed in Points, 19,937 of 19,937 in
Spheres) and 0 changed pixels with it (e6bd82c). With that fix Vulkan passed 23 of 23, OpenGL 7 of 7, and the six
GPU test files 194 of 194; the largest speed error was 7.3e-7 m/s and the texture data took 0.320 ms with speeds and
0.216 ms without. 82 s of GPU gate in all.

The merged version (9c04a69, zip 37ed8258…) ran on 2026-12-25 and 28: the `shared` run passed 4 of 4. The panel showed an
Opacity slider while speeds are drawn and the full color with Direct Draw or Shared SDK Output, but its hint was cut off
at the normal sidebar width; it is now two short lines. The M5 quick check, whose timed pack had to follow the new
argument, gave QUICK PASS on a clean exclusive lease: 4 million particles, 95th percentile 4.97 ms (limit 16.67), no
drops in 3000 samples.

| Check | Vulkan | OpenGL |
|---|---|---|
| Speed in the drawn texture against the solver, 100,000 particles | largest error 6.6e-7 m/s at up to 18.5 m/s | same |
| Same after more frames, after Reset, after a resize to 150,000 | passes | not run |
| White At 1000 m/s: every particle pixel blue; at 0.01 m/s: every one white | passes | passes |
| White At 4 m/s: every particle pixel on the blue-cyan-white ramp | passes | passes |
| One Color picture against the reference build (points, spheres, liquid) | 0 pixels differ | not run |
| Particle state against the reference build | identical | not run |
| Direct Draw and, after the fix, the shared SDK output (Vulkan) / the older OpenGL route with Speed chosen | keeps one color, no error | keeps one color, no error |
| CPU copy route carries speeds too | largest error 6.6e-7 m/s | not run |

Filling the texture data for 4 million particles took 0.322 ms with speeds and 0.216 ms without (medians of 100,
taking turns on a shared card). The speeds are always computed, so switching Color By needs no restart.

Not covered: Blender 5.3, Linux, a long run.
