# The new solver features in Blender 5.3

RTX 4080 SUPER, driver 621.14, stock Blender 5.3.0 (02f0899d78e3), 2026-12-28 and 29. Isolated profiles, blender-gate
shared class, other GPU jobs on the card, so nothing here says anything about speed.

Blender 5.3 ships no Warp. The add-on registers without it, says so, and its own "Install from local wheel file" put in
Warp 1.19.0 (CUDA 12), which all runs used.

## Main 7beb3ae

Zip d5f58717…. The two shared check scripts only got permission to start in 5.3. No run fell back to the CPU copy.

| Script | Vulkan | OpenGL |
| --- | --- | --- |
| `windows_check.py` | 35 of 39 (a) | |
| `speed_check.py` new / shared / gl | 16 of 20 (a, b) / 0 of 1 (a) | 7 of 7 |
| `blender_check.py` (Adaptive Time Step) | 14 of 15 (a) | |
| `split_check.py` | 19 of 19 | 16 of 18 (c) |
| `first_frame_check.py` | 4 of 4 | 2 of 4 (c) |
| `surface_check.py` | 16 of 16 | 10 of 11 (c) |
| `blender_timing.py`, 1M | finishes | |

The SDK's own checks (d267095) pass in 5.3 too: fields and pictures 36 of 36, values 11 of 11, several windows 3 of 3.

- **a. Direct Draw and Shared SDK Output are off in 5.3.** `sdk_dependency.py` accepts only the build named in
  `sdk_snapshot.lock.json`, which is 5.2.0. Direct Draw uses the normal route instead; Shared SDK Output refuses to
  start. Not changed here.
- **b.** One SSFR Liquid picture differs in 796 pixels, by at most 25 of 255, between two runs of the same package. On
  5.2 it was 0. The cause is not known.
- **c. The liquid was invisible on OpenGL** with the texture route, both SSFR Liquid and Liquid Surface. The older OpenGL
  route, points and spheres were fine.

## The invisible liquid

`liquid_probe.py` draws a made-up ball of particles with the add-on's renderer and reads every step back. On 5.3.0 with
OpenGL all offscreen passes are filled and the composite changes 0 pixels; 5.2.0 on OpenGL and 5.3.0 on Vulkan change
1,804.

In that Blender on OpenGL, a shader with two textures reads the second one twice if they are set first slot first. Two
plain textures holding 1.0 and 2.0 read as 2.0 and 2.0, and as 1.0 and 2.0 when set the other way round. 5.2.0 on OpenGL
and 5.3.0 on Vulkan read them right either way. No OpenGL error is reported. The composite read the thickness as its depth
and discarded every pixel. It is the only shader in the add-on with two textures; it now sets the last slot first.

## With the fix, d5cd26b

Zip 0487ee85….

| Script | 5.3.0 OpenGL | 5.3.0 Vulkan | 5.2.0 OpenGL |
| --- | --- | --- | --- |
| `first_frame_check.py` | 4 of 4 | 4 of 4 | 4 of 4 |
| `split_check.py` | 18 of 18 | not run again | not run again |
| `surface_check.py` (two new checks) | 13 of 13 | 18 of 18 | 13 of 13 |

The liquid pictures of 5.3 and 5.2 on OpenGL show the same look in the same place; apart from about 300 pixels that also
differ in the empty scene, 3 pixels differ. `surface_check.py` used to accept an empty picture after a mode switch on
OpenGL and now does not.

Not covered: Blender 5.3.1 (its executable is not a known one, so the no-copy Vulkan route should refuse it), Warp 1.18
in 5.3, `windows_check.py` a second time, a long run.
