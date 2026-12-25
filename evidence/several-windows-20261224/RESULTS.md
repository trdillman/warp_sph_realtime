# Several open Blender windows: PC checks, 2026-12-24 and 2026-12-25

Before this change, Start with a second window open (Preferences is enough) used the CPU copy, and Stop then blocked
the no-copy route until Blender restarted. The transport only accepted the owner window's GPU context, but the window
that drew last holds it. It now accepts the context of any live window.

RTX 4080 SUPER, driver 621.14, Vulkan, stock Blender 5.2.0 (fbe6228777e7) with its bundled Warp 1.18.0, isolated
profile, blender-gate shared class. Driven by `windows_check.py`, not by real mouse clicks.

| Add-on | Zip SHA-256 | Result |
|---|---|---|
| Without the fix | 59b08c505c7d3d58272f8af6bad95d9b52ccbb97d78fa6e5d55ad25bebc23a46 | fails as expected: Stop with Preferences open ends `quarantined`, the next Start uses the CPU copy |
| With the fix | f782d21bd801ab49a2a9c29a00125dca887645ce8292f8b2544615117bac58e6 | 35 of 35 pass |
| Final version, 2026-12-25 | beefcc489f315a1dd79742bac0a37f7a8c428c63c2e8cce3d2bc30e080e72f93 | 39 of 39 pass |

The final version passes the several-windows switch from the add-on's own adapter instead of at the call, so the M5
harnesses keep working unchanged. Its script also checks that Reset itself puts the simulated time back to zero (the
first script did not) and that the run steps on afterwards. It includes the far-away-cells fix.

The run covers the texture and the direct-draw route, each with a second viewport window and with Preferences: start,
step, picture in the owner window, reset, resize, stop, start again, turning the add-on off from Preferences. The
solver state equals a one-window run bit for bit. The owner window happened to hold the GPU context at every recorded
moment. The case where the second window holds it was checked through the SDK alone, on Blender 5.2.0 and 5.3.0.

`tests/test_scene_neighbours.py` and `tests/test_transport_vulkan.py` on this PC with CUDA enabled: 117 passed, 0
skipped. That includes neighbour cells far from the origin on the GPU.

Not covered: the M5 quick check, the add-on on Blender 5.3, the owner window closed while another stays open (still blocks the no-copy
route, as before), Linux, a long run.
