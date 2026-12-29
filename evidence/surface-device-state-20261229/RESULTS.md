# Surface device-state maintenance, 2026-12-29

Runtime source candidate: `ebf70b88a78788a2a21d79c31f772ff8e1594719`, based on
`b9d6a491a224eef3772f2b11eaf34cb7bba0c19b`; PR #62.

CPU host suite: 947 passed, 68 skipped; Ruff passed; Pyright reported zero errors.
The Windows host used CPython 3.13.9 and the local Warp 1.19 host environment.
These results do not qualify the installed native GPU transport.

Review comments 5087975994 and 5087976016 identified three independent frame-wait
helper gaps: scene FPS edits, stopped sessions whose retained timeline looked
complete, and backward seeks before modal acknowledgement. The helper now uses
the session FPS and checks running state and acknowledged target before completion.
Five generator regression tests pass, including the combined FPS edit and backward-reset case. The original four unchanged tests fail against the
original helper at ebf70b8; see the negative-control log. No runtime package files
change in this follow-up.

Installed archives used for native acceptance:
- Baseline b9d6a49: SHA256 2780c28e9d10cfb6892a7dad400d11e3fa8622d3a8a93f211e8b5e9393db1aab.
- Candidate ebf70b8: SHA256 617ac1192f205e3ed8a060c1623ed269978024a4b13e8d287ffbcabea018971b.
- Exact SDK: b59a468edc8ab9038779162624bb4cc74571cfd5, shared core 1.6.

Final native helper/source checked: `82900bc55604647ced98a3da316989b529b50e64`.
All 72 non-vendor installed payload files match that source byte for byte; the
runtime payload is unchanged from the archive's ebf70b8 build. Native SDK inputs
retain the exact lock above. See `native-evidence.json` for bindings and leases.

Clean bounded native runs passed on Warp 1.19.0 / CUDA / RTX 4080 SUPER:
- Blender 5.2 Vulkan: 26 checks, lease 7f1d504ae782, including 1M ABAB timing
  observations and an actual closed 4M surface with no omitted geometry.
- Blender 5.2 OpenGL: 21 checks, lease ea45b03e8006.
- Blender 5.3 OpenGL: 21 checks, lease 697c834c98ad.

All three candidates record zero device-to-host copies during active Surface
timeline updates. The unchanged baseline records copies as a positive control.
Each run exercises visible modes, independent no-Surface SPEED-color references,
mode switching at the same physics state, Reset, mesh geometry and clean Stop.
The former legacy OpenGL reference had no speed payload and was an invalid
cross-route color oracle; the replacement retains the original tolerances and
compares independent texture-backed sessions plus capacity-session round trips.

Earlier setup failures (Windows profile path length and a preloaded Warp 1.18)
are preserved in the maintenance output, not counted as passing runs. The final
profiles use short paths and import the selected Warp 1.19 before helper loading.
Five frame-wait generator regressions pass against the final helper (0.09 s).
Those regressions cover edited FPS, stopped state and backward-seek admission;
the native scenarios cover normal timeline advancement and Reset. Native timing
observations are not calibrated performance qualification or physical UI input.
