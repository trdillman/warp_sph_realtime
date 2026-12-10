# Private SDK native qualification pin — December 10, 2026

Both SDK identity locks and `vendor/blender-vulkan-interop` pin the exact runtime
source `32f0cbae379bd50f995e13ef35307d337694fccc` from
[SDK #28](https://github.com/trdillman/blender-vulkan-interop/pull/28).
The private installed SDK wheel is `0.2.0`, SHA256
`bd10e934b01bfcd0bbb5195f82048e17e16d201ca6d5f9a7f454d1fa74e2188b`.
All 38 normalized runtime payload hashes match both locks. This pin changes no
solver kernels, live renderer or shared transport implementation.

On Windows Blender 5.2 `fbe6228777e7`, Vulkan, CPython 3.13, Warp 1.20.0,
NumPy 2.3.4 and RTX 4080 SUPER / driver 621.14, the actual 100K WCSPH solver
passed 19 native snapshot adoption checks through Start/Resume/Pause, update,
Reset and Stop. Exact attributes, stable IDs, density, non-mutating capture and
rejection controls, preserved GN group and exact GN ID selection were checked.
A different Blender process reopened the saved native output and repeated exact
attribute/GN checks with Warp, SDK and consumer absent from the effective import
path. Stock bundled dependency files were not physically removed.

The current consumer focused suite passes 31 checks. SDK installed host passes
999 tests with two skips and focused activation/MCP checks pass 196. The linked
SDK PR carries current lifecycle/stress/boundary qualification and exact payload
and retirement receipts. Originals are retained at
`C:/Users/Tyler/Documents/Codex/SDK Native 20261210/`, including the unedited
`pair120-native-only-reopen/native-viewport.png` and the saved editable `.blend`.

This is scoped native-output adoption, not full ADOPT-01, live SDK-renderer,
collider, performance or release qualification. SDK shared-core 1.3 and the
consumer's renderer shared-core 1.2 remain separate; their consolidation is not
claimed. The intentional add-on fallback and private source-only distribution
boundary remain. Warp 1.20 is admitted only for the exact qualified Blender 5.2
executable; SDK factories reject the unqualified Blender 5.3 combination.

Integrate this pin after SDK #28 reaches main. Keep the exact wheel and source
identity; do not substitute an arbitrary wheel with the same version label.
