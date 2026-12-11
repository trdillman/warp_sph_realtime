# Shared SDK compatibility — December 10, 2026

Owner request: synchronize compatibility improvements while preserving WarpSPH's CPU fallback and keeping both projects separate, then verify and integrate both.

Paired PRs: [SDK #29](https://github.com/trdillman/blender-vulkan-interop/pull/29), followed by [WarpSPH #49](https://github.com/trdillman/warp_sph_realtime/pull/49). The current Codex chat owns integration. Consumer base `fe83e84cf0980bff80efe19c7e02a3b2aca3b8f0`; SDK base `579594c96cf0e9b6bbc02aece607885a004497b2`.

## What changed

WarpSPH's independent live transport now matches SDK shared core **1.4**: exact Blender executable/profile selection, both Windows profile files, the newer per-device Vulkan semaphore dispatch, and shared Warp/build admission before native binding. `ReadbackTransport` is identical to the original class in source and AST. Recoverable setup failures choose the labelled fallback; fatal GPU/context failures still stop. The add-on remains usable and packageable without the private SDK.

Both private locks and the vendor gitlink pin SDK runtime commit `d8185212e5247faae7f9886dab3f0670e429eb78`, wheel SHA256 `320f52a8b26a652f7ec0983880383f2a65885284ba3d1916dddf48994ba82b96`. All 38 SDK runtime files match source, wheel, isolated installation, locks and private package. The consumer runtime commit is `db04275bd72f571e4d7253ef7bf25b4b987dceaf`; `dac7ce8` only formats a regression-test import. Reports and review records do not alter these runtime payloads.

## Verified scope

- Cross-repository and pinned-SDK shared-core checks pass at 1.4.
- Full add-on host suite: **805 passed, 67 skipped, 74 subtests**. Final pin/compatibility suite: **193 passed, 2 skipped, 2 subtests**. Changed-file Ruff passes. The initial CI import-format finding is fixed; current CI receipts are recorded in the PR.
- Full final installed SDK suite: **1008 passed, 2 skipped**, exit 0.
- Windows RTX 4080 SUPER / driver 621.14, automatic Gate/MCP admission, CPython 3.13 / NumPy 2.3.4: Blender 5.2 `fbe6228777e7` / Warp 1.20.0 and Blender 5.3 `02f0899d78e3` / Warp 1.19.0 each pass actual add-on native transport, exact texture/padding, real renderer draws, forced CPU fallback and idempotent close.
- The actual 100K WCSPH solver on Blender 5.2/Warp 1.20 selects **VulkanInteropTransport** and passes all **19** SDK snapshot/GN/update/Reset/Stop assertions. Blender 5.3/Warp 1.19 also passes the SDK public consumer through **4,194,304** particles.
- Blender 5.3/Warp 1.20 is **not native-qualified**: its real shared factory rejects the pair and the add-on successfully displays the labelled CPU fallback. Unknown/future runtime combinations remain fail-closed.
- Both final extension archives build through Gate. The public ZIP carries **zero private SDK files**; the private ZIP carries **38** exact locked files. Both carry the new profile. No archive was published or installed into the user's regular profile.
- All five accepted final cases have stopped owned PIDs/listeners and matched terminal leases. Four exercise native interop; one tests rejected-pair fallback only.

[Committed evidence](evidence/shared-compatibility-20261210.json) contains exact package/receipt hashes. Raw receipts, failed attempts, actual framebuffer diagnostics and saved `.blend` outputs remain under `C:/Users/Tyler/Documents/Codex/Shared Compatibility 20261210/`; isolated short profiles remain under `C:/Users/Tyler/projects/scq26/`. The framebuffer probe is a diagnostic, not the project's representative fluid image; existing canonical image provenance is preserved. The previous candidate's full lifecycle/reopen receipts retain their original scope.

No solver change, performance qualification, full ADOPT-01, public private-SDK distribution, release promotion, or replacement of either repository. Existing unrelated checkouts and historical lanes are preserved. Integration is complete only after both reviewed PRs merge into their respective main branches and the pin, clean consumer primary checkout and trackers are checked.
