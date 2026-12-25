# AGENTS.md — AI Coding Agent Guidelines for `warp_sph_realtime`

<!-- BEGIN PROJECT_TRACKER_EVIDENCE_POLICY -->
## Project tracker and durable evidence

Project tracker: https://chatgpt.com/space/page_00fe12a2595881919c5f4a4a926008a7

This is the canonical agent rule for tracker maintenance. It supplements this
repository's existing local records and preserves its goal, scope, canonical
truth chain, task-selection rules, ownership, and approval/acceptance boundaries.
The tracker reports progress; it does not replace those authorities.

1. Before work, read this project's linked tracker and the required local records.
2. Update the tracker after meaningful progress, blockers, decisions, tests,
   source/package identity changes, or release-state changes, and before handoff
   or completion. State verified status, remaining work, next step, and evidence
   references. Keep existing required local records current as well.
3. Distinguish implementation, merge, and publication from runtime acceptance.
   Never record an unrun or blocked test as passed, or broaden a bounded result
   into platform, GPU, release, or product acceptance.
4. Save required logs, reports, screenshots, and gate receipts durably using this
   repository's established evidence/artifacts convention. When none applies,
   use `evidence/<dated-task>/`. Reference repo-relative paths and the exact
   source/package candidate and environment when relevant. Chat and temporary
   or external files must not be the sole progress or evidence record.
5. If the tracker cannot be read or updated, record a clearly marked pending
   tracker update in the existing pending-update queue, or otherwise in
   `docs/TRACKER_UPDATE_PENDING.md`. This is a delivery queue, not a competing
   status ledger or roadmap. Record the intended update, blocker, and evidence
   references; report the blocker at handoff/completion. Reconcile the actual
   tracker when access returns and mark the queued entry reconciled. Never claim
   the tracker is synchronized while an update remains pending.

These are agent instructions, not automated enforcement or additional authority
to change code, run tests, publish, or bypass existing approval boundaries.
### Tracker access fallback

Discover and use authenticated Pages tools when available. A web-reader failure
alone does not establish a Page permission denial. If authenticated tools are
unavailable or fail, read `docs/PROJECT_TRACKER_SNAPSHOT.md` and the required local
records. The snapshot records its Page URL, sequence and fetch time; it is a stale
read-only cache, not live authority, and does not change project holds.

Write proposed updates to `docs/TRACKER_UPDATE_PENDING.md`, never into the
snapshot. Notify dot with the project, evidence paths, Page URL and expected Page
or snapshot sequence. Dot reconciles against the live Page and acknowledges
publication. Preserve each pending entry until its publication receipt is
verified; local queuing alone is not synchronization.

<!-- END PROJECT_TRACKER_EVIDENCE_POLICY -->

This file provides strict architectural invariants, build/test commands, and hardware rules for AI coding agents (Claude Code, Gemini, Cursor, GitHub Copilot, etc.) modifying this repository.

---

## 1. Target Stack & Environment Constraints
* **Blender Target:** Blender `5.2.0 LTS+` (Extension system using `blender_manifest.toml`, schema `1.0.0`, bundled Python `3.13`).
  * **NEVER** use deprecated `bgl` module calls (removed in Blender 4.0+).
  * **NEVER** rely on legacy `bl_info` dictionaries in `warp_sph_realtime/__init__.py`; metadata belongs exclusively in `warp_sph_realtime/blender_manifest.toml`.
* **Compute Target:** `warp-lang == 1.19.0+cu12` (pinned CUDA 12.9 wheel from NVIDIA's GitHub release; 1.20.x also supported) on `cuda:0`.
* **Viewport Graphics API:** the existing native path targets OpenGL 4.5+ Core Profile. Planned Vulkan/Readback support follows `docs/VULKAN_ZERO_COPY_PLAN.md`; this guidance change does not certify or implement it. Detect the running backend with `gpu.platform.backend_type_get()`.
  * Raw GL calls are permitted only on `OPENGL`. Raw `glDrawArrays` calls **must** bind a valid OpenGL Vertex Array Object (`VAO`) and explicitly upload `ModelViewProjectionMatrix` to `gpu.shader.from_builtin('UNIFORM_COLOR')`.
  * Vulkan native interop requires an approved exact-build ABI profile, independently verified callable addresses, matching Vulkan/CUDA device UUIDs before import, and a proven synchronous cleanup route. Unknown prerequisites mean unavailable, not a speculative native self-test.
  * Keep compute on `cuda:0`; never silently change devices. Fatal CUDA/context failures stop the session and require restart. Readback is a fallback only while the CUDA context is usable.

---

## 2. Non-Negotiable Performance Invariants
1. **Zero Per-Frame CPU Readback in accelerated transports:**
   * GLInterop and VulkanInterop must not use `.numpy()`, `wp.to_torch().cpu()`, or CPU mesh uploads in their per-frame path. The existing GL path moves `pos_sim` into its mapped VBO; the planned texture seam must preserve GPU-only position transport in both accelerated adapters.
   * The explicitly labelled `Readback` compatibility adapter is the sole exception: it may copy positions into preallocated host staging and upload a GPU texture. Confine this transfer to the adapter, outside solver kernels and CUDA graph capture; modal code delegates to the transport instead of performing direct readback or mesh updates. Measure its limits and never label it zero-copy.
   * One-time self-tests and separately identified correctness probes may read back; these do not qualify the no-readback steady-state performance lane. A GPU-to-GPU copy and a host wait are distinct from CPU position readback.
   * Owner-authorized 5 November 2026: opt-in Live Geometry Nodes and rich animation recording may read back completed SDK frames through `native_output.py` / `cache.native_sequence`. Keep this explicitly labelled native-output adapter disabled by default; cap queued frames/bytes and apply Blender mutations at timer boundaries, never solver kernels/CUDA graph capture. Do not represent it as zero-copy or add readback to default accelerated publication.
2. **Structure of Arrays (SoA) & Coalesced Sorting:**
   * Solver per-particle GPU buffers remain flat 1D SoA arrays (`wp.vec3` or `float`). The rendering transport may pack a separate flat `wp.vec4` buffer into an RGBA32F texture; this does not change solver layout. Initialize padded texels and draw exactly the logical particle count.
   * Never remove `k_reorder_soa` before the density and force passes (`step()` launches `k_reorder_soa_cells` in scene mode and `k_reorder_soa_id` in the raw solver, the same reorder that also carries the particle id; `k_reorder_soa` remains for the experimental callers); unsorted neighbor queries thrash the GPU L2 cache by up to 88% once the fluid becomes turbulent.
3. **Warp 1.19/1.20 CUDA Graph Compatibility:**
   * Any kernel added inside `RealtimeWCSPHSolver.rebuild_cuda_graph()` (`wp.ScopedCapture`) **must not** perform dynamic memory allocation (`wp.zeros`, `wp.empty`), host synchronization (`wp.synchronize_device`), or CPU print statements.
   * Note that `wp.HashGrid.build()` uses internal radix sort / prefix scan state and must remain **outside** `wp.ScopedCapture` unless using fixed-allocation graph-safe hash grid APIs. The same goes for `_sort_into_cells()` (`wp.utils.radix_sort_pairs`).

---

## 3. Module Ownership Map
All paths are relative to the `warp_sph_realtime/` package folder. Use relative imports only
(Blender loads the package as `bl_ext.<repo>.warp_sph_realtime`). Keep `bpy` imports out of
`sim/` and `experimental/` so they stay importable headless.

* `blender_manifest.toml` — Extension metadata & permissions.
* `__init__.py` — `register()` / `unregister()` only; lazily imports `addon`.
* `addon.py` — Thin UI: Blender `Operator`, `Panel` (main and Advanced) and the modal timer, which call the scene's `SimSession`. Imports Warp and CUDA-dependent modules only inside `_activate_runtime()`.
* `props.py` — `scene.warp_sph` settings `PropertyGroup` (stiffness stored in thousands; use `stiffness_pa()`; particle spacing stored in scene length units, use `spacing_metres()`; viscosity in kg/s), the one-time migration of the old flat `scene.warp_sph_*` properties (`load_post`, and a timer after register because `bpy.data` is restricted there), and the GPU memory estimate.
* `physics_presets.py` — Water / Viscous / Stylised values for stiffness, time step, viscosity and sub-steps (pure data, no `bpy`); the `wm.warp_sph_physics_preset` operator in `addon.py` applies them. A new preset must be run on both demos and a CUDA-graph scene (`tests/test_physics_presets.py`).
* `sim_session.py` — `SimSession` (one per scene): all runtime state and the start/tick/stop/dispose lifecycle; reads Warp bindings from `sim_session.runtime`, which only `addon._activate_runtime()` fills. Also drives a bake in timer chunks (`begin_bake`, `tick`).
* `cache_ui.py` — Record / Bake Cache sub-panel and operators (thin UI over `SimSession.begin_bake` and `cache/`), including Output: Add Mesh Preset and Export USD / Alembic.
* `cache/` — Frame cache (record, bake, playback): `disk.py`, `gpu.py`, `frame_store.py`, `bake.py`, `age.py` (particle age from first-seen frames), `output.py` (meshing defaults, export planning) are `bpy`-free and never import Warp (it is passed in); only `blender_adapter.py` and `blender_output.py` (Geometry Nodes meshing preset, USD / Alembic export) import `bpy`. Recording may read back (explicit user action, pinned async copy); never add readback to a live transport.
* `direct_session.py` / `render/direct_renderer.py` — opt-in direct draw through the SDK: `DirectSession` lends the drawn
  buffers to the solver (`sim_core.lend_positions`). While lent, only `step()` may write positions, into the buffer it is
  given; anything else calls `return_positions()` first or runs on the normal route.
* `warp_installer.py` / `warp_runtime.py` / `warp_wheels.lock.json` — SHA-256-locked Warp wheel install into extension user storage and the runtime gate. Kept at the package root because storage is keyed by `__package__`.
* `render/interop_bridge.py` — `ctypes` OpenGL VAO/VBO creation and `cudaGraphicsGLRegisterBuffer` mapping; cudart/GL seam (`GLTextureNative`) for the texture adapter.
* `render/transport_gl.py` — GLInterop texture adapter (`cudaGraphicsGLRegisterImage`, GPU copy, no CPU readback) behind the P0.11 transport seam.
* `render/viewport_draw.py` — Blender `gpu.shader` draw callbacks and SSFR passes.
* `render/ssfr_shaders.py` — SSFR GLSL sources and CPU reference math.
* `sim/sim_core.py` — Primary `RealtimeWCSPHSolver`, cubic spline kernels, SoA reordering, and CUDA Graph capture. `pos_sim` / `vel` are rewritten in sorted order every step: use `pid` (stable particle id, reordered with them over the active count; `k_emit` writes fresh ids for the slots it activates from a host-side counter) for identity.
* `scene/demo_scenes.py` — GPU particle initializers, `launch_demo_scene_init` and the Blender wireframe/collider helper meshes for Demo 1 & Demo 2. The demos run through the scene path: `scene/demo_description.py` gives their domain, gravity and obstacles (pillars and sphere as one closed collider mesh).
* `sim/validation.py` — Headless physics validation (dam-break front vs Martin & Moyce, conservation, energy, rest density) on any Warp device; see `docs/VALIDATION.md`.
* `sim/colliders.py` — Mesh colliders: one `wp.Mesh` per collider, stored relative to its pivot and placed by a per-step rigid transform (device buffer, never rebuilt); pseudo-normal signed distance with deep "inside" answers confirmed by the winding number; mesh ids passed to kernels as a uint64 array.
* `scene/description.py` — Pure-NumPy `SceneDescription`/`MeshData`/`EmitterData`/`ColliderMotion`, validation and rigid keys (no bpy, no Warp).
* `scene/emitters.py` — Emitter nozzle lattice (pure NumPy); `scene/fill.py` filters nozzles against the domain walls and colliders on the GPU.
* `scene/fill.py` — Lattice particle fill of fluid volumes (`fill_particles`); `RealtimeWCSPHSolver.from_scene` builds a solver from a description.
* `scene/blender_scene.py` — Duck-typed Blender adapter (`description_from_blender`, unit scale and gravity, `sync_collider_keyframes`: one world-matrix read per frame for animated colliders); never imported by `sim/`.
* `scene/scene_config.py` — Physical regime presets (`WATER`, `MILK`, `SHOCKWAVE`) and domain bounding box extraction.
* `experimental/ipbf_solver.py` — Implicit Position-Based Fluids (IPBF) variational prediction and local $3 \times 3$ Hessian/Jacobi iteration kernels.
* `experimental/collider_sdf.py` — Analytical and SDF collider kernels.
* `experimental/whitewater.py` — Secondary spray ($n_f \le 5$), foam ($5 < n_f < 15$), and bubble ($n_f \ge 15$) classification and advection.
* `experimental/neighbor_rt.py` — Abstraction layer for `wp.HashGrid` and future OptiX BVH RT-core search.
* `experimental/neural_fno.py` — Zero-copy `wp.to_torch` DLPack bridge for 3D Fourier Neural Operators (`neuraloperator` / `FC_PINO`).
* `experimental/particle_upsample.py` — Free-surface particle detection for dynamic splitting.
* `experimental/mesher_io.py` — Disk export and `SplashSurf` CLI reconstruction wrapper.

---

## 4. Verification & Testing Protocol for Agents
Whenever you modify any physics kernel or module:
1. Run the headless unit test suite:
   ```bash
   pytest          # CPU-only by default
   ruff check .
   pyright
   ```
   On a blender-gate workstation, run CUDA tests with `python scripts/run_cuda_tests.py` to acquire a shared lease.
2. Verify that all tests in `tests/` pass with zero NaNs, strict domain boundary enforcement, and identical results between eager kernel launches (`use_graph=False`) and CUDA Graph launches (`use_graph=True`).
