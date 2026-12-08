# Contributing to WarpSPH Realtime (`CONTRIBUTING.md`)

Thank you for contributing to **WarpSPH Realtime**! Because this extension bridges **Blender 5.2's OpenGL Core Profile** and **NVIDIA Warp 1.19 CUDA Graphs**, please follow the setup and verification guidelines below.

---

## 1. Developer Environment Setup

1. **Prerequisites:**
   * Blender `5.2.0 LTS` or newer ([Blender Developer Handbook](https://developer.blender.org/docs/handbook/extensions/addon_dev_setup/)).
   * NVIDIA GPU with CUDA 12.x or 13.x drivers.
   * Python `3.13` (matches Blender 5.2's internal Python interpreter).

2. **Fetch the shared SDK (private):**
   The opt-in Shared SDK features (and their tests) use the private Blender Vulkan Interop SDK, pinned as the
   git submodule `vendor/blender-vulkan-interop`. With access to that private repository, fetch it once:
   `git submodule update --init vendor/blender-vulkan-interop` (or clone with `--recurse-submodules`). `pytest`
   uses that copy automatically, and `scripts/build_extension.py` bundles it into the zip; pass `--no-sdk` for a
   public build without it.

   **Keeping the add-on and the SDK in step:** the Vulkan transport files listed in `SHARED_CORE.json` exist in
   both repositories and must stay identical (the add-on cannot depend on the private SDK, so it keeps its own copy;
   only the CPU fallback `ReadbackTransport` is add-on-only). To change one of them: make the same edit in the SDK
   repository and here, run `python scripts/check_shared_core.py --update --bump "what changed"` in one and copy
   `SHARED_CORE.json` to the other, merge the SDK first, then move the submodule pointer here and regenerate both
   payload hashes in `warp_sph_realtime/interop_sdk_lock.json` and `warp_sph_realtime/sdk_snapshot.lock.json`
   (`scripts/build_extension.py` prints any mismatch). Public CI runs
   `scripts/check_shared_core.py` without the SDK; plain `pytest` with the submodule also compares the pinned SDK.
   The SDK must never be copied into this public repository or its GitHub releases.

3. **Install Dependencies:**
   ```bash
   pip install "warp-lang==1.19.0" "fake-bpy-module==20251003" numpy pytest ruff "pyright==1.1.408"
   ```
   (The same list is declared as the `dev` dependency group in `pyproject.toml`.)

   The PyPI `warp-lang` wheels are CUDA 13 builds (NVIDIA driver R580 or newer) and are fine for the CPU-only checks and
   CI. For CUDA tests on an older (CUDA 12.x) driver, install the CUDA 12 build instead from NVIDIA's GitHub release,
   the same file the add-on downloads (URL, size and SHA-256 are in `warp_sph_realtime/warp_wheels.lock.json`):
   `pip install <that wheel URL>` (`warp_lang-1.19.0+cu12-...`).

4. **Symlink for Live Reloading in Blender 5.2:**
   Link the inner `warp_sph_realtime/` package folder (not the repository root) into your Blender user extensions directory so edits can be reloaded via `Blender > System > Reload Scripts`:
   * **Windows:** `%APPDATA%\Blender Foundation\Blender\5.2\extensions\user_default\warp_sph_realtime`
   * **Linux:** `~/.config/blender/5.2/extensions/user_default/warp_sph_realtime`

---

## 2. Coding Standards & Guidelines

* **Python Style:** Follow PEP 8 and the [Blender Python Style Guide](https://developer.blender.org/docs/handbook/guidelines/python/).
* **Warp Kernel Rules (`@wp.kernel` / `@wp.func`):**
  * Explicitly type all kernel arguments (`wp.array[wp.vec3]`, `float`, `int`, `wp.uint64`).
  * Guard all division operations against zero (`if r > 1e-6:`) to prevent NaNs from propagating through neighbor sums.
  * Keep all physics kernels compatible with `wp.ScopedCapture` (no host callbacks or dynamic allocations inside kernels).
* **Blender UI & Modal Safety:**
  * Always release CUDA graphics resources (`ZeroCopyGLBuffer52.destroy()`) and remove `SpaceView3D.draw_handler_remove` inside `cleanup()` on `ESC` or script reload to prevent VRAM leaks or stale OpenGL VAO handles.

---

## 3. Running Automated Tests

All pull requests must pass the automated test suite before merge. Our test suite is designed to run **both** inside a standard Python/CUDA terminal (mocking `bpy` and `gpu` where needed) and inside `blender --background --python`:

```bash
# From the repository root
pytest
ruff check .
pyright

# Build (and optionally install) the extension zip with Blender
python scripts/build_extension.py --blender /path/to/blender [--install] [--no-sdk]
```

To run the standard-library suite with CUDA hidden, use the command for your shell.

```powershell
$previousCudaMask = $env:CUDA_VISIBLE_DEVICES
try {
    $env:CUDA_VISIBLE_DEVICES = '-1'
    python -m unittest discover -s tests -v
} finally {
    $env:CUDA_VISIBLE_DEVICES = $previousCudaMask
}
```

```bash
CUDA_VISIBLE_DEVICES=-1 python -m unittest discover -s tests -v
```

On a workstation managed by blender-gate, run the headless CUDA cases with
`python scripts/run_cuda_tests.py` from the repository root. The runner waits
for a shared GPU lease and holds it through pytest. Append pytest selectors
as needed, or use `--no-wait` to return immediately if the GPU is reserved.
If your shell already has a CPU-only mask, run
`Remove-Item Env:CUDA_VISIBLE_DEVICES` or set the mask to the device you intend
to test before invoking the CUDA runner.
On a dedicated CUDA host without blender-gate, set `WARPSPH_TEST_CUDA=1` in
the test process environment to opt in to CUDA pytest.

### What the Test Suite Covers
* **`tests/test_sim_core.py`:** Cubic spline kernel accuracy, gradient symmetry, $O(n)$ spatial hash + SoA reordering integrity, domain boundary clamping, NaN-free multi-step integration, and exact numerical equivalence between `use_graph=True` and `use_graph=False`.
* **`tests/test_submodules.py`:** IPBF variational prediction & VBD Hessian contraction, SDF sphere penetration resolution, whitewater spray/foam/bubble classification by neighbor count ($n_f$), surface particle splitting flags, DLPack bridge, and `.xyz` export.
* **`tests/test_blender_mock.py`:** Extension register/unregister, Demo 1 & Demo 2 GPU particle initializers, regime presets (`WATER`, `MILK`, `SHOCKWAVE`), and `blender_manifest.toml` schema validation.
* **`tests/test_ssfr_renderer.py`:** SSFR filter/shading math and framebuffer-binding preservation during allocation and resize.

### CI and releases
* Public CI runs Ruff, Pyright and `pytest -m "not private_sdk"` on Ubuntu and Windows. Run plain `pytest` with the pinned submodule to include the SDK integration cases.
* The Blender gate builds the SDK-free release ZIP and installs it into a clean offline profile. On a tag push, release publication waits for all three jobs and verifies the uploaded ZIP checksum.
* Ruff selects `E4 E7 E9 F B UP I`. Tighten gradually: add a rule only after fixing its violations (no blanket `noqa`). `UP018` stays off because Warp kernels need `float(0.0)` / `int(0)` to declare mutable variables.
* **The version lives only in `warp_sph_realtime/blender_manifest.toml`.** The add-on reads it at runtime and `tests/test_version_consistency.py` fails on any hard-coded copy.
* To release: set the manifest `version` (e.g. `0.2.0-ea`), merge, then push tag `v<version>` (e.g. `v0.2.0-ea`). `.github/workflows/release.yml` re-runs CI, refuses a tag that differs from the manifest, validates and builds the zip with a SHA-256-pinned Blender 5.2.0 (`extension validate`, `extension build`, then validates the zip), uploads it as a workflow artifact and attaches it with `SHA256SUMS.txt` to a GitHub Release (a hyphenated version is marked pre-release).

---

## 4. Pull Request Checklist
- [ ] New kernels maintain Structure of Arrays (SoA) layout and zero CPU readback.
- [ ] `pytest`, `ruff check .`, and `pyright` pass with 0 errors.
- [ ] Tested interactively in Blender 5.2+ (`OpenGL` backend) at $\ge 1,000,000$ particles.
- [ ] `docs/ARCHITECTURE.md` or `docs/SPEC_AND_PLAN.md` updated if module interfaces changed.
