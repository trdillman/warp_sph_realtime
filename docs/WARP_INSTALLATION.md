# Managed Warp installation and compatibility

Chosen install target: NVIDIA Warp 1.19.0+cu12 (the CUDA 12 build from NVIDIA's GitHub release), CUDA Toolkit 12.9.
Since Warp 1.18 the PyPI wheels are CUDA 13 builds (NVIDIA driver 580 or newer); the CUDA 12 builds are only on the
GitHub release page. The installer therefore downloads from github.com/NVIDIA/warp (the file is served from GitHub's
release-asset host); the locked size and SHA-256 are what make the file trusted.
Platform wheel hashes and sizes are immutable in warp_wheels.lock.json.

| Version | CUDA | Classification |
| --- | --- | --- |
| 1.19.0+cu12 (GitHub release) | 12.9 | Locked, downloaded by the installer; hardware solver and Blender GUI proof separate |
| 1.19.x / 1.20.x folder, `+cu12` build | 12.9 | Certified through "Use existing Warp folder" (1.20 needs Python 3.11+; Blender 5.2 has 3.13); works with older drivers |
| 1.19.x / 1.20.x folder, PyPI build | 13.x | Accepted, but a CUDA 13 build: needs NVIDIA driver R580 or newer. Pick the `+cu12` wheel from NVIDIA's GitHub release for older drivers |
| 1.20.0+cu12 (GitHub release) | 12.9 | Supported through a folder; not downloaded by the installer |
| 1.18.x (Blender's own, or a folder) | 13.x | Supported: stock Blender 5.2 ships 1.18.0 and the add-on uses it as is; driver >=580 |
| 1.17.x, 1.16.x | 12.9 | Uncertified; refuse automatic loading |

Warp 1.20 fixes wrong results on the first launch of a captured CUDA graph on CUDA 12 drivers older than R580
(Warp issue 2096). Warp 1.19.0+cu12 can show this on such drivers; use driver R580 or newer, or a 1.20 folder.

Runtime gate loads only this extension's ownership-receipted Warp files, the one Warp folder the user chose, or
Blender's own Warp: a Warp inside the Blender install folder (stock Blender 5.2 ships 1.18.0 in
`5.2/python/lib/site-packages`) whose version is supported is used as is when the source is Download. It is never
modified, nothing is downloaded, and it is not added to or removed from sys.path. The wheels Blender itself manages
for extensions (`<user extensions>/.local/lib/python3.x/site-packages`) count as Blender's own too. A Warp in the user
site-packages, anywhere else, or of an unsupported version is still refused.
CUDA 12.9 dynamic runtime DLL/so is separately required for OpenGL buffer
registration. NVIDIA Warp's built-in CUDA libraries alone do not prove GL interop.

Warp source (Preferences): Download, Install from local wheel file, or Use
existing Warp folder. The first two end in the owned, receipted install; a
local wheel must match the same SHA-256 lock and is extracted from a private
verified copy. An existing folder is read only (never modified or deleted),
accepts Warp 1.18.x, 1.19.x or 1.20.x unless "Allow uncertified version (unsupported)" is ticked,
and is checked again at Start (driver and known-answer kernel). Only the
chosen folder passes the foreign-Warp guard (if Blender's own Warp is earlier on its path, a different chosen folder is refused with a message naming the loaded Warp). With the Download source, a supported Warp that ships in Blender is preferred over the owned install. A local wheel targets the owned install, subject to the same foreign-Warp guard: if Blender's Warp is first on `sys.path`, installation is refused before checking the wheel, without importing Warp. Only Download needs network access.

Safety policy: explicit user download; respect Blender offline mode; wheel
SHA-256, size, metadata and archive member verification; no global pip,
no modification of other extension storage; preserve unmanaged files; never
replace loaded native binaries; repair staged and reverified on fresh startup;
rollback prior managed content on filesystem promotion failure.

References:
https://nvidia.github.io/warp/v1.19/user_guide/installation.html
https://nvidia.github.io/warp/v1.19/user_guide/runtime.html
https://github.com/NVIDIA/warp/releases/tag/v1.19.0
https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__OPENGL.html
https://github.com/trdillman/liquid_warp_blender51_port/pull/19

Qualification 2026-10-14: Blender 5.2.0 LTS fbe6228777e7 Windows, driver 610.88, RTX 4080 SUPER, Warp 1.17.0 PyPI CUDA 12.9. Locked wheel SHA matched and native CUDA-graph/eager solver steps, direct pointer alias, CUDA/OpenGL GL buffer register/map/upload/unmap/destroy passed in a Blender GPU-initialized OpenGL context. Other CUDA minor versions, Linux platform native integration and different GPU hardware require separate certification.
