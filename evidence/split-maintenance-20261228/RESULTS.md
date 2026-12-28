# Split-output admission and validation repairs

Qualified integrated source from PR58 plus this repair. 914 host tests passed, 68 skipped, 74 subtests; Ruff passed; Pyright zero errors/warnings. A subsequent focused lifecycle run passed16 tests/2 subtests after adding a second-scene capacity retry regression. These are source/CPU checks.

Pinned Warp1.19.0 CUDA12 loaded through the supported Existing Warp Folder preference in isolated Blender5.2 profiles. The installed payload manifests record the exact files tested. Vulkan19/19 and OpenGL18/18 native checks passed, including 4/8-copy output, unchanged simulation results, all three display modes and Reset preserving the original output object. The 1M-particle8-copy request is capped to4 by transport capacity. Native adaptive correctness15/15 also passed with Warp1.19 before this split-only repair; its one-copy path has no scratch-admission branch. No release, performance or owner visual acceptance is claimed. Older Warp1.18 native results are compatibility evidence only.

Extra split position/speed buffers are allocated before adapter admission or any producer callback. Capacity OOM retries one copy; unknown CUDA allocation failures remain fatal. OpenGL free-memory refusal remains retryable across scenes. Regression tests cover all three extra allocations, uncertain CUDA failure, real adapter capacity rejection and later-scene recovery. The lifecycle test wrapper now forwards copies and proves the split callback; the native Reset test keeps a stable original output reference.

Native jobs: Vulkan1bf7c7fb8370; OpenGLcc2a57cf2ac6. Both used blender-gate bounded600s sessions. Timings from hidden desktop/shared correctness jobs are not performance acceptance.
