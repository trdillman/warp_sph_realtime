# Adaptive stepping review follow-up

Repairs the four confirmed minor findings on PR #56, as requested in the owner's replies:
5074727760, 5074727774, 5074727784, and 5074727796. Base: #56, 5ac991f8604b6eace32de3d017eb99ac235977ec;
the integration merge c3cc5fa80af2abf9800ad3340fac05d82ec4481f has the identical tree.
The source and test hashes in `candidate-hashes.json` identify the candidate tested before commit.

- Keep authored emitter nozzles in place. Check clearance against the longest adaptive step once at setup;
  if it cannot cover that step, cap adaptive growth to the validated fixed step until emission is exhausted.
- Publish held output before refusing invalid timeline settings.
- Wait for durable timeline progress and pending-publication flags in the Blender check, rather than a
  transient status string. The installed run completes all fifteen checks.
- Serialize nonfinite evidence samples as null in strict JSON and retain an explicit blown_up result.

Host: Python 3.13, pinned SDK b59a468; 896 passed, 68 skipped, 74 subtests passed. Ruff passes;
Pyright reports zero errors. The new clearance regression fails on the original #56 source
(`sph-followup-baseline.log`) and passes after the repair. Birth positions are sampled immediately
after emission, before subsequent solver motion; all four graph/eager and lent/owned cases pass.

CUDA: 32 focused tests passed, including the four actual CUDA emitter cases. Blender: stock 5.2.0
fbe6228777e7, NVIDIA RTX 4080 SUPER, Vulkan, isolated installed extension with pinned SDK;
all fifteen checks passed (timeline clock, fewer adaptive calls, bit-identical rewind, live switches,
normal/direct equality, fixed-step bake, and clean shutdown). See the installed file manifest,
result.json, CUDA log and gate receipt 77434bb8955f. The included screenshot is from that run.

This is correctness evidence, not a new performance benchmark. Timings came from a hidden verification
desktop and are not speed claims. The original one-million-particle timing remains historical.
The owner explicitly accepted the synchronous measured-speed wait as an opt-in limitation in
PR #56 comment 8152779995; this follow-up preserves that decision. It does not publish a release
or accept unrelated local UI work.
