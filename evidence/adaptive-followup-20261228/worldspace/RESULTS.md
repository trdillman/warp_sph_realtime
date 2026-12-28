# Final world-space clearance correction

Addresses PR57 finding 5075101340. Animated collider meshes in the runtime are pivot-relative;
setup clearance now uses a temporary world-space MeshSet built from the original scene description,
matching emitter_nozzle_arrays. No per-step mesh rebuild or position readback was added.
The two translated-mesh regressions fail before the correction and pass afterward: a distant
nozzle must not be capped by the local-space ghost, and a nozzle near the actual collider must be capped.

Final candidate source hashes are in candidate-hashes.json. Full host suite: 898 passed,
68 skipped, 74 subtests passed. Ruff passes and Pyright reports zero errors.
34 focused CUDA tests pass. The isolated installed Blender 5.2/Vulkan run passes all 15 checks,
with exact staged package manifest and gate receipt be4a1de8d61f (exit0). The original regression
against PR56 and all original four findings remain covered in the parent directory.

These receipts supersede the initial PR57 candidate's validation for the changed source.
Runtime correctness only: no new timing claim, owner artist acceptance or release publication.
