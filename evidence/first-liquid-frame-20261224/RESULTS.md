# First liquid frame after Start or a resize

RTX 4080 SUPER, driver 621.14, stock Blender 5.2 (fbe6228777e7) with its bundled Warp 1.18.0. 2026-12-24.
`first_frame_check.py`, 100,000 particles, viewport smoothing off, package as in 55aae99.

| Check | Vulkan | OpenGL |
| --- | --- | --- |
| First liquid draw equals the third | 0 different pixels of 19,156 liquid pixels | the same |
| First draw after a resize, two views | 0 different pixels of 8,800 | the same |
| Liquid equals the one drawn with `GPUOffScreen` | 0 different pixels | the same |
| Stop frees everything | yes | yes |

The version on main fails the first check on both backends.

- Cause: creating a `GPUOffScreen` inside a viewport draw leaves another framebuffer bound, so the rest of that draw
  lands in the wrong place. The targets are now a texture plus a `GPUFrameBuffer`.
- An earlier version of the fix lost the depth test (about 6,000 pixels differed from the old picture): a
  `GPUFrameBuffer` does not keep its textures alive. The third check and a unit test now guard that.
- The first test runs also showed 234 different pixels after a resize. That was the viewport's own smoothing, which
  refines lines over several redraws.

## The version for review, 2026-12-28

Commit d5f4505 on main 7be3854, zip 9cde7194…, same card and Blender, shared lease with other GPU jobs running.

- `first_frame_check.py`: 4 of 4 on Vulkan and on OpenGL, with the same pixel counts as in the table and 0 different.
- `split_check.py` on Vulkan, which draws the liquid through the changed code: 19 of 19. Its liquid pictures are
  byte-identical to those of the version before this change.
- Four related test files with CUDA: 83 passed.

Not run: Blender 5.3.
