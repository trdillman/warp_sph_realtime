"""Draws several smaller particles for each simulated one (Drawn per Particle). Display only.

The copies sit at the corners of a cube (8) or tetrahedron (4) around their particle, far enough apart to fill the
volume it stands for. Every particle has its own fixed orientation, taken from its id: the pattern does not show, and
nothing flickers when the solver reorders its arrays.
"""

import warp as wp


@wp.kernel(enable_backward=False)
def k_split(positions: wp.array[wp.vec3], speeds: wp.array[float], ids: wp.array[wp.int32], copies: int,
            spacing: float, out: wp.array[wp.vec3], out_speeds: wp.array[float]):
    tid = wp.tid()
    i, k = tid // copies, tid % copies
    x, y, z = wp.where(k & 1, 1.0, -1.0), wp.where(k & 2, 1.0, -1.0), wp.where(k & 4, 1.0, -1.0)
    reach = 0.25 * spacing  # neighbouring copies end up 1/2 spacing apart
    if copies == 4:
        z = x * y  # every other corner of the cube
        reach = 0.2227 * spacing  # 4^(-1/3) of the spacing apart
    if copies == 1:
        reach = 0.0  # the particle itself
    seed = wp.rand_init(20261224, ids[i])
    turn = wp.normalize(wp.quat(wp.randn(seed), wp.randn(seed), wp.randn(seed), wp.randn(seed)))
    out[tid] = positions[i] + wp.quat_rotate(turn, reach * wp.vec3(x, y, z))
    out_speeds[tid] = speeds[i]
