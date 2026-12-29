"""Builds the liquid's surface as a mesh, on the GPU, from the particles. Display only.

Each particle is spread over the grid nodes around it. A node then knows the average position of the particles near it,
and its distance to that point, minus a radius, is the distance to the surface (Zhu and Bridson 2005). The mesh has one
vertex in every grid cell the surface crosses and one four-sided face for every grid edge it crosses (surface nets), so
it is closed.

The number of faces changes all the time, and nothing here waits for it. The mesh is written into arrays of a fixed
length, one position and one value per entry, the same shape the particles travel in:

- entry 0: the number of vertices, the number of faces and the length; the value is the number of faces that were left
  out for lack of room;
- entries 1, 2, ...: the vertices. The value is the normal, see ``pack_normal``;
- the last entry, the one before it, ...: the faces, as the entries of their four vertices.
"""

import warp as wp

MAX_NODES = 32_000_000  # 24 bytes each; a larger domain gets coarser cells
LOOSE = 0.3  # cells added to the radius of a loose drop, which gives it nearly its true volume
LATE = 8  # builds between automatic coarsening decisions
PAD = 4  # cells around the domain, so the surface is closed at its walls


@wp.func
def share(q: float, corner: int) -> float:
    """How much of a particle at fraction ``q`` of a cell goes to the node at its start (0) or end (1)."""
    return wp.where(corner == 1, q, 1.0 - q)


@wp.kernel(enable_backward=False)
def k_adapt(state: wp.array[float], counts: wp.array[wp.int32], capacity: int):
    if state[1] > 0.0:
        state[1] -= 1.0
    elif float(counts[0] + counts[1]) > 0.8 * float(capacity):
        state[0] *= 1.1
        state[1] = float(LATE)


@wp.func
def active_shape(size: wp.vec3, cell: float, capacity: wp.vec3i) -> wp.vec3i:
    # Device float32 division can round across the host allocation's integer boundary.
    return wp.vec3i(wp.min(int(size[0] / cell) + 2 * PAD + 2, capacity[0]),
                    wp.min(int(size[1] / cell) + 2 * PAD + 2, capacity[1]),
                    wp.min(int(size[2] / cell) + 2 * PAD + 2, capacity[2]))


@wp.kernel(enable_backward=False)
def k_spread(positions: wp.array[wp.vec3], corner: wp.vec3, size: wp.vec3,
             state: wp.array[float], nodes: wp.array3d[wp.vec4]):
    cell = state[0]
    lower = corner - wp.vec3(float(PAD) * cell)
    per_cell = 1.0 / cell
    shape = active_shape(size, cell, wp.vec3i(nodes.shape[0], nodes.shape[1], nodes.shape[2]))
    p = (positions[wp.tid()] - lower) * per_cell
    for axis in range(3):
        if not (p[axis] >= 1.0 and p[axis] < float(shape[axis] - 2)):
            return  # outside the domain: an unused slot, or a particle that got lost
    i, j, k = int(p[0]), int(p[1]), int(p[2])
    f = p - wp.vec3(float(i), float(j), float(k))
    for a in range(2):
        for b in range(2):
            for c in range(2):
                weight = share(f[0], a) * share(f[1], b) * share(f[2], c)
                offset = f - wp.vec3(float(a), float(b), float(c))
                wp.atomic_add(nodes, i + a, j + b, k + c, wp.vec4(offset[0], offset[1], offset[2], 1.0) * weight)


@wp.kernel(enable_backward=False)
def k_distance(nodes: wp.array3d[wp.vec4], spacing: float, size: wp.vec3,
               state: wp.array[float], distance: wp.array3d[float]):
    """Signed distance to the surface in cells. The 27 nodes around are blended, which smooths the surface."""
    i, j, k = wp.tid()  # pyright: ignore[reportGeneralTypeIssues]
    shape = active_shape(size, state[0], wp.vec3i(distance.shape[0], distance.shape[1], distance.shape[2]))
    if i >= shape[0] or j >= shape[1] or k >= shape[2]:
        return
    radius = 0.65 + 0.1 * spacing / state[0]
    total = wp.vec3(0.0)
    weight = float(0.0)
    for a in range(-1, 2):
        for b in range(-1, 2):
            for c in range(-1, 2):
                x, y, z = i + a, j + b, k + c
                if x < 0 or y < 0 or z < 0 or x >= shape[0] or y >= shape[1] or z >= shape[2]:
                    continue
                node = nodes[x, y, z]
                w = wp.where(a == 0, 0.5, 0.25) * wp.where(b == 0, 0.5, 0.25) * wp.where(c == 0, 0.5, 0.25)
                total += w * (wp.vec3(node[0], node[1], node[2]) + node[3] * wp.vec3(float(a), float(b), float(c)))
                weight += w * node[3]
    # Far from every particle: outside. 2 is the farthest a particle reaches.
    # The weight is 1 inside the liquid, about 1/2 at its surface and at most 1/8 next to a lone particle. That one needs
    # a larger radius: in the middle of a cell it is 0.87 from the closest node, and would vanish there.
    loose = LOOSE * wp.max(0.0, 1.0 - 4.0 * weight)
    distance[i, j, k] = wp.where(weight > 1.0e-5, wp.length(total) / wp.max(weight, 1.0e-5), 2.0) - radius - loose


@wp.func
def pack_normal(n: wp.vec3) -> float:
    """A direction as a whole number below 2^24, which a float holds exactly (octahedral, 12 + 12 bits)."""
    n = n / (wp.abs(n[0]) + wp.abs(n[1]) + wp.abs(n[2]) + 1.0e-20)
    u, v = n[0], n[1]
    if n[2] < 0.0:
        u = (1.0 - wp.abs(n[1])) * wp.where(n[0] >= 0.0, 1.0, -1.0)
        v = (1.0 - wp.abs(n[0])) * wp.where(n[1] >= 0.0, 1.0, -1.0)
    return wp.round((u * 0.5 + 0.5) * 4095.0) * 4096.0 + wp.round((v * 0.5 + 0.5) * 4095.0)


@wp.kernel(enable_backward=False)
def k_vertices(distance: wp.array3d[float], corner: wp.vec3, size: wp.vec3, state: wp.array[float],
               vertex: wp.array3d[wp.int32],
               counts: wp.array[wp.int32], out: wp.array[wp.vec3], values: wp.array[float]):
    i, j, k = wp.tid()  # pyright: ignore[reportGeneralTypeIssues]
    cell = state[0]
    shape = active_shape(size, cell, wp.vec3i(distance.shape[0], distance.shape[1], distance.shape[2]))
    if i >= shape[0] - 1 or j >= shape[1] - 1 or k >= shape[2] - 1:
        return
    lower = corner - wp.vec3(float(PAD) * cell)
    total = wp.vec3(0.0)
    crossings = float(0.0)
    for e in range(12):  # the cell's edges
        axis, u, v = e // 4, e % 2, (e // 2) % 2
        a = wp.where(axis == 0, wp.vec3i(0, u, v), wp.where(axis == 1, wp.vec3i(u, 0, v), wp.vec3i(u, v, 0)))
        along = wp.vec3i(wp.where(axis == 0, 1, 0), wp.where(axis == 1, 1, 0), wp.where(axis == 2, 1, 0))
        da = distance[i + a[0], j + a[1], k + a[2]]
        db = distance[i + a[0] + along[0], j + a[1] + along[1], k + a[2] + along[2]]
        if (da < 0.0) != (db < 0.0):
            total += wp.vec3(a) + wp.vec3(along) * (da / (da - db))
            crossings += 1.0
    if crossings == 0.0:
        return
    p = total / crossings
    normal = wp.vec3(0.0)  # which way the distance grows at p
    for a in range(2):
        for b in range(2):
            for c in range(2):
                d = distance[i + a, j + b, k + c]
                x, y, z = share(p[0], a), share(p[1], b), share(p[2], c)
                normal += d * wp.vec3(wp.where(a == 1, 1.0, -1.0) * y * z, wp.where(b == 1, 1.0, -1.0) * x * z,
                                      wp.where(c == 1, 1.0, -1.0) * x * y)
    entry = 1 + wp.atomic_add(counts, 0, 1)
    vertex[i, j, k] = entry
    if entry < out.shape[0]:
        out[entry] = lower + cell * (p + wp.vec3(float(i), float(j), float(k)))
        values[entry] = pack_normal(normal)


@wp.kernel(enable_backward=False)
def k_faces(distance: wp.array3d[float], size: wp.vec3, state: wp.array[float],
            vertex: wp.array3d[wp.int32], counts: wp.array[wp.int32],
            out: wp.array[wp.vec3], values: wp.array[float]):
    i, j, k = wp.tid()  # pyright: ignore[reportGeneralTypeIssues]
    i, j, k = i + 1, j + 1, k + 1
    shape = active_shape(size, state[0], wp.vec3i(distance.shape[0], distance.shape[1], distance.shape[2]))
    if i >= shape[0] - 1 or j >= shape[1] - 1 or k >= shape[2] - 1:
        return
    inside = distance[i, j, k] < 0.0
    for axis in range(3):
        x, y, z = wp.where(axis == 0, 1, 0), wp.where(axis == 1, 1, 0), wp.where(axis == 2, 1, 0)
        if inside == (distance[i + x, j + y, k + z] < 0.0):
            continue
        # The four cells around this edge, in order. (z, x, y) and (y, z, x) are the other two axes.
        a = vertex[i - z - y, j - x - z, k - y - x]
        b = vertex[i - y, j - z, k - x]
        c = vertex[i, j, k]
        d = vertex[i - z, j - x, k - y]
        entry = out.shape[0] - 1 - wp.atomic_add(counts, 1, 1)
        if entry > counts[0]:  # the vertices are all counted by now
            out[entry] = wp.vec3(float(a), float(wp.where(inside, b, d)), float(c))  # seen from outside: CCW
            values[entry] = float(wp.where(inside, d, b))


@wp.kernel(enable_backward=False)
def k_header(counts: wp.array[wp.int32], out: wp.array[wp.vec3], values: wp.array[float]):
    length = out.shape[0]
    faces = wp.clamp(length - 1 - counts[0], 0, counts[1])
    out[0] = wp.vec3(float(counts[0]), float(faces), float(length))
    values[0] = float(counts[1] - faces)


class LiquidSurface:
    """The grid for one domain. ``build`` only queues GPU work."""

    def __init__(self, domain_min, domain_max, spacing: float, device):
        size = [float(b) - float(a) for a, b in zip(domain_min, domain_max, strict=True)]
        self._size, self._corner, self._spacing = size, [float(a) for a in domain_min], spacing
        cell = spacing
        while self._nodes(cell) > MAX_NODES:
            cell *= 1.05
        self.device = device
        nodes = self._nodes(cell)
        self._memory = (wp.empty(nodes, dtype=wp.vec4, device=device), wp.empty(nodes, dtype=float, device=device),
                        wp.empty(nodes, dtype=wp.int32, device=device))
        self.shape = self._shape(cell)
        self._spread, self._distance, self._vertex = (a.reshape(self.shape) for a in self._memory)
        self._state = wp.array([cell, 0.0], dtype=float, device=device)
        self._built = False
        self._counts = wp.zeros(2, dtype=wp.int32, device=device)

    def _shape(self, cell: float) -> tuple:
        return tuple(int(s / cell) + 2 * PAD + 2 for s in self._size)

    def _nodes(self, cell: float) -> int:
        nx, ny, nz = self._shape(cell)
        return nx * ny * nz

    @property
    def cell(self) -> float:
        """Explicit diagnostic snapshot; never read by build, publication or the panel."""
        return float(self._state.numpy()[0])

    @property
    def radius(self) -> float:
        return 0.65 + 0.1 * self._spacing / self.cell

    def build(self, positions: wp.array, out: wp.array, values: wp.array) -> int:
        """Writes the surface around ``positions`` into ``out`` and ``values`` (see the module). Returns how many
        faces to ask the GPU to draw: more than there can be, because the shader skips those that are not there.

        A splash can need more entries than there are. The cells get coarser before that happens, for good."""
        device = self.device
        corner, size = wp.vec3(*self._corner), wp.vec3(*self._size)
        cells = tuple(n - 1 for n in self.shape)
        wp.launch(k_adapt, dim=1, inputs=[self._state, self._counts, len(out)], device=device)
        self._spread.zero_()
        self._counts.zero_()
        wp.launch(k_spread, dim=len(positions), inputs=[positions, corner, size, self._state, self._spread],
                  device=device)
        wp.launch(k_distance, dim=self.shape, inputs=[self._spread, self._spacing, size, self._state, self._distance],
                  device=device)
        wp.launch(k_vertices, dim=cells, inputs=[self._distance, corner, size, self._state, self._vertex, self._counts,
                                                 out, values], device=device)
        wp.launch(k_faces, dim=tuple(n - 1 for n in cells), inputs=[self._distance, size, self._state,
                                                                    self._vertex, self._counts,
                                                                    out, values], device=device)
        wp.launch(k_header, dim=1, inputs=[self._counts, out, values], device=device)
        self._built = True
        return len(out) - 1  # the GPU header rejects every instance beyond the current face count

    def skip(self):
        """No host face-count estimate is retained across display modes."""

    @property
    def counts(self) -> tuple[int, int]:
        """Explicit diagnostic snapshot, outside normal build/draw/panel refresh."""
        if not self._built:
            return -1, -1
        vertices, faces = self._counts.numpy()
        return int(vertices), int(faces)
