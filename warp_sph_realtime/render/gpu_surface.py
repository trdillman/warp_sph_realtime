"""Draws the liquid's surface mesh (sim/surface.py explains how it lies in the frame).

The liquid look is the one of ``gpu_ssfr``, with the mesh in place of the particles: the depth pass keeps the mesh's own
normals, so no screen-space filter is needed, and the thickness is the real one, back minus front. Nothing here knows
how many faces there are: the vertex stage reads it from the frame and collapses the rest.
"""
from __future__ import annotations

from .gpu_points import CORNERS
from .gpu_ssfr import COMPOSITE_FRAGMENT, SSFRRenderer

MESH_VERTEX = """
vec4 entry(int i) {
    return texelFetch(positions, ivec2(i % 4096, i / 4096), 0);
}

vec3 unpack_normal(float code) {
    vec2 o = vec2(floor(code / 4096.0), mod(code, 4096.0)) / 4095.0 * 2.0 - 1.0;
    vec3 n = vec3(o, 1.0 - abs(o.x) - abs(o.y));
    float t = max(-n.z, 0.0);
    n.x += n.x >= 0.0 ? -t : t;
    n.y += n.y >= 0.0 ? -t : t;
    return normalize(n);
}

void main() {
    vec4 head = entry(0);
    if (gpu_InstanceIndex >= int(head.y)) {
        eye = normal = vec3(0.0);
        gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }
    vec4 face = entry(int(head.z) - 1 - gpu_InstanceIndex);
    float index = corner.y < 0.0 ? (corner.x < 0.0 ? face.x : face.y) : (corner.x > 0.0 ? face.z : face.w);
    vec4 vertex = entry(int(index));
    vec4 world = vec4(vertex.xyz, 1.0);
    vec3 n = unpack_normal(vertex.w);
    eye = vec3(dot(u_view0, world), dot(u_view1, world), dot(u_view2, world));
    normal = vec3(dot(u_view0.xyz, n), dot(u_view1.xyz, n), dot(u_view2.xyz, n));
    gl_Position = u_proj * vec4(eye, 1.0);
}
"""

MESH_DEPTH_FRAGMENT = """
void main() {
    fragColor = vec4(eye.z, normalize(normal) * (gl_FrontFacing ? 1.0 : -1.0));
}
"""

# Distances from the eye plane: every ray leaves a closed mesh as often as it enters it.
MESH_THICKNESS_FRAGMENT = """
void main() {
    fragColor = vec4(gl_FrontFacing ? eye.z : -eye.z, 0.0, 0.0, 0.0);
}
"""


# The mesh's normal instead of one worked out from the neighbouring pixels. Where the surface bends within a pixel or two
# (drops, rims, sharp edges), reflections spread out and fade, as they do in a sharper picture: otherwise such places
# turn into white dots.
SURFACE_NORMAL = """    vec3 N = vec3(0.0);
    for (int i = 0; i < 9; ++i) {
        vec4 near = texelFetch(depth_tex, clamp(px + ivec2(i % 3, i / 3) - 1, ivec2(0), size - 1), 0);
        N += near.r < -1e-4 ? near.yzw : vec3(0.0);
    }
    float flatness = clamp(length(N) / 9.0, 0.0, 1.0);
    N = normalize(texelFetch(depth_tex, px, 0).yzw);
    float shine = 96.0 * flatness / (flatness + 96.0 * (1.0 - flatness));

"""


def _composite() -> str:
    """The liquid composite with SURFACE_NORMAL."""
    text = COMPOSITE_FRAGMENT
    start, end = text.index('    float zl = '), text.index('    vec3 V = ')
    text = text[:start] + SURFACE_NORMAL + text[end:]
    for old, new in ((' * pow(1.0 - cos_theta, 5.0)', ' * pow(1.0 - cos_theta, 5.0) * flatness * flatness'),
                     ('pow(max(dot(N, H), 0.0), 96.0)', 'pow(max(dot(N, H), 0.0), shine) * (shine + 2.0) / 98.0')):
        assert text.count(old) == 1
        text = text.replace(old, new)
    return text


class SurfaceRenderer(SSFRRenderer):
    COMPOSITE = _composite()
    THICKNESS_FORMAT = 'RGBA32F'  # sums of distances: half floats would show steps
    FILTERED = False

    def _sprite_passes(self, sprite_push: tuple) -> dict:
        push = tuple(p for p in sprite_push if p[1] != 'u_params')  # a mesh has no sprite size
        return {name: self._mesh_pass(name, push, fragment)
                for name, fragment in (('depth', MESH_DEPTH_FRAGMENT), ('thickness', MESH_THICKNESS_FRAGMENT))}

    def _mesh_pass(self, name: str, push: tuple, fragment: str) -> tuple:
        gpu = self._gpu
        info = gpu.types.GPUShaderCreateInfo()
        info.vertex_in(0, 'VEC2', 'corner')
        info.sampler(0, 'FLOAT_2D', 'positions')
        for kind, uniform in push:
            info.push_constant(kind, uniform)
        iface = gpu.types.GPUStageInterfaceInfo(f'warp_sph_surface_{name}')
        iface.smooth('VEC3', 'eye')
        iface.smooth('VEC3', 'normal')
        info.vertex_out(iface)
        info.fragment_out(0, 'VEC4', 'fragColor')
        info.vertex_source(MESH_VERTEX)
        info.fragment_source(fragment)
        shader = gpu.shader.create_from_info(info)
        return shader, self._batch_factory(shader, 'TRIS', {'corner': CORNERS})

    def _sprites(self, name: str, frame, proj, rows, params):
        super()._sprites(name, frame, proj, rows, None)
