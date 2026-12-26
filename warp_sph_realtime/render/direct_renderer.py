"""Draws particles straight from the lent vertex buffers (direct draw): POINTS, spheres and liquid.

Blender's Python shaders have no per-instance attribute, so the six-vertex quads of ``gpu_points`` and
``gpu_ssfr`` become one point sprite per particle with the same size, depth and lighting maths. The
sprite coordinate comes from ``gl_FragCoord`` and the sprite centre in pixels (``gl_PointCoord`` was
measurably further from the quad image on the test GPU). Sprites are limited to the driver's point
size (2048 px on the test GPU), which only a sphere wider than that on screen would notice.

The ``source`` given to ``draw`` is not a texture frame: ``source.draw(shader, advance)`` issues the
POINTS draw and returns False when no completed frame exists, ``source.count`` is the point count and
``source.scale`` turns the buffer's metres into scene units.
"""
from __future__ import annotations

from typing import Any

from .gpu_points import SSFR, uniforms
from .gpu_ssfr import DEPTH_FRAGMENT, THICKNESS_FRAGMENT, SSFRRenderer

POINT_VERTEX = """
void main() {
    gl_Position = u_mvp * vec4(pos, 1.0);
    float size_px = u_right.w;
    if (u_up.w > 0.5) {
        vec4 edge = u_mvp * vec4(pos + u_right.xyz * u_right.w, 1.0);
        size_px = abs(edge.x / edge.w - gl_Position.x / gl_Position.w) * u_viewport.z;
    }
    gl_PointSize = size_px;
    vec2 centre_px = (gl_Position.xy / gl_Position.w * 0.5 + 0.5) * u_viewport.zw + u_viewport.xy;
    sprite = vec4(centre_px, size_px * 0.5, 0.0);
}
"""

POINT_FRAGMENT = """
void main() {
    if (u_up.w < 0.5) {
        fragColor = u_color;
        return;
    }
    vec2 uv = (gl_FragCoord.xy - sprite.xy) / sprite.z;
    float r2 = dot(uv, uv);
    if (r2 > 1.0) {
        discard;
    }
    float nz = sqrt(1.0 - r2);
    float diffuse = 0.3 + 0.7 * max(dot(normalize(vec3(uv.x, uv.y, nz)), normalize(vec3(0.35, 0.45, 0.82))), 0.0);
    float spec = pow(max(nz, 0.0), 48.0) * 0.25;
    fragColor = vec4(u_color.rgb * diffuse + vec3(spec), u_color.a);
}
"""

# The view rows already carry the metres-to-scene scale. The sprite passes draw into offscreens whose
# viewport starts at (0, 0), so the centre needs no origin.
LIQUID_VERTEX = """
void main() {
    vec4 world = vec4(pos, 1.0);
    vec3 eye = vec3(dot(u_view0, world), dot(u_view1, world), dot(u_view2, world));
    float radius = u_params.x;
    bool is_ortho = abs(u_proj[3][3] - 1.0) < 0.1 || abs(u_proj[3][2]) < 1e-4;
    float proj_scale = u_proj[1][1] * u_params.y * 0.5;
    float size_px = is_ortho ? radius * 2.0 * proj_scale : radius * proj_scale / max(-eye.z, 0.1);
    size_px = clamp(size_px, 1.5, 96.0);
    gl_Position = u_proj * vec4(eye, 1.0);
    gl_PointSize = size_px;
    centre = vec4(eye, radius);
    vec2 centre_px = (gl_Position.xy / gl_Position.w * 0.5 + 0.5) * vec2(u_params.z, u_params.y);
    sprite = vec4(centre_px, size_px * 0.5, 0.0);
}
"""

_UV_FROM_SPRITE = """void main() {
    vec2 uv = (gl_FragCoord.xy - sprite.xy) / sprite.z;
"""


def liquid_fragment(quad_fragment: str) -> str:
    """The quad pass's fragment shader with ``uv`` derived from the sprite instead of interpolated."""
    head = "void main() {\n"
    if quad_fragment.count(head) != 1:
        raise ValueError("unexpected liquid fragment shader layout")
    return quad_fragment.replace(head, _UV_FROM_SPRITE)


def _sprite_shader(gpu: Any, name: str, push: tuple, vertex: str, fragment: str, interface: tuple,
                   depth_write: bool = False):
    info = gpu.types.GPUShaderCreateInfo()
    info.vertex_in(0, 'VEC3', 'pos')
    for kind, uniform in push:
        info.push_constant(kind, uniform)
    iface = gpu.types.GPUStageInterfaceInfo(f'warp_sph_direct_{name}')
    for attr in interface:
        iface.flat('VEC4', attr)
    info.vertex_out(iface)
    info.fragment_out(0, 'VEC4', 'fragColor')
    if depth_write:
        info.depth_write('ANY')
    info.vertex_source(vertex)
    info.fragment_source(fragment)
    return gpu.shader.create_from_info(info)


class DirectPointRenderer:
    """POINTS and SPHERES modes."""

    PUSH = (('MAT4', 'u_mvp'), ('VEC4', 'u_right'), ('VEC4', 'u_up'), ('VEC4', 'u_color'),
            ('VEC4', 'u_viewport'))  # 128 bytes; the scale is folded into u_mvp and u_right

    def __init__(self, gpu_module: Any = None):
        self._gpu = gpu_module
        self._shader: Any = None

    def _build(self):
        self._shader = _sprite_shader(self._gpu, 'points', self.PUSH, POINT_VERTEX, POINT_FRAGMENT, ('sprite',))

    def draw(self, source, settings) -> bool:
        if source is None or source.count <= 0:
            return False
        if self._gpu is None:
            import gpu
            self._gpu = gpu
        gpu = self._gpu
        if self._shader is None:
            self._build()
        view = gpu.matrix.get_model_view_matrix()
        projection = gpu.matrix.get_projection_matrix()
        viewport = tuple(gpu.state.viewport_get())
        values = uniforms(view, viewport[2:], settings)
        # Buffers hold metres: scale the whole MVP's xyz columns, and give the sphere radius in metres.
        mvp = scaled_columns(projection @ view, source.scale)
        right = values['u_right']
        values['u_right'] = (*right[:3], right[3] / source.scale if settings.mode else right[3])
        values['u_viewport'] = (float(viewport[0]), float(viewport[1]), *values['u_viewport'][:2])
        state = gpu.state
        saved = (state.depth_test_get(), state.depth_mask_get(), state.blend_get())
        try:
            state.depth_test_set('LESS_EQUAL' if settings.depth_test else 'NONE')
            state.depth_mask_set(settings.depth_test)
            state.blend_set('ALPHA' if settings.color[3] < 1.0 else 'NONE')
            state.program_point_size_set(True)
            shader = self._shader
            shader.bind()
            shader.uniform_float('u_mvp', mvp)
            for name, value in values.items():
                shader.uniform_float(name, value)
            return source.draw(shader, True)
        finally:
            state.program_point_size_set(False)
            state.depth_test_set(saved[0])
            state.depth_mask_set(saved[1])
            state.blend_set(saved[2])

    def free(self):
        self._shader = None


def scaled_columns(matrix, scale: float):
    """``matrix @ diag(scale, scale, scale, 1)`` as a new matrix of the same type: Blender's
    ``uniform_float`` takes a ``mathutils.Matrix`` for a MAT4, not nested lists."""
    scaled = matrix.copy()
    for row in range(4):
        for column in range(3):
            scaled[row][column] = scaled[row][column] * scale
    return scaled


class DirectLiquidRenderer(SSFRRenderer):
    """The liquid renderer with its two particle passes drawn as point sprites; filter and composite are
    inherited unchanged."""

    def _sprite_passes(self, sprite_push: tuple) -> dict:
        return {
            name: (_sprite_shader(self._gpu, name, sprite_push, LIQUID_VERTEX, liquid_fragment(fragment),
                                  ('centre', 'sprite'), depth_write), None)
            for name, fragment, depth_write in (('depth', DEPTH_FRAGMENT, True),
                                                ('thickness', THICKNESS_FRAGMENT, False))
        }

    def _sprites(self, name: str, source, proj, rows, params):
        shader = self._shaders[name]
        shader.bind()
        shader.uniform_float('u_proj', proj)
        scale = source.scale
        for i, row in enumerate(rows):
            shader.uniform_float(f'u_view{i}', (row[0] * scale, row[1] * scale, row[2] * scale, row[3]))
        shader.uniform_float('u_params', params)
        # Both passes must show the same frame, even if a newer one completes between them.
        source.draw(shader, name == 'depth')

    def draw(self, source, settings) -> bool:
        if self._gpu is None:
            import gpu
            self._gpu = gpu
        state = self._gpu.state
        state.program_point_size_set(True)
        try:
            return super().draw(source, settings)
        finally:
            state.program_point_size_set(False)


class DirectRenderer:
    """SSFR mode draws liquid, other modes draw points or spheres (like ``gpu_ssfr.ViewportRenderer``)."""

    def __init__(self, gpu_module: Any = None, batch_factory: Any = None):
        self.points = DirectPointRenderer(gpu_module)
        self.ssfr = DirectLiquidRenderer(gpu_module, batch_factory)

    def draw(self, source, settings) -> bool:
        return (self.ssfr if settings.mode == SSFR else self.points).draw(source, settings)

    def free(self):
        try:
            self.ssfr.free()
        finally:
            self.points.free()
