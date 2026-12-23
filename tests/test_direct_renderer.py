"""The direct point renderer hands Blender the matrix type its shaders accept."""
from __future__ import annotations

from types import SimpleNamespace

from warp_sph_realtime.render import direct_renderer as dr


class Matrix:
    """Like ``mathutils.Matrix`` for what the renderer uses: ``@``, ``copy`` and ``m[row][column]``."""

    def __init__(self, rows):
        self.rows = [[float(v) for v in row] for row in rows]

    def __getitem__(self, i):
        return self.rows[i]

    def copy(self):
        return Matrix(self.rows)

    def __matmul__(self, other):
        return Matrix([[sum(self.rows[r][k] * other.rows[k][c] for k in range(4)) for c in range(4)]
                       for r in range(4)])


def test_scaling_keeps_the_matrix_type_and_leaves_the_translation_column():
    matrix = Matrix([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]])
    scaled = dr.scaled_columns(matrix, 10.0)
    assert isinstance(scaled, Matrix) and scaled.rows[0] == [10, 20, 30, 4] and scaled.rows[3] == [130, 140, 150, 16]
    assert matrix.rows[0] == [1, 2, 3, 4]


def test_the_points_draw_passes_a_matrix_to_the_shader():
    identity = Matrix([[float(r == c) for c in range(4)] for r in range(4)])
    sent = {}
    shader = SimpleNamespace(bind=lambda: None, uniform_float=sent.__setitem__)
    state = SimpleNamespace(
        viewport_get=lambda: (0, 0, 640, 480), depth_test_get=lambda: 'NONE', depth_mask_get=lambda: False,
        blend_get=lambda: 'NONE', depth_test_set=lambda v: None, depth_mask_set=lambda v: None,
        blend_set=lambda v: None, program_point_size_set=lambda v: None)
    gpu = SimpleNamespace(state=state, matrix=SimpleNamespace(
        get_model_view_matrix=lambda: identity, get_projection_matrix=lambda: identity))
    renderer = dr.DirectPointRenderer(gpu)
    renderer._shader = shader
    source = SimpleNamespace(count=10, scale=2.0, draw=lambda shader, advance: True)
    settings = SimpleNamespace(mode=0, size=2.0, radius=0.01, color=(1.0, 1.0, 1.0, 1.0), depth_test=False)
    original = dr.uniforms
    dr.uniforms = lambda view, size, settings: {'u_right': (1.0, 0.0, 0.0, 2.0), 'u_up': (0.0, 1.0, 0.0, 0.0),
                                                'u_color': settings.color, 'u_viewport': size}
    try:
        assert renderer.draw(source, settings) is True
    finally:
        dr.uniforms = original
    assert isinstance(sent['u_mvp'], Matrix) and sent['u_mvp'].rows[0] == [2.0, 0.0, 0.0, 0.0]
    assert sent['u_viewport'] == (0.0, 0.0, 640, 480)
