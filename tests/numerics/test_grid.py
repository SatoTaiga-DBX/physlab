"""双一次補間。"""

import numpy as np

from physlab.numerics.grid import Grid


def test_interpolation_is_exact_for_linear_functions() -> None:
    grid = Grid(x0=-1.0, y0=2.0, h=0.5, nx=9, ny=7)
    points = grid.points()
    field = 3.0 * points[..., 0] - 2.0 * points[..., 1] + 1.0
    rng = np.random.default_rng(0)
    sample = np.column_stack([rng.uniform(-1, 3, 50), rng.uniform(2, 5, 50)])
    expected = 3.0 * sample[:, 0] - 2.0 * sample[:, 1] + 1.0
    np.testing.assert_allclose(grid.interpolate(field, sample), expected, atol=1e-12)


def test_stacked_fields_and_clamping_outside() -> None:
    grid = Grid(0.0, 0.0, 1.0, 3, 3)
    fields = np.stack([np.arange(9.0).reshape(3, 3), -np.arange(9.0).reshape(3, 3)])
    out = grid.interpolate(fields, np.array([[[10.0, 10.0], [-5.0, -5.0]]]))
    assert out.shape == (2, 1, 2)
    np.testing.assert_allclose(out[0, 0], [8.0, 0.0])
    np.testing.assert_allclose(out[1, 0], [-8.0, 0.0])
