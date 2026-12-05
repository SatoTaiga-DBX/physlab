"""ストークス方程式の解法: 直線流路の放物線、流量の保存、対称な分岐。"""

import numpy as np
import pytest

from physlab.numerics.stokes import Opening, solve_stokes


def _channel(n_across: int, aspect: int = 4):
    """幅 1、長さ ``aspect`` の直線流路。上下は箱の端（壁）。"""
    h = 1.0 / n_across
    fluid = np.ones((n_across, aspect * n_across), dtype=bool)
    y = (np.arange(n_across) + 0.5) * h
    profile = 6 * y * (1 - y)  # 平均 1
    profile *= 1.0 / profile.mean()
    return fluid, h, y, profile


def _solve(n_across: int):
    fluid, h, y, profile = _channel(n_across)
    solution = solve_stokes(
        fluid, h, {"left": Opening("velocity", profile), "right": Opening("pressure", 0.0)}
    )
    return solution, y


def test_straight_channel_gives_a_parabola_with_second_order_accuracy() -> None:
    errors = []
    for n in (8, 16, 32):
        solution, y = _solve(n)
        middle = solution.u[:, solution.u.shape[1] // 2]
        errors.append(np.abs(middle - 6 * y * (1 - y)).max())
    assert errors[0] / errors[1] > 3.0
    assert errors[1] / errors[2] > 3.0
    assert errors[2] < 5e-3


def test_pressure_falls_at_the_poiseuille_rate() -> None:
    solution, _ = _solve(32)
    pressure = solution.p[16]
    x = (np.arange(pressure.size) + 0.5) * solution.h
    slope = np.polyfit(x[30:90], pressure[30:90], 1)[0]
    # dp/dx = −8 u_max / w² で u_max = 1.5（粘度 1、幅 1）
    assert slope == pytest.approx(-12.0, rel=0.01)


def test_mass_is_conserved() -> None:
    solution, _ = _solve(16)
    assert np.abs(solution.divergence()).max() < 1e-9
    assert solution.flux("right") == pytest.approx(-solution.flux("left"), rel=1e-10)


def test_a_symmetric_junction_splits_evenly() -> None:
    n = 40
    fluid = np.zeros((n, n), dtype=bool)
    fluid[:26, 15:25] = True  # 下からの幹
    fluid[16:26, :] = True  # 横棒
    inflow = np.zeros(n)
    inflow[15:25] = 1.0
    solution = solve_stokes(
        fluid,
        1.0,
        {
            "bottom": Opening("velocity", inflow),
            "left": Opening("pressure", 0.0),
            "right": Opening("pressure", 0.0),
        },
    )
    total = -solution.flux("bottom")
    assert total == pytest.approx(10.0)
    assert solution.flux("left") == pytest.approx(total / 2, rel=1e-6)
    assert solution.flux("right") == pytest.approx(total / 2, rel=1e-6)
    assert np.all(solution.u[~fluid[:, 0], 0] == 0)  # 壁の面は静止


def test_needs_a_pressure_opening() -> None:
    fluid = np.ones((4, 4), dtype=bool)
    with pytest.raises(ValueError):
        solve_stokes(fluid, 1.0, {"left": Opening("velocity", 1.0)})
