"""流路の形から作る壁と流れの場を、直線流路の解析解と比べる。"""

import numpy as np
import pytest

from physlab.application.softmatter.environment import build_environment
from physlab.domain.softmatter.channel import UM, straight, t_junction

MEAN = 10 * UM
HALF = 20 * UM


@pytest.fixture(scope="module")
def environment():
    return build_environment(straight(), MEAN, wall_spacing=0.5 * UM)


def test_wall_distance_and_normal(environment) -> None:
    points = np.array([[120, 0], [120, 18], [120, -18], [120, 23]]) * UM
    distance, normal = environment.wall.sample(points)
    np.testing.assert_allclose(distance / UM, [20, 2, 2, -3], atol=0.3)
    np.testing.assert_allclose(normal[1], [0, -1], atol=0.02)
    np.testing.assert_allclose(normal[2], [0, 1], atol=0.02)


def test_flow_is_poiseuille_and_vanishes_at_the_walls(environment) -> None:
    y = np.array([0, 10, 18, -20, 20]) * UM
    points = np.column_stack([np.full(y.size, 120 * UM), y])
    u = environment.flow.velocity_at(points)[:, 0]
    exact = 1.5 * MEAN * (1 - (y / HALF) ** 2)
    np.testing.assert_allclose(u / UM, exact / UM, atol=0.3)


def test_shear_rate_near_the_wall(environment) -> None:
    y = -15 * UM
    du_dy = environment.flow.gradient_at(np.array([[120 * UM, y]]))[1, 0]
    assert du_dy == pytest.approx(-2 * 1.5 * MEAN * y / HALF**2, rel=0.03)


def test_requested_flux_share_is_reached() -> None:
    environment = build_environment(
        t_junction(), MEAN, right_share=0.8, wall_spacing=1.0 * UM, flow_spacing=2.5 * UM
    )
    assert environment.flux_share["right"] == pytest.approx(0.8, abs=1e-6)
    assert environment.flux_share["left"] == pytest.approx(0.2, abs=1e-6)


def test_share_needs_two_side_outlets() -> None:
    with pytest.raises(ValueError):
        build_environment(straight(), MEAN, right_share=0.5, wall_spacing=1.0 * UM)
