"""実験のまとめ方（割合の定義と規格化）。"""

import numpy as np
import pytest

from physlab.application.softmatter import experiments
from physlab.application.softmatter.environment import build_environment
from physlab.domain.softmatter.channel import UM, straight


@pytest.fixture(scope="module")
def summary():
    environment = build_environment(straight(), 15 * UM, wall_spacing=0.5 * UM)
    side = experiments.conditions()[1]
    return experiments.run_condition(environment, side, duration=20.0, injection_rate=5.0)


def test_fractions_are_between_zero_and_one(summary) -> None:
    for value in (summary.near_wall_fraction, summary.upstream_fraction):
        assert 0 <= value <= 1


def test_wall_profile_covers_the_half_width(summary) -> None:
    bins, density = experiments.wall_profile(summary.result, start=0.0)
    np.testing.assert_allclose(bins * 1e6, np.arange(0.5, 20.0, 1.0))
    assert np.all(np.isfinite(density)) and np.all(density >= 0)


def test_uniformly_scattered_points_have_unit_density() -> None:
    from physlab.application.softmatter.rods import Frame, RunParams, RunResult

    environment = build_environment(straight(), 15 * UM, wall_spacing=0.5 * UM)
    rng = np.random.default_rng(0)
    points = np.column_stack([rng.uniform(0, 240, 200000), rng.uniform(-20, 20, 200000)]) * UM
    frame = Frame(1.0, points, np.zeros(len(points)), np.arange(len(points)))
    result = RunResult(RunParams(), environment, [frame], [], 0, 0, 0.0)
    _, density = experiments.wall_profile(result, start=0.0)
    np.testing.assert_allclose(density, 1.0, atol=0.06)
