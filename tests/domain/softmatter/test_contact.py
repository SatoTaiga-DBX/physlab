"""排除体積の幾何。"""

import numpy as np
import pytest

from physlab.domain.softmatter.contact import bead_offsets, closest_points_on_segments, repulsion
from physlab.domain.softmatter.rod import Rod


def _distance(c1, a1, s, c2, a2, t):
    return np.linalg.norm(c1 + s * a1 - c2 - t * a2)


def test_closest_points_beat_a_brute_force_search() -> None:
    rng = np.random.default_rng(1)
    half = 2.0
    grid = np.linspace(-half, half, 401)
    for _ in range(100):
        c1, c2 = rng.uniform(-3, 3, 2), rng.uniform(-3, 3, 2)
        th1, th2 = rng.uniform(-np.pi, np.pi, 2)
        a1 = np.array([np.cos(th1), np.sin(th1)])
        a2 = np.array([np.cos(th2), np.sin(th2)])
        s, t = closest_points_on_segments(c1, a1, c2, a2, half)
        first = c1 + grid[:, None] * a1
        second = c2 + grid[:, None] * a2
        brute = np.sqrt(((first[:, None, :] - second[None, :, :]) ** 2).sum(axis=2)).min()
        assert abs(s) <= half + 1e-12 and abs(t) <= half + 1e-12
        assert _distance(c1, a1, s, c2, a2, t) <= brute + 1e-9


def test_closest_points_of_parallel_segments() -> None:
    axis = np.array([1.0, 0.0])
    s, t = closest_points_on_segments(np.array([0.0, 0.0]), axis, np.array([1.0, 3.0]), axis, 2.0)
    assert _distance(np.zeros(2), axis, s, np.array([1.0, 3.0]), axis, t) == pytest.approx(3.0)


def test_no_force_without_overlap() -> None:
    np.testing.assert_allclose(repulsion(np.array([-1.0, 0.0, 0.5]), 2.0), [0.0, 0.0, 1.0])


def test_end_beads_touch_the_ends_of_the_rod() -> None:
    rod = Rod(length=6e-6, diameter=2e-6)
    offsets = bead_offsets(rod)
    assert offsets.max() + rod.diameter / 2 == pytest.approx(rod.length / 2)
    assert np.diff(offsets).max() <= rod.diameter / 2 + 1e-12
