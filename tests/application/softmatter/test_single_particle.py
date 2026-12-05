"""1 粒子の数値計算を解析解・保存量と照合する。"""

import numpy as np
import pytest

from physlab.application.softmatter.single_particle import (
    icep_curves,
    jeffery_orbit,
    poiseuille_orbits,
)


@pytest.mark.parametrize("aspect", [1.5, 3.0, 8.0])
def test_jeffery_period_and_angle(aspect: float) -> None:
    result = jeffery_orbit(aspect=aspect, periods=1.5)
    assert result.period_measured == pytest.approx(result.period_theory, rel=1e-5)
    np.testing.assert_allclose(result.theta, result.theta_exact, atol=1e-5)


def test_swimmer_keeps_its_hamiltonian_and_swings_or_tumbles() -> None:
    result = poiseuille_orbits()
    assert result.max_drift < 1e-6
    for orbit in result.orbits:
        turned = np.abs(orbit.psi - orbit.psi[0]).max()
        if orbit.hamiltonian[0] < 2:
            assert np.abs(orbit.psi).max() < np.pi  # スイング
        else:
            assert turned > 2 * np.pi  # タンブリング
        assert np.abs(orbit.y).max() <= result.half_width * 1.001


def test_icep_curves_scale_quadratically() -> None:
    curves = icep_curves()
    assert curves.speed_theory[40] == pytest.approx(4 * curves.speed_theory[20])
    assert curves.speed_scaled[-1] == pytest.approx(0.09 * curves.speed_theory[-1])
