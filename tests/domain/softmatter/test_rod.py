"""棒の拡散係数と Jeffery の回転。数値積分は使わず、式と極限を確かめる。"""

import numpy as np
import pytest
from scipy.integrate import quad

from physlab.domain.softmatter.rod import Rod, jeffery_angle_in_shear, jeffery_period, jeffery_rate


def test_diffusion_coefficients_at_aspect_three() -> None:
    rod = Rod(length=6e-6, diameter=2e-6, temperature=298.0, viscosity=1.0e-3)
    assert rod.diffusion_parallel * 1e12 == pytest.approx(0.13135, rel=1e-3)
    assert rod.diffusion_perpendicular * 1e12 == pytest.approx(0.11051, rel=1e-3)
    assert rod.diffusion_rotational == pytest.approx(0.013401, rel=1e-3)


def test_doubling_the_whole_rod_scales_diffusion() -> None:
    small, large = Rod(6e-6, 2e-6), Rod(12e-6, 4e-6)
    assert large.diffusion_parallel / small.diffusion_parallel == pytest.approx(1 / 2)
    assert large.diffusion_rotational / small.diffusion_rotational == pytest.approx(1 / 8)


def test_slender_rods_diffuse_faster_along_their_axis() -> None:
    ratios = [
        r.diffusion_parallel / r.diffusion_perpendicular
        for r in (Rod(6e-6, 2e-6), Rod(20e-6, 2e-6), Rod(2e-3, 2e-6))
    ]
    assert 1 < ratios[0] < ratios[1] < ratios[2] < 2


def test_rejects_a_rod_shorter_than_its_diameter() -> None:
    with pytest.raises(ValueError):
        Rod(length=1e-6, diameter=2e-6)


def test_jeffery_rate_in_simple_shear_matches_the_closed_form() -> None:
    r, shear = 3.0, 1.5
    beta = (r**2 - 1) / (r**2 + 1)
    theta = np.linspace(0, 2 * np.pi, 50)
    rate = jeffery_rate(theta, 0.0, shear, 0.0, 0.0, beta)
    expected = -shear / (r**2 + 1) * (np.cos(theta) ** 2 + r**2 * np.sin(theta) ** 2)
    np.testing.assert_allclose(rate, expected)


def test_sphere_rotates_with_half_the_vorticity() -> None:
    rate = jeffery_rate(np.array([0.3, 1.2]), 0.4, 0.7, -0.2, -0.4, beta=0.0)
    np.testing.assert_allclose(rate, 0.5 * (-0.2 - 0.7))


def test_elongated_particle_aligns_with_the_stretching_axis() -> None:
    # u = εx, v = −εy: x 方向に引き伸ばす流れ。θ=0 が安定
    assert jeffery_rate(0.1, 1.0, 0.0, 0.0, -1.0, beta=0.8) < 0
    assert jeffery_rate(-0.1, 1.0, 0.0, 0.0, -1.0, beta=0.8) > 0


def test_period_equals_the_time_to_turn_once() -> None:
    r, shear = 4.0, 0.7
    time, _ = quad(
        lambda th: (r**2 + 1) / (shear * (np.cos(th) ** 2 + r**2 * np.sin(th) ** 2)), 0, 2 * np.pi
    )
    assert jeffery_period(shear, r) == pytest.approx(time, rel=1e-8)


def test_analytic_angle_satisfies_the_equation_of_motion() -> None:
    r, shear = 3.0, 1.5
    t = np.linspace(0, 20, 20001)
    theta = jeffery_angle_in_shear(t, shear, r)
    rate = np.gradient(theta, t)
    expected = jeffery_rate(theta, 0.0, shear, 0.0, 0.0, (r**2 - 1) / (r**2 + 1))
    np.testing.assert_allclose(rate[1:-1], expected[1:-1], atol=1e-4)
