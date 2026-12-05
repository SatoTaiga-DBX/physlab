"""ポアズイユ流の泳ぎの保存量と、平均 2 乗変位の極限。"""

import numpy as np
import pytest

from physlab.domain.softmatter import swimmer

SPEED, U_MAX, HALF = 15e-6, 22.5e-6, 20e-6


def test_poiseuille_profile_and_its_mean() -> None:
    y = np.linspace(-HALF, HALF, 20001)
    u = swimmer.poiseuille_velocity(y, U_MAX, HALF)
    assert u[0] == pytest.approx(0, abs=1e-12)
    assert u.max() == pytest.approx(U_MAX)
    assert np.trapezoid(u, y) / (2 * HALF) == pytest.approx(2 / 3 * U_MAX, rel=1e-6)


def test_hamiltonian_does_not_change_along_the_motion() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        y, psi = rng.uniform(-HALF, HALF), rng.uniform(-np.pi, np.pi)
        _, dy, dpsi = swimmer.swimmer_rhs([0.0, y, psi], SPEED, U_MAX, HALF)
        dh_dy = U_MAX / (SPEED * HALF**2) * y
        dh_dpsi = np.sin(psi)
        assert dh_dy * dy + dh_dpsi * dpsi == pytest.approx(0, abs=1e-12)


def test_small_swinging_is_a_harmonic_oscillator() -> None:
    # 線形化: dy/dt = −Uψ, dψ/dt = (u_max/h²) y
    omega = swimmer.swinging_frequency(SPEED, U_MAX, HALF)
    assert omega**2 == pytest.approx(SPEED * U_MAX / HALF**2)


def test_msd_is_ballistic_first_and_diffusive_later() -> None:
    d, d_r, speed = 1.2e-13, 0.0134, 20e-6
    short = 0.1
    assert swimmer.abp_msd(short, speed, d, d_r) == pytest.approx(
        4 * d * short + speed**2 * short**2, rel=1e-3
    )
    long = 1e5
    effective = 4 * d + 2 * speed**2 / d_r
    assert swimmer.abp_msd(long, speed, d, d_r) == pytest.approx(effective * long, rel=1e-2)
