"""1 粒子の理論と数値の突き合わせ: Jeffery 軌道、流れの中の泳ぎ、平均 2 乗変位。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from physlab.application.softmatter import rods
from physlab.domain.softmatter import icep, swimmer
from physlab.domain.softmatter.rod import (
    Rod,
    jeffery_angle_in_shear,
    jeffery_period,
    jeffery_rate,
)
from physlab.numerics.integrators import integrate


@dataclass(frozen=True)
class JefferyResult:
    aspect: float
    shear_rate: float
    t: NDArray[np.float64]
    theta: NDArray[np.float64]
    theta_exact: NDArray[np.float64]
    period_measured: float
    period_theory: float


def jeffery_orbit(
    aspect: float = 3.0, shear_rate: float = 1.5, periods: float = 2.0, dt: float = 0.005
) -> JefferyResult:
    """単純ずり流れ u = (γ̇ y, 0) の中の向きを RK4 で追い、周期を測る。"""
    beta = (aspect**2 - 1) / (aspect**2 + 1)
    period = jeffery_period(shear_rate, aspect)
    t = np.arange(0.0, periods * period + dt, dt)

    def f(_t, state):
        return np.atleast_1d(jeffery_rate(state[0], 0.0, shear_rate, 0.0, 0.0, beta))

    theta = integrate(f, [0.0], t, method="rk4")[:, 0]
    # 向きは一方向に回る（θ が減る）。1 周 (−2π) に達する時刻を線形補間する
    measured = float(np.interp(2 * np.pi, -theta, t))
    exact = jeffery_angle_in_shear(t, shear_rate, aspect)
    return JefferyResult(aspect, shear_rate, t, theta, exact, measured, period)


@dataclass(frozen=True)
class PoiseuilleOrbit:
    label: str
    t: NDArray[np.float64]
    x: NDArray[np.float64]
    y: NDArray[np.float64]
    psi: NDArray[np.float64]
    hamiltonian: NDArray[np.float64]


@dataclass(frozen=True)
class PoiseuilleResult:
    speed: float
    u_max: float
    half_width: float
    orbits: list[PoiseuilleOrbit]
    max_drift: float  # H の変化の最大


def poiseuille_orbits(
    speed: float = 5e-6,
    u_max: float = 30e-6,
    half_width: float = 20e-6,
    duration: float = 40.0,
    dt: float = 0.01,
) -> PoiseuilleResult:
    """雑音のない球の泳ぎを追う。u_max/U > 4 なので、スイングとタンブリングの両方がある。"""
    # (ラベル, y0/h, ψ0)。H = (u_max/2U)(y/h)² + 1 − cos ψ
    starts = [
        ("スイング（小振幅）", 0.2, 0.0),
        ("スイング（大振幅）", 0.0, 2.4),
        ("タンブリング（上側）", 0.9, 0.0),
        ("タンブリング（下側）", -0.9, 0.0),
    ]
    t = np.arange(0.0, duration + dt, dt)
    orbits = []
    drift = 0.0
    for label, y0, psi0 in starts:
        state0 = [0.0, y0 * half_width, psi0]
        path = integrate(
            lambda _t, s: swimmer.swimmer_rhs(s, speed, u_max, half_width), state0, t, "rk4"
        )
        h = swimmer.hamiltonian(path[:, 1], path[:, 2], speed, u_max, half_width)
        drift = max(drift, float(np.abs(h - h[0]).max()))
        orbits.append(PoiseuilleOrbit(label, t, path[:, 0], path[:, 1], path[:, 2], h))
    return PoiseuilleResult(speed, u_max, half_width, orbits, drift)


@dataclass(frozen=True)
class MsdResult:
    t: NDArray[np.float64]
    msd: NDArray[np.float64]
    theory: NDArray[np.float64]
    speed: float
    rotational: float


def msd_experiment(
    speed: float = 20e-6,
    rod: Rod | None = None,
    n_particles: int = 4000,
    duration: float = 300.0,
    dt: float = 0.5,
    swim_angle: float = np.pi / 2,
    seed: int = 0,
) -> MsdResult:
    """壁も流れもない自由空間に多数の粒子を放し、平均 2 乗変位を理論式と比べる。

    多粒子の時間発展と同じ ``rods.step`` を使う。
    """
    rod = Rod() if rod is None else rod
    params = rods.SimParams(
        rod=rod, swim_speed=speed, swim_angle=swim_angle, dt=dt, interactions=False
    )
    rng = np.random.default_rng(seed)
    position = np.zeros((n_particles, 2))
    angle = rng.uniform(-np.pi, np.pi, n_particles)
    n_steps = int(round(duration / dt))
    t = dt * np.arange(n_steps + 1)
    msd = np.zeros(n_steps + 1)
    for k in range(n_steps):
        position, angle, _ = rods.step(position, angle, k * dt, params, None, rng)
        msd[k + 1] = float((position**2).sum(axis=1).mean())
    translational = (rod.diffusion_parallel + rod.diffusion_perpendicular) / 2
    theory = swimmer.abp_msd(t, speed, translational, rod.diffusion_rotational)
    return MsdResult(t, msd, theory, speed, rod.diffusion_rotational)


@dataclass(frozen=True)
class IcepCurves:
    field_v_per_cm: NDArray[np.float64]
    speed_theory: NDArray[np.float64]  # 理論式 (δ=0)
    speed_scaled: NDArray[np.float64]  # 実測の係数をかけた値
    radius: float
    frequency_ratio: NDArray[np.float64]
    frequency_factor: NDArray[np.float64]


def icep_curves(radius: float = 2.85e-6) -> IcepCurves:
    """ヤヌス球の速さの目安（半径の既定は Gangwal らの 5.7 µm の粒子）。"""
    field = np.linspace(0.0, 400.0, 81)  # V/cm
    theory = icep.sphere_speed(radius, field * 100.0)
    scaled = icep.sphere_speed(radius, field * 100.0, efficiency=icep.MEASURED_EFFICIENCY)
    ratio = np.logspace(-2, 2, 100)
    return IcepCurves(field, theory, scaled, radius, ratio, icep.frequency_factor(ratio, 1.0))
