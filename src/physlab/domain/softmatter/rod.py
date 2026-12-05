"""低レイノルズ数の流体中の棒状粒子: 拡散係数と、流れの中の回転（Jeffery）。

単位は SI。教科書: docs/textbook/tex/chapters/03-soft-matter/
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

BOLTZMANN = 1.380649e-23  # J/K


@dataclass(frozen=True)
class Rod:
    """短い円柱形の粒子。拡散係数は Tirado らの端の効果の補正（p = 2〜20 が想定範囲）。"""

    length: float = 6e-6
    diameter: float = 2e-6
    temperature: float = 298.0
    viscosity: float = 1.0e-3

    def __post_init__(self) -> None:
        if self.diameter <= 0 or self.length < self.diameter:
            raise ValueError("長さは直径以上、直径は正でなければならない")

    @property
    def aspect_ratio(self) -> float:
        return self.length / self.diameter

    @property
    def thermal_energy(self) -> float:
        return BOLTZMANN * self.temperature

    @property
    def diffusion_parallel(self) -> float:
        """軸方向の並進拡散係数 [m²/s]。"""
        p = self.aspect_ratio
        end = -0.207 + 0.980 / p - 0.133 / p**2
        return self.thermal_energy / (2 * np.pi * self.viscosity * self.length) * (np.log(p) + end)

    @property
    def diffusion_perpendicular(self) -> float:
        """軸に垂直な方向の並進拡散係数 [m²/s]。"""
        p = self.aspect_ratio
        end = 0.839 + 0.185 / p + 0.233 / p**2
        return self.thermal_energy / (4 * np.pi * self.viscosity * self.length) * (np.log(p) + end)

    @property
    def diffusion_rotational(self) -> float:
        """回転拡散係数 [rad²/s]。"""
        p = self.aspect_ratio
        end = -0.662 + 0.917 / p - 0.050 / p**2
        return (
            3 * self.thermal_energy / (np.pi * self.viscosity * self.length**3) * (np.log(p) + end)
        )

    @property
    def bretherton(self) -> float:
        """Bretherton の係数 β = (r²−1)/(r²+1)。縦横比 r には円柱の L/d をそのまま使う（近似）。"""
        r2 = self.aspect_ratio**2
        return (r2 - 1) / (r2 + 1)


def jeffery_rate(
    theta: ArrayLike,
    du_dx: ArrayLike,
    du_dy: ArrayLike,
    dv_dx: ArrayLike,
    dv_dy: ArrayLike,
    beta: float,
) -> NDArray[np.float64]:
    """2 次元の流れの中の細長い粒子の角速度 dθ/dt（Jeffery の式）。

    回転（渦度の半分）に、ひずみの寄与 β(−e_xx sin 2θ + e_xy cos 2θ) を加える。
    """
    theta = np.asarray(theta, dtype=float)
    rotation = 0.5 * (np.asarray(dv_dx, dtype=float) - np.asarray(du_dy, dtype=float))
    e_xx = 0.5 * (np.asarray(du_dx, dtype=float) - np.asarray(dv_dy, dtype=float))
    e_xy = 0.5 * (np.asarray(du_dy, dtype=float) + np.asarray(dv_dx, dtype=float))
    return rotation + beta * (-e_xx * np.sin(2 * theta) + e_xy * np.cos(2 * theta))


def jeffery_period(shear_rate: float, aspect_ratio: float) -> float:
    """単純ずり流れの中の Jeffery 軌道の周期 2π(r + 1/r)/γ̇。"""
    return 2 * np.pi * (aspect_ratio + 1 / aspect_ratio) / shear_rate


def jeffery_angle_in_shear(t: ArrayLike, shear_rate: float, aspect_ratio: float) -> NDArray:
    """u = (γ̇ y, 0) の中で θ(0)=0 から始めた向き（連続な角度）の解析解。

    tan θ = −tan(r τ)/r、τ = γ̇ t/(r²+1)。
    """
    r = aspect_ratio
    phase = r * shear_rate * np.asarray(t, dtype=float) / (r**2 + 1)
    wrapped = np.arctan2(np.sin(phase) / r, np.cos(phase))
    return -np.unwrap(np.atleast_1d(wrapped))
