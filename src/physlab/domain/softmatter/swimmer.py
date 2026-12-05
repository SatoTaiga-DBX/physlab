"""自己推進する粒子の解析的な性質: ポアズイユ流の中の球形の泳ぎと、ブラウン運動の平均 2 乗変位。

ポアズイユ流の泳ぎは Zöttl & Stark, PRL 108, 218104 (2012)。ψ は**上流向きから**測り、
向きの単位ベクトルは (−cos ψ, −sin ψ)、流れは +x 向き。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


def poiseuille_velocity(y: ArrayLike, u_max: float, half_width: float) -> NDArray[np.float64]:
    """幅 2h の流路の放物線形の流速。"""
    y = np.asarray(y, dtype=float)
    return u_max * (1 - (y / half_width) ** 2)


def swimmer_rhs(state: ArrayLike, speed: float, u_max: float, half_width: float) -> NDArray:
    """状態 (x, y, ψ) の時間微分（雑音なし、球 β=0）。"""
    _, y, psi = np.asarray(state, dtype=float)
    return np.array(
        [
            poiseuille_velocity(y, u_max, half_width) - speed * np.cos(psi),
            -speed * np.sin(psi),
            u_max / half_width**2 * y,
        ]
    )


def hamiltonian(
    y: ArrayLike, psi: ArrayLike, speed: float, u_max: float, half_width: float
) -> NDArray[np.float64]:
    """保存量 H = (u_max/2U)(y/h)² + 1 − cos ψ。H<2 でスイング、H>2 でタンブリング。"""
    y = np.asarray(y, dtype=float)
    return u_max / (2 * speed) * (y / half_width) ** 2 + 1 - np.cos(np.asarray(psi, dtype=float))


def swinging_frequency(speed: float, u_max: float, half_width: float) -> float:
    """振幅が小さいスイングの角振動数 √(u_max U)/h。"""
    return float(np.sqrt(u_max * speed) / half_width)


def abp_msd(
    t: ArrayLike, speed: float, translational: float, rotational: float
) -> NDArray[np.float64]:
    """2 次元の自己推進＋ブラウン運動の平均 2 乗変位。

    4Dt + 2U²τ²(t/τ − 1 + e^{−t/τ})、τ = 1/D_r。
    """
    t = np.asarray(t, dtype=float)
    tau = 1.0 / rotational
    return 4 * translational * t + 2 * speed**2 * tau**2 * (t / tau - 1 + np.exp(-t / tau))
