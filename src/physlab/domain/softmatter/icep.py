"""誘起電荷電気泳動（ICEP）: 交流電場中のヤヌス粒子が泳ぐ速さの目安。

球の式は Gangwal ら, PRL 100, 058302 (2008) の式 (1)。棒の式ではないことに注意。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

VACUUM_PERMITTIVITY = 8.8541878128e-12  # F/m
WATER_PERMITTIVITY = 78.5 * VACUUM_PERMITTIVITY
# Gangwal らの実測（0.1 mM NaCl）に合う、理論式 (δ=0) に掛ける係数
MEASURED_EFFICIENCY = 0.09


def sphere_speed(
    radius: float,
    field: ArrayLike,
    *,
    viscosity: float = 1.0e-3,
    permittivity: float = WATER_PERMITTIVITY,
    delta: float = 0.0,
    efficiency: float = 1.0,
) -> NDArray[np.float64]:
    """ヤヌス球の速さ U = (9/64) ε R E₀² / (η(1+δ))（× 実測の係数）。電場は [V/m]。"""
    e = np.asarray(field, dtype=float)
    return efficiency * 9 / 64 * permittivity * radius * e**2 / (viscosity * (1 + delta))


def frequency_factor(frequency: ArrayLike, corner_frequency: float) -> NDArray[np.float64]:
    """二重層の帯電が追いつかないことによる低下 1/(1+(f/f_c)²)。f_c = 1/(2πτ)。"""
    ratio = np.asarray(frequency, dtype=float) / corner_frequency
    return 1.0 / (1.0 + ratio**2)
