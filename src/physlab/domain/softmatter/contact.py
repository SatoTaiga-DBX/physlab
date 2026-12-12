"""排除体積のモデル: 重なりに比例する斥力。

棒は「軸の線分から半径 d/2 以内」の形（両端が丸い円柱）とする。
- 棒どうし: 2 本の軸の線分の最短距離が d 未満なら、最短点どうしに 1 組の力が働く。
- 棒と壁: 軸上に並べた点（小球の中心）が壁から d/2 以内なら、その点に力が働く。
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from physlab.domain.softmatter.rod import Rod


def bead_offsets(rod: Rod, spacing_over_diameter: float = 0.5) -> NDArray[np.float64]:
    """壁との接触に使う軸上の点の位置。両端の点の小球は棒の端にちょうど接する。"""
    half = (rod.length - rod.diameter) / 2
    count = int(np.ceil(2 * half / (spacing_over_diameter * rod.diameter))) + 1
    return np.linspace(-half, half, count) if count > 1 else np.zeros(1)


def repulsion(overlap: ArrayLike, stiffness: float) -> NDArray[np.float64]:
    """重なりの深さに比例する斥力の大きさ（重ならなければ 0）。"""
    return stiffness * np.maximum(np.asarray(overlap, dtype=float), 0.0)


def closest_points_on_segments(
    center_a: ArrayLike,
    axis_a: ArrayLike,
    center_b: ArrayLike,
    axis_b: ArrayLike,
    half_length: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """長さ 2h の 2 本の線分の最短点を、中心からの符号付き距離 (s, t) で返す。

    ``axis`` は単位ベクトル。入力は (..., 2)。
    """
    offset = np.asarray(center_a, dtype=float) - np.asarray(center_b, dtype=float)
    axis_a = np.asarray(axis_a, dtype=float)
    axis_b = np.asarray(axis_b, dtype=float)
    cosine = (axis_a * axis_b).sum(axis=-1)
    along_a = (axis_a * offset).sum(axis=-1)
    along_b = (axis_b * offset).sum(axis=-1)
    determinant = 1 - cosine**2
    parallel = determinant < 1e-10
    s = np.where(parallel, 0.0, (cosine * along_b - along_a) / np.where(parallel, 1.0, determinant))
    s = np.clip(s, -half_length, half_length)
    t = cosine * s + along_b  # P(s) に一番近い B 上の点
    clipped = np.clip(t, -half_length, half_length)
    s = np.where(t != clipped, np.clip(cosine * clipped - along_a, -half_length, half_length), s)
    return s, clipped
