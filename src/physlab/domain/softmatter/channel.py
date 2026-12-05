"""流路の形: 中心線（折れ線）と幅で定義する。単位は m。

流路の中 = いずれかの中心線から幅の半分以内。中心線を箱の外まで伸ばすと、そこが開口部になる。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

UM = 1e-6
WIDTH = 40 * UM


@dataclass(frozen=True)
class ChannelShape:
    """``box`` は (x_min, x_max, y_min, y_max)。``inlet`` / ``outlets`` は開口する辺の名前。"""

    name: str
    width: float
    centerlines: tuple[NDArray[np.float64], ...]
    box: tuple[float, float, float, float]
    inlet: str
    outlets: tuple[str, ...]

    def distance_to_centerline(self, points: ArrayLike) -> NDArray[np.float64]:
        """各点から一番近い中心線までの距離。``points`` は (..., 2)。"""
        points = np.asarray(points, dtype=float)
        flat = points.reshape(-1, 2)
        best = np.full(flat.shape[0], np.inf)
        for line in self.centerlines:
            for start, end in zip(line[:-1], line[1:], strict=True):
                segment = end - start
                along = np.clip((flat - start) @ segment / (segment @ segment), 0.0, 1.0)
                gap = flat - start - along[:, None] * segment
                np.minimum(best, np.hypot(gap[:, 0], gap[:, 1]), out=best)
        return best.reshape(points.shape[:-1])

    def contains(self, points: ArrayLike) -> NDArray[np.bool_]:
        return self.distance_to_centerline(points) <= self.width / 2


def _line(*points_um: tuple[float, float]) -> NDArray[np.float64]:
    return np.array(points_um, dtype=float) * UM


def _arc(center_um: tuple[float, float], radius_um: float, start: float, stop: float, n: int = 40):
    angle = np.linspace(start, stop, n)
    cx, cy = center_um
    return np.column_stack([cx + radius_um * np.cos(angle), cy + radius_um * np.sin(angle)]) * UM


def straight() -> ChannelShape:
    """まっすぐな流路（検証と比較の基準）。"""
    return ChannelShape(
        name="straight",
        width=WIDTH,
        centerlines=(_line((-40, 0), (280, 0)),),
        box=(0.0, 240 * UM, -30 * UM, 30 * UM),
        inlet="left",
        outlets=("right",),
    )


def serpentine() -> ChannelShape:
    """S 字: 右向き → 半円で折り返し → 左向き → 半円で折り返し → 右向き。曲げ半径 35 µm。"""
    path = np.vstack(
        [
            _line((-40, 0)),
            _arc((120, 35), 35, -np.pi / 2, np.pi / 2),
            _arc((60, 105), 35, -np.pi / 2, -3 * np.pi / 2),
            _line((220, 140)),
        ]
    )
    return ChannelShape(
        name="s",
        width=WIDTH,
        centerlines=(path,),
        box=(0.0, 180 * UM, -30 * UM, 170 * UM),
        inlet="left",
        outlets=("right",),
    )


def t_junction() -> ChannelShape:
    """T 字: 下の幹から入り、左右の横棒へ分かれる。"""
    return ChannelShape(
        name="t",
        width=WIDTH,
        centerlines=(_line((0, -150), (0, 0)), _line((-150, 0), (150, 0))),
        box=(-110 * UM, 110 * UM, -110 * UM, 30 * UM),
        inlet="bottom",
        outlets=("left", "right"),
    )


SHAPES: dict[str, Callable[[], ChannelShape]] = {
    "straight": straight,
    "s": serpentine,
    "t": t_junction,
}
