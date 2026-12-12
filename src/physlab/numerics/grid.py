"""等間隔の 2 次元格子の上の値の補間。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class Grid:
    """点 (j, i) の座標が (x0 + i h, y0 + j h) の格子。配列の形は (ny, nx)。"""

    x0: float
    y0: float
    h: float
    nx: int
    ny: int

    def points(self) -> NDArray[np.float64]:
        """格子点の座標、形 (ny, nx, 2)。"""
        x = self.x0 + self.h * np.arange(self.nx)
        y = self.y0 + self.h * np.arange(self.ny)
        return np.stack(np.meshgrid(x, y), axis=-1)

    def interpolate(self, fields: NDArray, points: ArrayLike) -> NDArray[np.float64]:
        """双一次補間。``fields`` は (ny, nx) か (k, ny, nx)。格子の外は端の値で延長する。

        戻り値は ``points`` が (..., 2) のとき (...) か (k, ...)。
        """
        points = np.asarray(points, dtype=float)
        gx = np.minimum(np.maximum((points[..., 0] - self.x0) / self.h, 0.0), self.nx - 1)
        gy = np.minimum(np.maximum((points[..., 1] - self.y0) / self.h, 0.0), self.ny - 1)
        i = np.minimum(gx.astype(np.intp), self.nx - 2)
        j = np.minimum(gy.astype(np.intp), self.ny - 2)
        ax = gx - i
        ay = gy - j
        # 粒子の計算で一番よく呼ばれる所なので、1 次元の添字と take で取り出す
        flat = fields.reshape(*fields.shape[:-2], -1)
        corner = j * self.nx + i
        low = flat.take(corner, axis=-1) * (1 - ax) + flat.take(corner + 1, axis=-1) * ax
        high = (
            flat.take(corner + self.nx, axis=-1) * (1 - ax)
            + flat.take(corner + self.nx + 1, axis=-1) * ax
        )
        return low * (1 - ay) + high * ay
