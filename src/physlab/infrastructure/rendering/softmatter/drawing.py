"""流路と棒の描き方（動画と図で共通）。単位は表示用に µm。

棒は金属の部分（濃い色）と誘電体の部分（薄い色）に塗り分ける。粒子は誘電体の側へ泳ぐ。
"""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection

from physlab.application.softmatter.environment import Environment
from physlab.domain.softmatter.channel import UM
from physlab.domain.softmatter.rod import Rod

METAL = "#6b3d00"
DIELECTRIC = "#ff9f1c"
PASSIVE = "#555555"
WALL = "#c9c9c9"


def draw_channel(
    ax: Axes, environment: Environment, *, speed: bool = True, streamlines: bool = False
):
    """壁を灰色、流路の中を流速の濃淡で描く。戻り値は流速の画像（凡例用）。"""
    wall = environment.wall
    x0, x1, y0, y1 = (v / UM for v in environment.shape.box)
    xs = (wall.grid.x0 + wall.grid.h * np.arange(wall.grid.nx)) / UM
    ys = (wall.grid.y0 + wall.grid.h * np.arange(wall.grid.ny)) / UM
    inside = wall.distance > 0
    ax.set_facecolor("white")

    image = None
    flow = environment.flow
    fx = (flow.grid.x0 + flow.grid.h * np.arange(flow.grid.nx)) / UM
    fy = (flow.grid.y0 + flow.grid.h * np.arange(flow.grid.ny)) / UM
    magnitude = np.hypot(*flow.velocity) / UM
    if speed:
        half = flow.grid.h / 2 / UM
        image = ax.imshow(
            np.where(flow.fluid, magnitude, np.nan),
            origin="lower",
            extent=(fx[0] - half, fx[-1] + half, fy[0] - half, fy[-1] + half),
            cmap="Blues",
            vmin=0,
            vmax=1.9 * environment.mean_flow / UM if environment.mean_flow else 1,
            interpolation="bilinear",
            zorder=0,
        )
    # 壁は距離の符号で描くので、輪郭がなめらかになる
    ax.contourf(
        xs[::2],
        ys[::2],
        inside[::2, ::2].astype(float),
        levels=[-0.5, 0.5],
        colors=[WALL],
        zorder=1,
    )
    ax.contour(
        xs[::2],
        ys[::2],
        wall.distance[::2, ::2],
        levels=[0.0],
        colors="0.3",
        linewidths=0.8,
        zorder=2,
    )
    if streamlines:
        u = np.where(flow.fluid, flow.velocity[0], np.nan)
        v = np.where(flow.fluid, flow.velocity[1], np.nan)
        ax.streamplot(fx, fy, u, v, color="0.15", linewidth=0.6, density=0.9, arrowsize=0.7)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_aspect("equal")
    ax.grid(False)
    return image


def rod_polygons(
    position: np.ndarray, angle: np.ndarray, rod: Rod, swim_angle: float
) -> tuple[np.ndarray, np.ndarray]:
    """(金属の多角形, 誘電体の多角形)。それぞれ (N, 4, 2)、単位は µm。

    金属と誘電体の境は、泳ぐ向きに垂直な面。側面に付けた棒は長軸に沿って、端に付けた棒は
    長軸の中央で分かれる。
    """
    length, width = rod.length / UM, rod.diameter / UM
    axis = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    across = np.stack([-np.sin(angle), np.cos(angle)], axis=1)
    centre = position / UM
    lateral = abs(np.sin(swim_angle)) > abs(np.cos(swim_angle))

    def quad(along_lo, along_hi, side_lo, side_hi):
        corners = [
            (along_lo, side_lo),
            (along_hi, side_lo),
            (along_hi, side_hi),
            (along_lo, side_hi),
        ]
        return np.stack([centre + a * axis + b * across for a, b in corners], axis=1)

    if lateral:
        front = np.sign(np.sin(swim_angle))
        dielectric = quad(-length / 2, length / 2, 0.0, front * width / 2)
        metal = quad(-length / 2, length / 2, -front * width / 2, 0.0)
    else:
        front = np.sign(np.cos(swim_angle))
        dielectric = quad(0.0, front * length / 2, -width / 2, width / 2)
        metal = quad(-front * length / 2, 0.0, -width / 2, width / 2)
    return metal, dielectric


def add_rods(ax: Axes, passive: bool = False) -> tuple[PolyCollection, PolyCollection]:
    """空の多角形の集まりを 2 つ（金属・誘電体）作って軸に足す。"""
    colors = (PASSIVE, PASSIVE) if passive else (METAL, DIELECTRIC)
    collections = tuple(
        PolyCollection([], facecolors=color, edgecolors="none", zorder=4) for color in colors
    )
    for collection in collections:
        ax.add_collection(collection)
    return collections


def update_rods(collections, position, angle, rod: Rod, swim_angle: float) -> None:
    metal, dielectric = rod_polygons(position, angle, rod, swim_angle)
    collections[0].set_verts(metal)
    collections[1].set_verts(dielectric)
