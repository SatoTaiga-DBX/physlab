"""流路の形から、粒子が感じる「壁までの距離」と「流れ」の場を作る。

設計書: docs/design/007-janus-rods-channels.md
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import ndimage

from physlab.domain.softmatter.channel import UM, ChannelShape
from physlab.numerics.grid import Grid
from physlab.numerics.stokes import Opening, StokesSolution, solve_stokes

FLOW_SPACING = 1.25 * UM
WALL_SPACING = 0.25 * UM


@dataclass(frozen=True)
class WallField:
    """壁までの符号付き距離（流路の中が正）と、内向きの単位法線。"""

    grid: Grid
    distance: NDArray[np.float64]  # (ny, nx)
    normal: NDArray[np.float64]  # (2, ny, nx)

    def distance_at(self, points: ArrayLike) -> NDArray[np.float64]:
        return self.grid.interpolate(self.distance, points)

    def sample(self, points: ArrayLike) -> tuple[NDArray, NDArray]:
        """距離 (...) と法線 (..., 2)。"""
        normal = np.moveaxis(self.grid.interpolate(self.normal, points), 0, -1)
        return self.distance_at(points), normal


@dataclass(frozen=True)
class FlowField:
    """セル中心の流速と速度勾配。固体セルには、壁の上で 0 になるように折り返した値を入れてある。"""

    grid: Grid
    velocity: NDArray[np.float64]  # (2, ny, nx)
    gradient: NDArray[np.float64]  # (4, ny, nx): du/dx, du/dy, dv/dx, dv/dy
    fluid: NDArray[np.bool_]

    def velocity_at(self, points: ArrayLike) -> NDArray[np.float64]:
        return np.moveaxis(self.grid.interpolate(self.velocity, points), 0, -1)

    def gradient_at(self, points: ArrayLike) -> NDArray[np.float64]:
        """(4, ...)。"""
        return self.grid.interpolate(self.gradient, points)


@dataclass(frozen=True)
class Environment:
    shape: ChannelShape
    wall: WallField
    flow: FlowField
    mean_flow: float
    flux_share: dict[str, float]  # 出口ごとの流量の割合
    solution: StokesSolution


def build_wall_field(shape: ChannelShape, spacing: float = WALL_SPACING) -> WallField:
    x0, x1, y0, y1 = shape.box
    pad = shape.width  # 開口部の近くの距離が正しくなるように、箱の外まで含めて計算する
    nx = int(round((x1 - x0 + 2 * pad) / spacing)) + 1
    ny = int(round((y1 - y0 + 2 * pad) / spacing)) + 1
    grid = Grid(x0 - pad, y0 - pad, spacing, nx, ny)
    # W/2 −（中心線までの距離）は、直線や曲がりでは壁までの距離そのもの。
    # 分岐の内側の角の近くだけは本当の距離より小さく出るので、距離変換の値で補う
    # （距離変換は画素の中心どうしの距離なので、誤差を見込んで 1 画素ぶん小さくして使う）
    from_centreline = shape.width / 2 - shape.distance_to_centerline(grid.points())
    inside = from_centreline >= 0
    transform = ndimage.distance_transform_edt(inside) * spacing - spacing
    distance = np.where(inside, np.maximum(from_centreline, transform), from_centreline)
    dy, dx = np.gradient(ndimage.gaussian_filter(distance, 1.0), spacing)
    length = np.maximum(np.hypot(dx, dy), 1e-12)
    return WallField(grid, distance, np.stack([dx / length, dy / length]))


def solve_flow(
    shape: ChannelShape,
    mean_flow: float,
    *,
    spacing: float = FLOW_SPACING,
    right_share: float | None = None,
) -> tuple[StokesSolution, Grid]:
    """入口に放物線の流速を与え、出口の圧力を 0 としてストークス方程式を解く。

    ``right_share`` を指定すると（出口が左右の 2 つの形だけ）、右の出口の流量の割合が
    その値になるように出口の圧力差を付ける。
    """
    x0, x1, y0, y1 = shape.box
    nx = int(round((x1 - x0) / spacing))
    ny = int(round((y1 - y0) / spacing))
    centers = Grid(x0 + spacing / 2, y0 + spacing / 2, spacing, nx, ny)
    fluid = shape.contains(centers.points())
    inflow = _inlet_profile(fluid, shape, mean_flow, spacing)

    openings = {shape.inlet: Opening("velocity", inflow)}
    openings.update({edge: Opening("pressure", 0.0) for edge in shape.outlets})
    solution = solve_stokes(fluid, spacing, openings)
    if right_share is None:
        return solution, centers

    if set(shape.outlets) != {"left", "right"}:
        raise ValueError("流量の割合は、左右の出口を持つ形でだけ指定できる")
    # 出口の圧力差だけで流れる解を重ね合わせる（ストークス方程式は線形）
    bias = solve_stokes(
        fluid,
        spacing,
        {
            shape.inlet: Opening("velocity", 0.0),
            "left": Opening("pressure", 0.0),
            "right": Opening("pressure", 1.0),
        },
    )
    total = -solution.flux(shape.inlet)
    factor = (right_share * total - solution.flux("right")) / bias.flux("right")
    combined = StokesSolution(
        u=solution.u + factor * bias.u,
        v=solution.v + factor * bias.v,
        p=solution.p + factor * bias.p,
        fluid=fluid,
        h=spacing,
    )
    return combined, centers


def _inlet_profile(fluid, shape, mean_flow, spacing) -> NDArray[np.float64]:
    """入口の辺に沿ったセルごとの内向き速度（放物線、平均が ``mean_flow``）。"""
    cells = {
        "left": fluid[:, 0],
        "right": fluid[:, -1],
        "bottom": fluid[0, :],
        "top": fluid[-1, :],
    }[shape.inlet]
    index = np.nonzero(cells)[0]
    position = (index - index.mean()) * spacing
    half = index.size * spacing / 2
    profile = 1 - (position / half) ** 2
    values = np.zeros(cells.size)
    values[index] = mean_flow * profile / profile.mean()
    return values


def build_flow_field(solution: StokesSolution, centers: Grid) -> FlowField:
    fluid = solution.fluid
    u = 0.5 * (solution.u[:, :-1] + solution.u[:, 1:])
    v = 0.5 * (solution.v[:-1, :] + solution.v[1:, :])
    u = _extend(np.where(fluid, u, 0.0), fluid, -1.0)
    v = _extend(np.where(fluid, v, 0.0), fluid, -1.0)
    gradients = []
    for component in (u, v):
        d_dy, d_dx = np.gradient(component, centers.h)
        gradients += [_extend(np.where(fluid, d, 0.0), fluid, 1.0) for d in (d_dx, d_dy)]
    return FlowField(centers, np.stack([u, v]), np.stack(gradients), fluid)


def _extend(values: NDArray, fluid: NDArray, sign: float) -> NDArray:
    """流体に隣り合う固体セルに、隣の流体セルの平均（``sign`` 倍）を入れる。"""
    kernel = np.array([[0.5, 1.0, 0.5], [1.0, 0.0, 1.0], [0.5, 1.0, 0.5]])
    total = ndimage.convolve(np.where(fluid, values, 0.0), kernel, mode="constant")
    weight = ndimage.convolve(fluid.astype(float), kernel, mode="constant")
    ghost = sign * total / np.maximum(weight, 1e-12)
    return np.where(fluid, values, np.where(weight > 0, ghost, 0.0))


def build_environment(
    shape: ChannelShape,
    mean_flow: float,
    *,
    flow_spacing: float = FLOW_SPACING,
    wall_spacing: float = WALL_SPACING,
    right_share: float | None = None,
) -> Environment:
    solution, centers = solve_flow(shape, mean_flow, spacing=flow_spacing, right_share=right_share)
    fluxes = {edge: solution.flux(edge) for edge in shape.outlets}
    total = sum(fluxes.values())
    share = {edge: (q / total if total else 0.0) for edge, q in fluxes.items()}
    return Environment(
        shape=shape,
        wall=build_wall_field(shape, wall_spacing),
        flow=build_flow_field(solution, centers),
        mean_flow=mean_flow,
        flux_share=share,
        solution=solution,
    )
