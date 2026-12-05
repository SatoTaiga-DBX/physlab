"""定常ストークス方程式 −∇²u + ∇p = 0, ∇·u = 0 を、任意の形の領域で解く（千鳥格子の差分）。

領域は正方形のセルのうち流体のもの（``fluid[j, i]``）。流体と固体の境の面はすべりなしの壁。
粘度は 1 とする（流速は、圧力の単位を合わせれば粘度に依存しない）。

配置: u は縦の面 (ny, nx+1)、v は横の面 (ny+1, nx)、p はセル中心 (ny, nx)。
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.sparse.linalg import spsolve

EDGES = ("left", "right", "bottom", "top")


@dataclass(frozen=True)
class Opening:
    """箱の辺の開口部。流体セルがその辺に接する所が開く。

    ``kind="velocity"``: 内向きの法線速度を与える（``value`` は辺に沿ったセルごとの値）。
    ``kind="pressure"``: 圧力を与える（``value`` は定数）。
    """

    kind: str
    value: float | NDArray[np.float64]


@dataclass(frozen=True)
class StokesSolution:
    u: NDArray[np.float64]  # (ny, nx+1)
    v: NDArray[np.float64]  # (ny+1, nx)
    p: NDArray[np.float64]  # (ny, nx)
    fluid: NDArray[np.bool_]
    h: float

    def divergence(self) -> NDArray[np.float64]:
        """流体セルごとの発散（固体セルは 0）。"""
        div = (self.u[:, 1:] - self.u[:, :-1] + self.v[1:, :] - self.v[:-1, :]) / self.h
        return np.where(self.fluid, div, 0.0)

    def flux(self, edge: str) -> float:
        """辺を通る流量（外向きを正）。"""
        normal = {
            "left": -self.u[:, 0],
            "right": self.u[:, -1],
            "bottom": -self.v[0, :],
            "top": self.v[-1, :],
        }[edge]
        return float(normal.sum() * self.h)


def _transpose(fluid, openings):
    """v の方程式を u の方程式の形で組むための、x と y の入れ替え。"""
    swap = {"left": "bottom", "bottom": "left", "right": "top", "top": "right"}
    return fluid.T, {swap[k]: v for k, v in openings.items()}


def solve_stokes(
    fluid: NDArray[np.bool_], h: float, openings: Mapping[str, Opening]
) -> StokesSolution:
    """疎行列を組んで直接法で解く。圧力指定の開口部が 1 つ以上必要。"""
    fluid = np.asarray(fluid, dtype=bool)
    if not any(o.kind == "pressure" for o in openings.values()):
        raise ValueError("圧力を指定する開口部が必要（圧力の基準が決まらない）")
    unknown_edges = set(openings) - set(EDGES)
    if unknown_edges:
        raise ValueError(f"未知の辺: {sorted(unknown_edges)}")

    ny, nx = fluid.shape
    p_index = np.full((ny, nx), -1)
    p_index[fluid] = np.arange(int(fluid.sum()))
    n_p = int(fluid.sum())

    f_t, o_t = _transpose(fluid, openings)
    u_layout = _layout(fluid, openings)
    v_layout = _layout(f_t, o_t)
    n_u, n_v = u_layout.count, v_layout.count
    size = n_u + n_v + n_p

    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    rhs = np.zeros(size)

    def add(row: int, col: int, value: float) -> None:
        rows.append(row)
        cols.append(col)
        data.append(value)

    _momentum(add, rhs, u_layout, fluid, openings, h, 0, n_u + n_v, p_index)
    _momentum(add, rhs, v_layout, f_t, o_t, h, n_u, n_u + n_v, p_index.T)

    # 連続の式: 流体セルごとに (流出 − 流入) = 0
    for j, i in zip(*np.nonzero(fluid), strict=True):
        row = n_u + n_v + p_index[j, i]
        faces = (
            (u_layout, (j, i + 1), 0, 1.0),
            (u_layout, (j, i), 0, -1.0),
            (v_layout, (i, j + 1), n_u, 1.0),
            (v_layout, (i, j), n_u, -1.0),
        )
        for layout, key, offset, sign in faces:
            k = layout.index[key]
            if k >= 0:
                add(row, offset + k, sign / h)
            else:
                rhs[row] -= sign / h * layout.known[key]

    matrix = sparse.csc_matrix((data, (rows, cols)), shape=(size, size))
    solution = spsolve(matrix, rhs)

    u = _unpack(u_layout, solution[:n_u])
    v = _unpack(v_layout, solution[n_u : n_u + n_v]).T
    p = np.zeros((ny, nx))
    p[fluid] = solution[n_u + n_v :]
    return StokesSolution(u=u, v=v, p=p, fluid=fluid, h=h)


@dataclass
class _Layout:
    """法線速度の面（u 面と同じ形 (ny, nx+1)）の分類。"""

    index: NDArray[np.int_]  # 未知数の番号（未知でなければ −1）
    known: NDArray[np.float64]  # 未知でない面の値（壁は 0）
    open_face: NDArray[np.bool_]  # 流体の中にある面（開口部を含む）
    count: int


def _layout(fluid, openings) -> _Layout:
    ny, nx = fluid.shape
    open_face = np.zeros((ny, nx + 1), dtype=bool)
    unknown = np.zeros((ny, nx + 1), dtype=bool)
    known = np.zeros((ny, nx + 1))
    open_face[:, 1:nx] = fluid[:, :-1] & fluid[:, 1:]
    unknown[:, 1:nx] = open_face[:, 1:nx]
    for edge, column, cells, inward in (
        ("left", 0, fluid[:, 0], 1.0),
        ("right", nx, fluid[:, -1], -1.0),
    ):
        opening = openings.get(edge)
        if opening is None:
            continue
        open_face[:, column] = cells
        if opening.kind == "velocity":
            value = np.broadcast_to(np.asarray(opening.value, dtype=float), (ny,))
            known[:, column] = np.where(cells, inward * value, 0.0)
        else:
            unknown[:, column] = cells
    index = np.full((ny, nx + 1), -1)
    index[unknown] = np.arange(int(unknown.sum()))
    return _Layout(index, known, open_face, int(unknown.sum()))


def _momentum(add, rhs, layout, fluid, openings, h, offset, p_offset, p_index) -> None:
    """法線速度の未知数ごとの運動方程式（x 方向の形。y 方向は転置して渡す）。"""
    ny, nx = fluid.shape
    for j, i in zip(*np.nonzero(layout.index >= 0), strict=True):
        row = offset + layout.index[j, i]
        diagonal = 0.0
        at_left, at_right = i == 0, i == nx
        weight = 2.0 if (at_left or at_right) else 1.0  # 開口の面は対称に折り返す

        def couple(jj: int, ii: int, factor: float, row: int = row) -> float:
            k = layout.index[jj, ii]
            if k >= 0:
                add(row, offset + k, -factor / h**2)
            else:
                rhs[row] += factor / h**2 * layout.known[jj, ii]
            return factor / h**2

        # x 方向の隣（開口の面では内側の 1 つだけを 2 倍で数える = 法線方向の勾配 0）
        if not at_left:
            diagonal += couple(j, i - 1, weight)
        if not at_right:
            diagonal += couple(j, i + 1, weight)

        # y 方向の隣
        for jj, edge in ((j - 1, "bottom"), (j + 1, "top")):  # この速度成分には接線方向の辺
            if 0 <= jj < ny:
                if layout.open_face[jj, i]:
                    diagonal += couple(jj, i, 1.0)
                else:
                    cells = [fluid[jj, c] for c in (i - 1, i) if 0 <= c < nx]
                    if any(cells):  # 角: 壁の面の上（値 0）
                        diagonal += 1.0 / h**2
                    else:  # 面の半分先が壁: 折り返しで u_ghost = −u
                        diagonal += 2.0 / h**2
            else:
                opening = openings.get(edge)
                if opening is None or opening.kind != "pressure":  # 壁・速度指定: 接線速度 0
                    diagonal += 2.0 / h**2

        add(row, row, diagonal)

        # 圧力勾配
        if at_right:
            add(row, p_offset + p_index[j, nx - 1], -2.0 / h)
            rhs[row] -= 2.0 / h * float(openings["right"].value)
        elif at_left:
            add(row, p_offset + p_index[j, 0], 2.0 / h)
            rhs[row] += 2.0 / h * float(openings["left"].value)
        else:
            add(row, p_offset + p_index[j, i], 1.0 / h)
            add(row, p_offset + p_index[j, i - 1], -1.0 / h)


def _unpack(layout: _Layout, values: NDArray[np.float64]) -> NDArray[np.float64]:
    out = layout.known.copy()
    mask = layout.index >= 0
    out[mask] = values[layout.index[mask]]
    return out
