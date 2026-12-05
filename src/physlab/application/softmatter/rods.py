"""多数の棒状アクティブ粒子の時間発展（過減衰ランジュバン方程式、オイラー・丸山法）。

支配方程式と無視しているものは docs/design/007-janus-rods-channels.md の 2 節。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from physlab.application.softmatter.environment import Environment
from physlab.domain.softmatter.contact import (
    bead_offsets,
    closest_points_on_segments,
    repulsion,
)
from physlab.domain.softmatter.rod import Rod, jeffery_rate


@dataclass(frozen=True)
class SimParams:
    rod: Rod = field(default_factory=Rod)
    swim_speed: float = 20e-6  # m/s（0 で電場オフ）
    swim_angle: float = np.pi / 2  # 長軸から測った推進の向き（π/2 = 側面に金属）
    field_on_time: float = 0.0  # この時刻より前は泳がない
    dt: float = 5e-3
    contact_rate: float = 60.0  # 接触の緩和の速さ κ = M_∥ k [1/s]
    noise: bool = True
    interactions: bool = True  # 粒子どうしの排除体積

    @property
    def stiffness(self) -> float:
        """小球 1 個の斥力の硬さ k [N/m]。"""
        return self.contact_rate * self.rod.thermal_energy / self.rod.diffusion_parallel

    def speed_at(self, t: float) -> float:
        return self.swim_speed if t >= self.field_on_time else 0.0


@dataclass(frozen=True)
class RunParams:
    sim: SimParams = field(default_factory=SimParams)
    duration: float = 120.0
    injection_rate: float = 3.0  # 本/s
    max_particles: int = 300
    record_interval: float = 0.2
    injection_depth: float = 40e-6  # 入口の辺からこれだけ内側で粒子を入れる
    seed: int = 0


@dataclass(frozen=True)
class Frame:
    t: float
    position: NDArray[np.float64]  # (N, 2)
    angle: NDArray[np.float64]  # (N,)
    ident: NDArray[np.int_]  # (N,)


@dataclass(frozen=True)
class ExitEvent:
    ident: int
    time: float
    residence: float
    edge: str  # 出た辺。入口の辺なら「上流へ戻った」


@dataclass(frozen=True)
class RunResult:
    params: RunParams
    environment: Environment
    frames: list[Frame]
    exits: list[ExitEvent]
    injected: int
    skipped: int  # 場所がなくて入れられなかった回数
    max_overlap: float  # 直径に対する最大の重なり


def contact_forces(
    position: NDArray,
    angle: NDArray,
    offsets: NDArray,
    params: SimParams,
    environment: Environment | None,
) -> tuple[NDArray, NDArray, float]:
    """各棒に働く力 (N,2) とトルク (N,)、直径に対する最大の重なり。"""
    n = position.shape[0]
    axis = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    diameter = params.rod.diameter
    stiffness = params.stiffness
    force = np.zeros((n, 2))
    torque = np.zeros(n)
    deepest = 0.0

    if environment is not None and n:
        # 壁に届き得る棒（重心が壁から L/2 + d 以内）だけ、軸上の点を調べる
        centre_distance = environment.wall.distance_at(position)
        near = np.nonzero(centre_distance < params.rod.length / 2 + diameter)[0]
        if near.size:
            beads = position[near, None, :] + offsets[None, :, None] * axis[near, None, :]
            distance, normal = environment.wall.sample(beads)
            overlap = diameter / 2 - distance
            bead_force = repulsion(overlap, stiffness)[..., None] * normal
            force[near] += bead_force.sum(axis=1)
            cross = (
                axis[near, None, 0] * bead_force[..., 1] - axis[near, None, 1] * bead_force[..., 0]
            )
            torque[near] += (offsets[None, :] * cross).sum(axis=1)
            deepest = max(deepest, float(overlap.max()))

    if params.interactions and n > 1:
        pairs = cKDTree(position).query_pairs(params.rod.length, output_type="ndarray")
        if pairs.size:
            i, j = pairs[:, 0], pairs[:, 1]
            half = (params.rod.length - diameter) / 2
            s, t = closest_points_on_segments(position[i], axis[i], position[j], axis[j], half)
            delta = position[i] + s[:, None] * axis[i] - position[j] - t[:, None] * axis[j]
            r = np.maximum(np.hypot(delta[:, 0], delta[:, 1]), 1e-3 * diameter)
            push = (repulsion(diameter - r, stiffness) / r)[:, None] * delta
            for component in range(2):
                force[:, component] += np.bincount(i, push[:, component], n)
                force[:, component] -= np.bincount(j, push[:, component], n)
            torque += np.bincount(i, s * _cross(axis[i], push), n)
            torque -= np.bincount(j, t * _cross(axis[j], push), n)
            deepest = max(deepest, float((diameter - r).max()))

    return force, torque, deepest / diameter


def _cross(a: NDArray, b: NDArray) -> NDArray:
    return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]


def step(
    position: NDArray,
    angle: NDArray,
    t: float,
    params: SimParams,
    environment: Environment | None,
    rng: np.random.Generator,
    offsets: NDArray | None = None,
) -> tuple[NDArray, NDArray, float]:
    """1 ステップ進める。``environment`` が None なら壁も流れもない自由空間。"""
    rod = params.rod
    offsets = bead_offsets(rod) if offsets is None else offsets
    force, torque, deepest = contact_forces(position, angle, offsets, params, environment)

    cos, sin = np.cos(angle), np.sin(angle)
    axis = np.stack([cos, sin], axis=1)
    normal_axis = np.stack([-sin, cos], axis=1)
    swim = angle + params.swim_angle
    propulsion = params.speed_at(t) * np.stack([np.cos(swim), np.sin(swim)], axis=1)

    kt = rod.thermal_energy
    mobility_par = rod.diffusion_parallel / kt
    mobility_perp = rod.diffusion_perpendicular / kt
    along = (force * axis).sum(axis=1, keepdims=True)
    velocity = propulsion + mobility_perp * force + (mobility_par - mobility_perp) * along * axis
    omega = rod.diffusion_rotational / kt * torque

    if environment is not None:
        velocity += environment.flow.velocity_at(position)
        du_dx, du_dy, dv_dx, dv_dy = environment.flow.gradient_at(position)
        omega += jeffery_rate(angle, du_dx, du_dy, dv_dx, dv_dy, rod.bretherton)

    dt = params.dt
    new_position = position + velocity * dt
    new_angle = angle + omega * dt
    if params.noise:
        xi = rng.standard_normal((3, angle.size))
        new_position += (np.sqrt(2 * rod.diffusion_parallel * dt) * xi[0])[:, None] * axis
        new_position += (np.sqrt(2 * rod.diffusion_perpendicular * dt) * xi[1])[:, None] * (
            normal_axis
        )
        new_angle += np.sqrt(2 * rod.diffusion_rotational * dt) * xi[2]
    return new_position, new_angle, deepest


def run(params: RunParams, environment: Environment) -> RunResult:
    """入口から一定の速さで粒子を入れながら進める。箱の外へ出た粒子は取り除いて記録する。"""
    sim = params.sim
    rng = np.random.default_rng(params.seed)
    offsets = bead_offsets(sim.rod)
    position = np.empty((0, 2))
    angle = np.empty(0)
    born = np.empty(0)
    ident = np.empty(0, dtype=int)

    frames: list[Frame] = []
    exits: list[ExitEvent] = []
    injected = skipped = 0
    waiting = 0.0
    deepest = 0.0
    n_steps = int(round(params.duration / sim.dt))
    stride = max(1, int(round(params.record_interval / sim.dt)))

    for k in range(n_steps + 1):
        t = k * sim.dt
        if k % stride == 0:
            frames.append(Frame(t, position.copy(), angle.copy(), ident.copy()))
        if k == n_steps:
            break

        waiting += params.injection_rate * sim.dt
        while waiting >= 1.0 - 1e-9:
            waiting -= 1.0
            if angle.size >= params.max_particles:
                skipped += 1
                continue
            placed = _find_room(environment, position, angle, sim, params.injection_depth, rng)
            if placed is None:
                skipped += 1
                continue
            position = np.vstack([position, placed[0]])
            angle = np.append(angle, placed[1])
            born = np.append(born, t)
            ident = np.append(ident, injected)
            injected += 1

        position, angle, overlap = step(position, angle, t, sim, environment, rng, offsets)
        deepest = max(deepest, overlap)

        left = _exited(position, environment.shape.box)
        if left:
            keep = np.ones(angle.size, dtype=bool)
            for index, edge in left:
                keep[index] = False
                now = t + sim.dt
                exits.append(ExitEvent(int(ident[index]), now, now - born[index], edge))
            position, angle = position[keep], angle[keep]
            born, ident = born[keep], ident[keep]

    return RunResult(params, environment, frames, exits, injected, skipped, deepest)


def _exited(position: NDArray, box: tuple[float, float, float, float]) -> list[tuple[int, str]]:
    x0, x1, y0, y1 = box
    out = []
    for mask, edge in (
        (position[:, 0] < x0, "left"),
        (position[:, 0] > x1, "right"),
        (position[:, 1] < y0, "bottom"),
        (position[:, 1] > y1, "top"),
    ):
        out += [(int(i), edge) for i in np.nonzero(mask)[0]]
    return list({i: (i, edge) for i, edge in out}.values())


def _find_room(environment, position, angle, sim, depth, rng):
    """入口の辺から ``depth`` 入った断面で、壁にも他の棒にも重ならない場所と向きを探す。"""
    x0, x1, y0, y1 = environment.shape.box
    rod = sim.rod
    half = (rod.length - rod.diameter) / 2
    inlet = environment.shape.inlet
    axes = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    for _ in range(30):
        if inlet in ("left", "right"):
            x = x0 + depth if inlet == "left" else x1 - depth
            point = np.array([x, rng.uniform(y0, y1)])
        else:
            y = y0 + depth if inlet == "bottom" else y1 - depth
            point = np.array([rng.uniform(x0, x1), y])
        distance, _normal = environment.wall.sample(point)
        if distance < rod.length / 2:
            continue
        theta = rng.uniform(-np.pi, np.pi)
        if angle.size and sim.interactions:
            own = np.array([np.cos(theta), np.sin(theta)])
            s, t = closest_points_on_segments(point, own, position, axes, half)
            gap = point + s[:, None] * own - position - t[:, None] * axes
            if np.hypot(gap[:, 0], gap[:, 1]).min() < rod.diameter:
                continue
        return point, theta
    return None
