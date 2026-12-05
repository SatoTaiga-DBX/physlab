"""多粒子の実験: 条件（受動 / 側面金属 / 端面金属）ごとに走らせて、結果を数値にまとめる。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from physlab.application.softmatter.environment import Environment, build_environment
from physlab.application.softmatter.rods import RunParams, RunResult, SimParams, run
from physlab.domain.softmatter.channel import SHAPES, UM


@dataclass(frozen=True)
class Condition:
    key: str
    label: str
    swim_speed: float
    swim_angle: float


def conditions(speed: float = 15 * UM) -> tuple[Condition, ...]:
    return (
        Condition("passive", "電場なし", 0.0, np.pi / 2),
        Condition("side", "側面に金属（横向きに泳ぐ）", speed, np.pi / 2),
        Condition("head", "端に金属（軸の向きに泳ぐ）", speed, 0.0),
    )


@dataclass(frozen=True)
class Summary:
    shape: str
    condition: Condition
    mean_flow: float
    injected: int
    alive: int
    exit_counts: dict[str, int]
    returned_fraction: float  # 退出した粒子のうち、入口から戻った割合
    mean_residence: float  # 退出した粒子の平均滞在時間 [s]
    near_wall_fraction: float
    upstream_fraction: float
    wall_bins: NDArray[np.float64]  # 壁からの距離の区間の中心 [m]
    wall_density: NDArray[np.float64]  # 一様に散らばる場合を 1 とした密度
    max_overlap: float
    result: RunResult

    def outlet_share(self, edge: str) -> float:
        """入口に戻らずに出た粒子のうち、その出口から出た割合。"""
        outlets = self.result.environment.shape.outlets
        total = sum(self.exit_counts.get(e, 0) for e in outlets)
        return self.exit_counts.get(edge, 0) / total if total else float("nan")


def near_wall_fraction(result: RunResult, threshold: float, start: float) -> float:
    """重心が壁から ``threshold`` 以内にある粒子の割合（時刻 ``start`` 以降の平均）。"""
    wall = result.environment.wall
    near = total = 0
    for frame in result.frames:
        if frame.t < start or not frame.angle.size:
            continue
        distance, _normal = wall.sample(frame.position)
        near += int((distance < threshold).sum())
        total += frame.angle.size
    return near / total if total else float("nan")


def wall_profile(
    result: RunResult, start: float, width: float = 1.0 * UM
) -> tuple[NDArray, NDArray]:
    """壁からの距離ごとの粒子の密度を、流路の面積で割って規格化する（一様なら 1）。"""
    shape = result.environment.shape
    half = shape.width / 2
    edges = np.arange(0.0, half + width / 2, width)
    wall = result.environment.wall
    x0, x1, y0, y1 = shape.box
    # 面積は箱の中の一様な点で数える。区間の境にちょうど乗らないよう、半間隔ずらして置く
    spacing = 0.25 * UM
    xs = np.arange(x0 + spacing / 2, x1, spacing)
    ys = np.arange(y0 + spacing / 2, y1, spacing)
    area_distance = wall.distance_at(np.stack(np.meshgrid(xs, ys), axis=-1))
    area, _ = np.histogram(area_distance[area_distance > 0], bins=edges)
    distances = [wall.sample(f.position)[0] for f in result.frames if f.t >= start and f.angle.size]
    counts, _ = np.histogram(np.concatenate(distances) if distances else [], bins=edges)
    share_counts = counts / max(counts.sum(), 1)
    share_area = area / max(area.sum(), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        density = np.where(share_area > 0, share_counts / share_area, np.nan)
    return 0.5 * (edges[:-1] + edges[1:]), density


def upstream_fraction(result: RunResult, start: float, minimum_flow: float = 1.0 * UM) -> float:
    """流れに逆らって動いた粒子の割合。隣り合う記録の間の変位と、流速の内積で判定する。"""
    flow = result.environment.flow
    against = total = 0
    for before, after in zip(result.frames[:-1], result.frames[1:], strict=True):
        if before.t < start or not before.angle.size:
            continue
        _, i, j = np.intersect1d(before.ident, after.ident, return_indices=True)
        if not i.size:
            continue
        velocity = flow.velocity_at(before.position[i])
        moving = np.hypot(velocity[:, 0], velocity[:, 1]) > minimum_flow
        move = after.position[j] - before.position[i]
        dot = (move * velocity).sum(axis=1)
        against += int((dot[moving] < 0).sum())
        total += int(moving.sum())
    return against / total if total else float("nan")


def summarize(result: RunResult, condition: Condition, start: float | None = None) -> Summary:
    start = result.params.duration / 3 if start is None else start
    shape = result.environment.shape
    counts: dict[str, int] = {}
    for event in result.exits:
        counts[event.edge] = counts.get(event.edge, 0) + 1
    total = len(result.exits)
    bins, density = wall_profile(result, start)
    return Summary(
        shape=shape.name,
        condition=condition,
        mean_flow=result.environment.mean_flow,
        injected=result.injected,
        alive=result.frames[-1].angle.size,
        exit_counts=counts,
        returned_fraction=counts.get(shape.inlet, 0) / total if total else float("nan"),
        mean_residence=float(np.mean([e.residence for e in result.exits]))
        if total
        else float("nan"),
        near_wall_fraction=near_wall_fraction(result, result.params.sim.rod.length / 2, start),
        upstream_fraction=upstream_fraction(result, start),
        wall_bins=bins,
        wall_density=density,
        max_overlap=result.max_overlap,
        result=result,
    )


def run_condition(
    environment: Environment,
    condition: Condition,
    *,
    duration: float = 90.0,
    injection_rate: float = 4.0,
    max_particles: int = 300,
    seed: int = 0,
) -> Summary:
    sim = SimParams(swim_speed=condition.swim_speed, swim_angle=condition.swim_angle)
    params = RunParams(
        sim=sim,
        duration=duration,
        injection_rate=injection_rate,
        max_particles=max_particles,
        seed=seed,
    )
    return summarize(run(params, environment), condition)


def compare(
    shapes: tuple[str, ...] = ("s", "t"),
    *,
    speed: float = 15 * UM,
    mean_flow: float = 15 * UM,
    duration: float = 90.0,
    injection_rate: float = 4.0,
    seed: int = 0,
) -> list[Summary]:
    """流路の形と条件の組み合わせをすべて走らせる。"""
    out = []
    for name in shapes:
        environment = build_environment(SHAPES[name](), mean_flow)
        for condition in conditions(speed):
            out.append(
                run_condition(
                    environment,
                    condition,
                    duration=duration,
                    injection_rate=injection_rate,
                    seed=seed,
                )
            )
    return out


@dataclass(frozen=True)
class FlowSweep:
    flow_over_speed: NDArray[np.float64]
    returned: dict[str, NDArray[np.float64]]  # 条件ごとの、入口へ戻った割合
    speed: float


def sweep_flow(
    ratios: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0),
    *,
    shape: str = "straight",
    speed: float = 15 * UM,
    duration: float = 60.0,
    injection_rate: float = 4.0,
    seed: int = 0,
) -> FlowSweep:
    """平均流速を変えて、流れに逆らって入口へ戻る粒子の割合を調べる。"""
    returned: dict[str, list[float]] = {"side": [], "head": []}
    for ratio in ratios:
        environment = build_environment(SHAPES[shape](), ratio * speed)
        for condition in conditions(speed)[1:]:
            summary = run_condition(
                environment,
                condition,
                duration=duration,
                injection_rate=injection_rate,
                seed=seed,
            )
            returned[condition.key].append(summary.returned_fraction)
    return FlowSweep(np.array(ratios), {k: np.array(v) for k, v in returned.items()}, speed)
