"""`physlab run janus-compare`: 条件を比べる（S 字・T 字、T 字の分かれ方）。

設計書: docs/design/007-janus-rods-channels.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from physlab.application.softmatter.environment import build_environment
from physlab.application.softmatter.experiments import (
    Summary,
    compare,
    conditions,
    run_condition,
)
from physlab.domain.softmatter.channel import SHAPES, UM
from physlab.infrastructure.rendering.softmatter.compare import (
    render_snapshots_figure,
    render_split_figure,
    render_walls_figure,
)
from physlab.infrastructure.storage import figure_path

NAME = "janus-compare"
TITLE = "電場なし / 側面に金属 / 端に金属を、S 字・T 字で比べる（図と表）"

SWIM_SPEED = 15 * UM
MEAN_FLOW = 15 * UM
RIGHT_SHARE = 0.8
FLOW_RATIOS = (1.0, 2.0, 4.0)
FIGURE_DURATION = 90.0  # テストでは短くする


def split_experiment(duration: float, seed: int = 0) -> dict[str, np.ndarray]:
    """T 字の右の出口に流量の 80% を流し、流速を変えて右へ出る粒子の割合を調べる。"""
    shares: dict[str, list[float]] = {}
    for ratio in FLOW_RATIOS:
        environment = build_environment(SHAPES["t"](), ratio * SWIM_SPEED, right_share=RIGHT_SHARE)
        for condition in conditions(SWIM_SPEED):
            summary = run_condition(environment, condition, duration=duration, seed=seed)
            shares.setdefault(condition.key, []).append(summary.outlet_share("right"))
    return {k: np.array(v) for k, v in shares.items()}


def _run_figures(duration: float, seed: int = 0):
    summaries = compare(speed=SWIM_SPEED, mean_flow=MEAN_FLOW, duration=duration, seed=seed)
    shares = split_experiment(duration, seed)
    paths = [
        render_snapshots_figure(summaries, figure_path("janus-snapshots")),
        render_walls_figure(summaries, figure_path("janus-walls")),
        render_split_figure(np.array(FLOW_RATIOS), shares, RIGHT_SHARE, figure_path("janus-split")),
    ]
    return paths, summaries, shares


def figures() -> list[Path]:
    """教科書の図 3 枚（``janus-snapshots``, ``janus-walls``, ``janus-split``）。"""
    return _run_figures(FIGURE_DURATION)[0]


def print_table(summaries: list[Summary]) -> None:
    print("  形  条件      入 本数  残  壁ぎわ  逆流  入口へ戻る  滞在[s]  最大の重なり")
    for s in summaries:
        print(
            f"  {s.shape:<3s} {s.condition.key:<8s} {s.injected:4d} {s.alive:4d}"
            f"  {s.near_wall_fraction:6.2f} {s.upstream_fraction:5.2f}"
            f"  {s.returned_fraction:8.2f}  {s.mean_residence:7.1f}  {s.max_overlap:8.2f}"
        )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog=f"physlab run {NAME}", description=TITLE)
    p.add_argument("--duration", type=float, default=FIGURE_DURATION, help="1 条件の時間 [s]")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    print(
        f"[{NAME}] 泳ぐ速さ {SWIM_SPEED / UM:g} um/s、平均流速 {MEAN_FLOW / UM:g} um/s、"
        f"1 条件 {args.duration:g} s（数分かかります）"
    )
    paths, summaries, shares = _run_figures(args.duration, args.seed)
    print_table(summaries)
    print(f"T 字で右の出口の流量を {RIGHT_SHARE:.0%} にしたとき、右へ出た割合")
    print("  平均流速/泳ぐ速さ: " + "  ".join(f"{r:g}" for r in FLOW_RATIOS))
    for key, values in shares.items():
        print(f"  {key:<8s} " + "  ".join(f"{v:.3f}" for v in values))
    for path in paths:
        print(f"  -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
