"""`physlab run janus-channel`: S 字・T 字の流路に多数のヤヌス棒を流す。

設計書: docs/design/007-janus-rods-channels.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from physlab.application.softmatter.environment import build_environment
from physlab.application.softmatter.experiments import Condition, summarize
from physlab.application.softmatter.rods import RunParams, SimParams, run
from physlab.domain.softmatter.channel import SHAPES, UM
from physlab.domain.softmatter.rod import Rod
from physlab.infrastructure.rendering.softmatter.channel import (
    edge_label,
    render_channel_video,
    render_flow_figure,
)
from physlab.infrastructure.storage import figure_path, output_path

NAME = "janus-channel"
TITLE = "S 字・T 字の流路に流した棒状ヤヌス粒子の動画（流れ＋自己推進＋壁）"


def figures() -> list[Path]:
    """教科書の図 1 枚（流れの図 ``outputs/figures/janus-flow.pdf``）。"""
    environments = [build_environment(SHAPES[name](), 15 * UM) for name in ("s", "t")]
    return [render_flow_figure(environments, figure_path("janus-flow"))]


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog=f"physlab run {NAME}", description=TITLE)
    p.add_argument("--shape", choices=sorted(SHAPES), default="t", help="流路の形（既定 t）")
    p.add_argument("--speed", type=float, default=15.0, help="泳ぐ速さ [um/s]。0 で電場なし")
    p.add_argument("--flow", type=float, default=15.0, help="入口の平均流速 [um/s]")
    p.add_argument(
        "--alpha-deg",
        type=float,
        default=90.0,
        help="長軸から測った泳ぐ向き。90 = 側面に金属、0 = 端に金属",
    )
    p.add_argument("--length-um", type=float, default=6.0, help="棒の長さ [um]")
    p.add_argument("--diameter-um", type=float, default=2.0, help="棒の直径 [um]")
    p.add_argument("--field-on", type=float, default=0.0, help="電場を入れる時刻 [s]")
    p.add_argument("--right-share", type=float, help="T 字の右の出口の流量の割合 (0〜1)")
    p.add_argument("--duration", type=float, default=120.0, help="現象の時間 [s]")
    p.add_argument("--rate", type=float, default=4.0, help="入口から入れる本数 [本/s]")
    p.add_argument("--max-particles", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--video-seconds", type=float, default=20.0, help="動画の長さ [s]")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--no-video", action="store_true", help="数値の表示だけ")
    return p


def main(argv: list[str] | None = None) -> int:
    p = _parser()
    args = p.parse_args(argv)
    if args.right_share is not None and args.shape != "t":
        p.error("--right-share は --shape t のときだけ使えます")
    if args.right_share is not None and not 0.0 <= args.right_share <= 1.0:
        p.error("--right-share は 0 から 1 の値です")
    try:
        rod = Rod(length=args.length_um * UM, diameter=args.diameter_um * UM)
    except ValueError as error:
        p.error(str(error))

    print(f"[{NAME}] 流れを計算中（{args.shape}）...")
    environment = build_environment(
        SHAPES[args.shape](), args.flow * UM, right_share=args.right_share
    )
    sim = SimParams(
        rod=rod,
        swim_speed=args.speed * UM,
        swim_angle=np.radians(args.alpha_deg),
        field_on_time=args.field_on,
    )
    params = RunParams(
        sim=sim,
        duration=args.duration,
        injection_rate=args.rate,
        max_particles=args.max_particles,
        seed=args.seed,
    )
    shares = " / ".join(
        f"{edge_label(environment, e)} {v:.0%}" for e, v in environment.flux_share.items()
    )
    print(f"  流量の割合: {shares}")
    print(f"  粒子を時間発展中（{args.duration:g} s、{args.rate:g} 本/s で注入）...")
    result = run(params, environment)
    condition = Condition("custom", "指定の条件", sim.swim_speed, sim.swim_angle)
    summary = summarize(result, condition, start=max(args.duration / 3, args.field_on))

    print(
        f"  入れた本数 {result.injected}（空きがなく見送り {result.skipped}）、"
        f"最後に残った本数 {summary.alive}"
    )
    for edge, count in summary.exit_counts.items():
        print(f"  {edge_label(environment, edge)}: {count} 本")
    print(
        f"  壁ぎわの割合 {summary.near_wall_fraction:.2f}、"
        f"流れに逆らう割合 {summary.upstream_fraction:.2f}、"
        f"出た粒子の平均滞在時間 {summary.mean_residence:.1f} s"
    )
    print(f"  接触の最大の重なり（直径比） {summary.max_overlap:.2f}")

    if not args.no_video:
        side = "side" if abs(np.sin(sim.swim_angle)) > abs(np.cos(sim.swim_angle)) else "head"
        tag = "passive" if sim.swim_speed == 0 else side
        name = {"straight": "直線", "s": "S 字", "t": "T 字"}[args.shape]
        kind = {"passive": "電場なし", "side": "側面に金属", "head": "端に金属"}[tag]
        print("  動画を作成中...")
        saved = render_channel_video(
            result,
            output_path("softmatter", f"janus_{args.shape}_{tag}"),
            title=f"{name}の流路: {kind}の棒",
            fps=args.fps,
            video_seconds=args.video_seconds,
        )
        print(f"  -> {saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
