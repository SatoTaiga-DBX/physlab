"""条件を比べる図（瞬間の様子、壁ぎわの密度、T 字の分かれ方）。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from physlab.application.softmatter.experiments import Summary
from physlab.domain.softmatter.channel import UM
from physlab.infrastructure.rendering.softmatter.drawing import add_rods, draw_channel, update_rods
from physlab.infrastructure.rendering.style import setup_matplotlib
from physlab.infrastructure.rendering.writers import save_figure

SHAPE_TITLES = {"straight": "直線", "s": "S 字", "t": "T 字"}
COLORS = {"passive": "0.45", "side": "tab:orange", "head": "tab:blue"}
SHORT = {"passive": "電場なし", "side": "側面に金属", "head": "端に金属"}


def render_snapshots_figure(summaries: list[Summary], path: Path) -> Path:
    """行は流路の形、列は条件。それぞれ最後の瞬間の様子。"""
    setup_matplotlib()
    shapes = list(dict.fromkeys(s.shape for s in summaries))
    keys = list(dict.fromkeys(s.condition.key for s in summaries))
    heights = []
    for name in shapes:
        box = next(s for s in summaries if s.shape == name).result.environment.shape.box
        heights.append((box[3] - box[2]) / (box[1] - box[0]))
    fig, axes = plt.subplots(
        len(shapes),
        len(keys),
        figsize=(6.4, 6.4 / len(keys) * sum(heights) + 0.6),
        gridspec_kw={"height_ratios": heights},
        constrained_layout=True,
        squeeze=False,
    )
    for row, name in enumerate(shapes):
        for col, key in enumerate(keys):
            summary = next(s for s in summaries if s.shape == name and s.condition.key == key)
            ax = axes[row, col]
            result = summary.result
            draw_channel(ax, result.environment, speed=False)
            rods = add_rods(ax, passive=summary.condition.swim_speed == 0)
            frame = result.frames[-1]
            update_rods(
                rods,
                frame.position,
                frame.angle,
                result.params.sim.rod,
                result.params.sim.swim_angle,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(SHORT.get(key, key), fontsize=9)
            if col == 0:
                ax.set_ylabel(SHAPE_TITLES.get(name, name), fontsize=9)
    saved = save_figure(fig, path, dpi=250)
    plt.close(fig)
    return saved


def render_walls_figure(summaries: list[Summary], path: Path) -> Path:
    """左: 壁からの距離ごとの密度。右: 壁ぎわの割合、流れに逆らう割合、入口へ戻った割合。"""
    setup_matplotlib()
    shapes = list(dict.fromkeys(s.shape for s in summaries))
    fig, axes = plt.subplots(
        2, len(shapes), figsize=(6.4, 4.8), constrained_layout=True, squeeze=False
    )
    for col, name in enumerate(shapes):
        group = [s for s in summaries if s.shape == name]
        ax = axes[0, col]
        for s in group:
            ax.plot(
                s.wall_bins / UM,
                s.wall_density,
                color=COLORS[s.condition.key],
                lw=1.6,
                label=SHORT[s.condition.key],
            )
        ax.axhline(1.0, color="k", ls=":", lw=0.8)
        ax.set_yscale("log")
        ax.set_ylim(0.15, 14)
        ax.set_yticks([0.2, 0.5, 1, 2, 5, 10], ["0.2", "0.5", "1", "2", "5", "10"])
        ax.minorticks_off()
        ax.set_title(f"{SHAPE_TITLES.get(name, name)}: 壁からの距離ごとの密度", fontsize=9)
        ax.set_xlabel(r"壁からの距離 [$\mu$m]", fontsize=8)
        if col == 0:
            ax.set_ylabel("一様なら 1", fontsize=8)
            ax.legend(fontsize=7)
        ax.tick_params(labelsize=7)

        bars = axes[1, col]
        labels = ["壁ぎわ", "逆流中", "入口へ戻る"]
        x = np.arange(len(labels))
        for k, s in enumerate(group):
            values = [s.near_wall_fraction, s.upstream_fraction, np.nan_to_num(s.returned_fraction)]
            bars.bar(x + (k - 1) * 0.26, values, width=0.26, color=COLORS[s.condition.key])
        bars.set_xticks(x, labels, fontsize=8)
        bars.set_ylim(0, 1)
        bars.set_title(f"{SHAPE_TITLES.get(name, name)}: 割合", fontsize=9)
        bars.tick_params(labelsize=7)
    saved = save_figure(fig, path)
    plt.close(fig)
    return saved


def render_split_figure(
    ratios: np.ndarray, shares: dict[str, np.ndarray], flux_share: float, path: Path
) -> Path:
    """T 字の右の出口に流量の ``flux_share`` を流したとき、右へ出る粒子の割合。"""
    setup_matplotlib()
    fig, ax = plt.subplots(figsize=(5.4, 3.2), constrained_layout=True)
    for key, values in shares.items():
        ax.plot(ratios, values, "o-", color=COLORS[key], lw=1.5, label=SHORT[key])
    ax.axhline(flux_share, color="k", ls="--", lw=1, label=f"流量の割合 {flux_share:.0%}")
    ax.axhline(0.5, color="0.6", ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_xticks(ratios, [f"{r:g}" for r in ratios])
    ax.minorticks_off()
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("平均流速 / 泳ぐ速さ", fontsize=9)
    ax.set_ylabel("右の出口へ出た割合", fontsize=9)
    ax.legend(fontsize=8, loc="lower right")
    ax.tick_params(labelsize=8)
    saved = save_figure(fig, path)
    plt.close(fig)
    return saved
