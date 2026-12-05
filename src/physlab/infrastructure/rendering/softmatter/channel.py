"""流路の流れの図と、粒子の動画。結果データを受け取って描くだけ。

設計書: docs/design/007-janus-rods-channels.md
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib import animation
from matplotlib import pyplot as plt

from physlab.application.softmatter.environment import Environment
from physlab.application.softmatter.rods import RunResult
from physlab.domain.softmatter.channel import UM
from physlab.infrastructure.rendering.softmatter.drawing import add_rods, draw_channel, update_rods
from physlab.infrastructure.rendering.style import setup_matplotlib
from physlab.infrastructure.rendering.writers import save_animation, save_figure

EDGE_LABELS = {"left": "左の出口", "right": "右の出口", "bottom": "下の口", "top": "上の口"}
EDGE_COLORS = {"left": "tab:blue", "right": "tab:red", "bottom": "tab:green", "top": "tab:purple"}


def edge_label(environment: Environment, edge: str) -> str:
    if edge == environment.shape.inlet:
        return "入口へ戻った"
    return EDGE_LABELS[edge]


def render_flow_figure(environments: list[Environment], path: Path) -> Path:
    """ストークス流れの速さと流線を、流路の形ごとに並べる。"""
    setup_matplotlib()
    widths = [
        (env.shape.box[1] - env.shape.box[0]) / (env.shape.box[3] - env.shape.box[2])
        for env in environments
    ]
    fig, axes = plt.subplots(
        1,
        len(environments),
        figsize=(6.4, 3.2),
        gridspec_kw={"width_ratios": widths},
        constrained_layout=True,
    )
    titles = {"straight": "直線", "s": "S 字", "t": "T 字"}
    image = None
    for ax, env in zip(np.atleast_1d(axes), environments, strict=True):
        image = draw_channel(ax, env, streamlines=True)
        ax.set_title(titles.get(env.shape.name, env.shape.name), fontsize=10)
        ax.set_xlabel(r"$x$ [$\mu$m]", fontsize=8)
        ax.tick_params(labelsize=7)
    np.atleast_1d(axes)[0].set_ylabel(r"$y$ [$\mu$m]", fontsize=8)
    bar = fig.colorbar(image, ax=axes, shrink=0.75)
    bar.set_label(r"流速 [$\mu$m/s]", fontsize=8)
    bar.ax.tick_params(labelsize=7)
    saved = save_figure(fig, path)
    plt.close(fig)
    return saved


def render_channel_video(
    result: RunResult,
    path: Path,
    *,
    title: str,
    fps: int = 30,
    video_seconds: float = 20.0,
) -> Path:
    """流路の中の粒子の動きを早送りで描く。右に、出口ごとの本数と壁ぎわの割合を足す。"""
    setup_matplotlib()
    env = result.environment
    params = result.params
    rod, sim = params.sim.rod, params.sim
    duration = result.frames[-1].t
    speedup = duration / video_seconds
    times = np.array([f.t for f in result.frames])
    video_times = np.arange(int(round(video_seconds * fps))) / fps * speedup
    indices = np.clip(np.searchsorted(times, video_times - 1e-9), 0, times.size - 1)

    box_w = env.shape.box[1] - env.shape.box[0]
    box_h = env.shape.box[3] - env.shape.box[2]
    channel_ratio = float(np.clip(box_w / box_h, 1.0, 1.7))
    fig = plt.figure(figsize=(12.0, 6.6))  # 100 dpi で 1200×660（H.264 のため偶数にする）
    grid = fig.add_gridspec(2, 2, width_ratios=[channel_ratio * 2.4, 1.5], hspace=0.38)
    ax = fig.add_subplot(grid[:, 0])
    ax_exit = fig.add_subplot(grid[0, 1])
    ax_wall = fig.add_subplot(grid[1, 1])
    fig.subplots_adjust(left=0.06, right=0.97, bottom=0.09, top=0.88, wspace=0.2)

    image = draw_channel(ax, env)
    if image is not None:
        bar = fig.colorbar(image, ax=ax, shrink=0.7, pad=0.02)
        bar.set_label(r"流れの速さ [$\mu$m/s]", fontsize=8)
        bar.ax.tick_params(labelsize=7)
    rods = add_rods(ax, passive=sim.swim_speed == 0)
    status = ax.set_title("", fontsize=10)  # 状態は流路に重ねず、上に出す
    ax.set_xlabel(r"$x$ [$\mu$m]")
    ax.set_ylabel(r"$y$ [$\mu$m]")
    fig.suptitle(f"{title}（×{speedup:.0f} 早送り）", fontsize=12)

    exit_times, counts = _cumulative_exits(result, times)
    exit_lines = {
        edge: ax_exit.plot([], [], color=EDGE_COLORS[edge], label=edge_label(env, edge), lw=1.8)[0]
        for edge in counts
    }
    ax_exit.set_xlim(0, duration)
    ax_exit.set_ylim(0, max([1, *[s[-1] for s in counts.values()]]) * 1.15)
    ax_exit.set_title("出ていった本数（累積）", fontsize=10)
    ax_exit.set_xlabel("時間 [s]", fontsize=8)
    ax_exit.tick_params(labelsize=7)
    if counts:
        ax_exit.legend(fontsize=7, loc="upper left")

    near = _near_wall_series(result)
    wall_line = ax_wall.plot([], [], color="k", lw=1.5)[0]
    ax_wall.set_xlim(0, duration)
    ax_wall.set_ylim(0, 1)
    ax_wall.set_title(r"壁から $L/2$ 以内にいる割合", fontsize=10)
    ax_wall.set_xlabel("時間 [s]", fontsize=8)
    ax_wall.tick_params(labelsize=7)
    if sim.field_on_time > 0:
        for axis in (ax_exit, ax_wall):
            axis.axvline(sim.field_on_time, color="tab:orange", ls=":", lw=1.2)

    def update(k: int):
        i = int(indices[k])
        frame = result.frames[i]
        update_rods(rods, frame.position, frame.angle, rod, sim.swim_angle)
        on = sim.swim_speed > 0 and frame.t >= sim.field_on_time
        field = f"電場 ON（泳ぐ速さ {sim.swim_speed / UM:.0f} µm/s）" if on else "電場 OFF"
        status.set_text(f"t = {frame.t:5.1f} s   本数 {frame.angle.size}   {field}")
        for edge, line in exit_lines.items():
            line.set_data(exit_times[: i + 1], counts[edge][: i + 1])
        wall_line.set_data(times[: i + 1], near[: i + 1])
        return ()

    anim = animation.FuncAnimation(fig, update, frames=indices.size, blit=False)
    saved = save_animation(anim, path, fps=fps, dpi=100)
    plt.close(fig)
    return saved


def _cumulative_exits(result: RunResult, times: np.ndarray):
    edges = sorted({e.edge for e in result.exits})
    counts = {}
    for edge in edges:
        stamps = np.sort([e.time for e in result.exits if e.edge == edge])
        counts[edge] = np.searchsorted(stamps, times, side="right")
    return times, counts


def _near_wall_series(result: RunResult) -> np.ndarray:
    wall = result.environment.wall
    threshold = result.params.sim.rod.length / 2
    out = np.full(len(result.frames), np.nan)
    for k, frame in enumerate(result.frames):
        if frame.angle.size:
            out[k] = (wall.distance_at(frame.position) < threshold).mean()
    return out
