"""1 粒子の理論と数値を重ねる図。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from physlab.application.softmatter.single_particle import (
    IcepCurves,
    JefferyResult,
    MsdResult,
    PoiseuilleResult,
)
from physlab.domain.softmatter.swimmer import hamiltonian
from physlab.infrastructure.rendering.style import setup_matplotlib
from physlab.infrastructure.rendering.writers import save_figure


def render_icep_figure(curves: IcepCurves, path: Path) -> Path:
    setup_matplotlib()
    fig, (ax_e, ax_f) = plt.subplots(1, 2, figsize=(6.4, 2.8), constrained_layout=True)
    field = curves.field_v_per_cm
    ax_e.plot(field, curves.speed_theory * 1e6, color="0.5", lw=1.5, label=r"理論式（$\delta=0$）")
    ax_e.plot(field, curves.speed_scaled * 1e6, color="tab:orange", lw=2, label="× 実測の係数 0.09")
    ax_e.set_xlabel("電場の振幅 [V/cm]", fontsize=8)
    ax_e.set_ylabel(r"泳ぐ速さ [$\mu$m/s]", fontsize=8)
    ax_e.set_title(rf"ヤヌス球（半径 {curves.radius * 1e6:g} $\mu$m）", fontsize=9)
    ax_e.set_yscale("log")
    ax_e.set_ylim(0.1, 1000)
    ax_e.legend(fontsize=7)

    ax_f.semilogx(curves.frequency_ratio, curves.frequency_factor, color="tab:blue", lw=2)
    ax_f.axvline(1.0, color="k", ls=":", lw=0.8)
    ax_f.axhline(0.5, color="k", ls=":", lw=0.8)
    ax_f.set_xlabel(r"周波数 $f/f_\mathrm{c}$", fontsize=8)
    ax_f.set_ylabel(r"速さ / 低周波の速さ", fontsize=8)
    ax_f.set_title("帯電が追いつかないと止まる", fontsize=9)
    for ax in (ax_e, ax_f):
        ax.tick_params(labelsize=7)
    saved = save_figure(fig, path)
    plt.close(fig)
    return saved


def render_jeffery_figure(result: JefferyResult, path: Path) -> Path:
    setup_matplotlib()
    fig, ax = plt.subplots(figsize=(6.4, 2.6), constrained_layout=True)
    ax.plot(result.t, result.theta, color="tab:blue", lw=2.4, label="数値（RK4）")
    ax.plot(result.t, result.theta_exact, "--", color="k", lw=1, label="解析解")
    for k in range(1, int(result.t[-1] / result.period_theory) + 1):
        ax.axvline(k * result.period_theory, color="0.6", ls=":", lw=0.9)
    for level in range(0, 5):
        ax.axhline(-level * np.pi, color="0.85", lw=0.7, zorder=0)
    ax.set_yticks([0, -np.pi, -2 * np.pi, -3 * np.pi, -4 * np.pi])
    ax.set_yticklabels(["$0$", r"$-\pi$", r"$-2\pi$", r"$-3\pi$", r"$-4\pi$"])
    ax.set_xlabel("時間 [s]", fontsize=9)
    ax.set_ylabel(r"向き $\theta$", fontsize=9)
    ax.set_title(
        rf"縦横比 {result.aspect:g}、ずり速度 {result.shear_rate:g} s$^{{-1}}$: "
        rf"周期 {result.period_theory:.2f} s（縦の点線）",
        fontsize=9,
    )
    ax.legend(fontsize=8)
    ax.tick_params(labelsize=8)
    saved = save_figure(fig, path)
    plt.close(fig)
    return saved


def render_poiseuille_figure(result: PoiseuilleResult, path: Path) -> Path:
    """左: (ψ, y) の等高線と数値の軌道。右: 流路の中の軌道。"""
    setup_matplotlib()
    fig, (ax_p, ax_x) = plt.subplots(
        1, 2, figsize=(6.4, 3.0), constrained_layout=True, gridspec_kw={"width_ratios": [1.1, 1]}
    )
    h = result.half_width
    psi = np.linspace(-np.pi, np.pi, 241)
    y = np.linspace(-h, h, 201)
    grid_psi, grid_y = np.meshgrid(psi, y)
    level = hamiltonian(grid_y, grid_psi, result.speed, result.u_max, h)
    ax_p.contour(psi, y / h, level, levels=[0.3, 0.8, 1.4, 2.6, 3.2], colors="0.75", linewidths=0.8)
    ax_p.contour(psi, y / h, level, levels=[2.0], colors="k", linewidths=1.2, linestyles="--")
    colors = ["tab:blue", "tab:green", "tab:red", "tab:purple"]
    for orbit, color in zip(result.orbits, colors, strict=True):
        wrapped = (orbit.psi + np.pi) % (2 * np.pi) - np.pi
        ax_p.plot(wrapped, orbit.y / h, ".", ms=0.7, color=color)
        ax_x.plot(orbit.x * 1e6, orbit.y / h, color=color, lw=1.2, label=orbit.label)
    ax_p.set_xlabel(r"上流向きからの角 $\psi$", fontsize=8)
    ax_p.set_ylabel(r"流路内の位置 $y/h$", fontsize=8)
    ax_p.set_xticks([-np.pi, 0, np.pi], [r"$-\pi$", "$0$", r"$\pi$"])
    ax_p.set_title(r"等高線は $H$（破線 $H=2$）", fontsize=9)
    ax_p.grid(False)

    ax_x.axhline(1, color="k", lw=1.2)
    ax_x.axhline(-1, color="k", lw=1.2)
    ax_x.set_ylim(-1.15, 1.6)
    ax_x.set_xlabel(r"流れ方向の位置 $x$ [$\mu$m]", fontsize=8)
    ax_x.set_title("実際の軌道（流れは右向き）", fontsize=9)
    ax_x.legend(fontsize=6.5, loc="upper center", ncol=2)
    for ax in (ax_p, ax_x):
        ax.tick_params(labelsize=7)
    saved = save_figure(fig, path)
    plt.close(fig)
    return saved


def render_msd_figure(result: MsdResult, path: Path) -> Path:
    setup_matplotlib()
    fig, ax = plt.subplots(figsize=(5.0, 3.2), constrained_layout=True)
    t = result.t[1:]
    ax.loglog(t, result.msd[1:] * 1e12, color="tab:blue", lw=3, label="数値（多数の粒子の平均）")
    ax.loglog(t, result.theory[1:] * 1e12, "--", color="k", lw=1.2, label="理論式")
    ax.axvline(1 / result.rotational, color="0.5", ls=":", lw=1)
    ax.text(
        1 / result.rotational,
        1e3,
        r" 向きを忘れる時間 $\tau_\mathrm{r}$",
        fontsize=8,
        rotation=90,
        va="bottom",
        ha="right",
    )
    ax.set_xlabel("時間 [s]", fontsize=9)
    ax.set_ylabel(r"平均 2 乗変位 [$\mu$m$^2$]", fontsize=9)
    ax.legend(fontsize=8)
    ax.tick_params(labelsize=8)
    saved = save_figure(fig, path)
    plt.close(fig)
    return saved
