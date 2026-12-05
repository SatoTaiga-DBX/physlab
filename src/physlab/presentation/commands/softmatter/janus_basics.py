"""`physlab run janus-basics`: 1 粒子の理論と数値の突き合わせ。

設計書: docs/design/007-janus-rods-channels.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

from physlab.application.softmatter.single_particle import (
    icep_curves,
    jeffery_orbit,
    msd_experiment,
    poiseuille_orbits,
)
from physlab.domain.softmatter.rod import Rod
from physlab.infrastructure.rendering.softmatter.basics import (
    render_icep_figure,
    render_jeffery_figure,
    render_msd_figure,
    render_poiseuille_figure,
)
from physlab.infrastructure.storage import figure_path

NAME = "janus-basics"
TITLE = "ヤヌス棒の 1 粒子の物理（拡散・泳ぐ速さ・Jeffery 軌道・流れの中の泳ぎ）"


def figures() -> list[Path]:
    """教科書の図 4 枚（``outputs/figures/janus-*.pdf``）。"""
    return [
        render_icep_figure(icep_curves(), figure_path("janus-icep")),
        render_jeffery_figure(jeffery_orbit(), figure_path("janus-jeffery")),
        render_poiseuille_figure(poiseuille_orbits(), figure_path("janus-poiseuille")),
        render_msd_figure(msd_experiment(), figure_path("janus-msd")),
    ]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog=f"physlab run {NAME}", description=TITLE)
    p.add_argument("--length-um", type=float, default=6.0, help="棒の長さ [um]（既定 6）")
    p.add_argument("--diameter-um", type=float, default=2.0, help="棒の直径 [um]（既定 2）")
    args = p.parse_args(argv)
    rod = Rod(length=args.length_um * 1e-6, diameter=args.diameter_um * 1e-6)

    print(f"[{NAME}] 棒 L={args.length_um:g} um, d={args.diameter_um:g} um（水, 298 K）")
    print(
        f"  拡散係数: 軸方向 {rod.diffusion_parallel * 1e12:.4f}, "
        f"垂直 {rod.diffusion_perpendicular * 1e12:.4f} um^2/s, "
        f"回転 {rod.diffusion_rotational:.4f} rad^2/s"
        f"（向きを忘れる時間 {1 / rod.diffusion_rotational:.1f} s）"
    )
    jeffery = jeffery_orbit(aspect=rod.aspect_ratio)
    print(
        f"  Jeffery 軌道（ずり速度 {jeffery.shear_rate:g} /s）: 周期 数値 "
        f"{jeffery.period_measured:.4f} s / 理論 {jeffery.period_theory:.4f} s"
    )
    flow = poiseuille_orbits()
    print(f"  流れの中の泳ぎ: 保存量 H の変化の最大 {flow.max_drift:.1e}")
    msd = msd_experiment(rod=rod)
    print(f"  平均 2 乗変位: t=300 s で 数値/理論 = {msd.msd[-1] / msd.theory[-1]:.4f}")
    curves = icep_curves()
    index = int((curves.field_v_per_cm - 300).__abs__().argmin())
    print(
        f"  泳ぐ速さの目安（半径 2.85 um の球, 300 V/cm）: 理論式 "
        f"{curves.speed_theory[index] * 1e6:.0f} um/s、実測の係数をかけて "
        f"{curves.speed_scaled[index] * 1e6:.1f} um/s"
    )

    print("図を作成中...")
    for path in figures():
        print(f"  -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
