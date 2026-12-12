"""描画の煙テスト: ファイルができることだけ確認する（見た目は動画のフレームを目視で確認する）。"""

import numpy as np
import pytest

from physlab.application.softmatter import experiments, single_particle
from physlab.application.softmatter.environment import build_environment
from physlab.application.softmatter.rods import RunParams, SimParams, run
from physlab.domain.softmatter.channel import UM, serpentine, t_junction
from physlab.domain.softmatter.rod import Rod
from physlab.infrastructure.rendering.softmatter import basics, channel, compare, drawing


@pytest.fixture(scope="module")
def environment():
    return build_environment(t_junction(), 15 * UM, wall_spacing=1.0 * UM, flow_spacing=2.5 * UM)


def test_basics_figures(tmp_path) -> None:
    saved = [
        basics.render_icep_figure(single_particle.icep_curves(), tmp_path / "a.png"),
        basics.render_jeffery_figure(
            single_particle.jeffery_orbit(periods=1.2), tmp_path / "b.png"
        ),
        basics.render_poiseuille_figure(
            single_particle.poiseuille_orbits(duration=5.0), tmp_path / "c.png"
        ),
        basics.render_msd_figure(
            single_particle.msd_experiment(n_particles=50, duration=20.0), tmp_path / "d.png"
        ),
    ]
    assert all(p.stat().st_size > 0 for p in saved)


def test_flow_figure(tmp_path, environment) -> None:
    other = build_environment(serpentine(), 15 * UM, wall_spacing=1.0 * UM, flow_spacing=2.5 * UM)
    saved = channel.render_flow_figure([other, environment], tmp_path / "flow.png")
    assert saved.stat().st_size > 0


def test_video(tmp_path, environment) -> None:
    result = run(
        RunParams(SimParams(field_on_time=1.0), duration=3.0, injection_rate=5.0), environment
    )
    saved = channel.render_channel_video(
        result, tmp_path / "v.mp4", title="煙テスト", fps=5, video_seconds=1.0
    )
    assert saved.suffix in {".mp4", ".gif"}
    assert saved.stat().st_size > 0


def test_compare_figures(tmp_path, environment) -> None:
    summaries = [
        experiments.run_condition(environment, c, duration=3.0, injection_rate=5.0)
        for c in experiments.conditions()
    ]
    snapshots = compare.render_snapshots_figure(summaries, tmp_path / "s.png")
    walls = compare.render_walls_figure(summaries, tmp_path / "w.png")
    split = compare.render_split_figure(
        np.array([1.0, 2.0]), {"head": np.array([0.4, 0.7])}, 0.8, tmp_path / "p.png"
    )
    assert all(p.stat().st_size > 0 for p in (snapshots, walls, split))


@pytest.mark.parametrize("swim_angle", [0.0, np.pi / 2])
def test_metal_is_behind_the_swimming_direction(swim_angle: float) -> None:
    rod = Rod()
    angle = np.array([0.7])
    metal, dielectric = drawing.rod_polygons(np.zeros((1, 2)), angle, rod, swim_angle)
    forward = np.array([np.cos(0.7 + swim_angle), np.sin(0.7 + swim_angle)])
    assert dielectric[0].mean(axis=0) @ forward > 0
    assert metal[0].mean(axis=0) @ forward < 0
