"""多粒子の時間発展: 力の法則、壁、収支、再現性、流量比への追従。"""

from dataclasses import replace

import numpy as np
import pytest

from physlab.application.softmatter import experiments, rods
from physlab.application.softmatter.environment import build_environment
from physlab.application.softmatter.single_particle import msd_experiment
from physlab.domain.softmatter.channel import UM, straight, t_junction
from physlab.domain.softmatter.contact import bead_offsets

FLOW = 15 * UM


@pytest.fixture(scope="module")
def channel():
    return build_environment(straight(), FLOW, wall_spacing=0.5 * UM)


def test_msd_of_free_particles_matches_theory() -> None:
    result = msd_experiment(n_particles=3000, duration=200.0)
    for t in (2.0, 20.0, 200.0):
        k = int(round(t / 0.5))
        assert result.msd[k] == pytest.approx(result.theory[k], rel=0.05)


def test_contact_forces_obey_action_and_reaction() -> None:
    params = rods.SimParams()
    rng = np.random.default_rng(3)
    position = rng.uniform(-5e-6, 5e-6, (30, 2))
    angle = rng.uniform(-np.pi, np.pi, 30)
    force, torque, _ = rods.contact_forces(position, angle, bead_offsets(params.rod), params, None)
    assert np.abs(force).max() > 0  # 重なりがあって力が働いている
    np.testing.assert_allclose(force.sum(axis=0), 0, atol=1e-12 * np.abs(force).max())
    about_origin = position[:, 0] * force[:, 1] - position[:, 1] * force[:, 0] + torque
    assert about_origin.sum() == pytest.approx(0, abs=1e-10 * np.abs(torque).max())


def test_two_overlapping_rods_move_apart() -> None:
    params = rods.SimParams(swim_speed=0.0, noise=False)
    position = np.array([[0.0, 0.0], [0.0, 1.0e-6]])
    angle = np.zeros(2)
    rng = np.random.default_rng(0)
    for _ in range(400):
        position, angle, _ = rods.step(position, angle, 0.0, params, None, rng)
    assert position[1, 1] - position[0, 1] == pytest.approx(params.rod.diameter, rel=0.05)


def test_particles_are_conserved_and_stay_inside(channel) -> None:
    params = rods.RunParams(rods.SimParams(), duration=15.0, injection_rate=5.0)
    result = rods.run(params, channel)
    assert result.injected == result.frames[-1].angle.size + len(result.exits)
    assert result.injected > 20
    for frame in result.frames:
        if frame.angle.size:
            assert channel.wall.distance_at(frame.position).min() > 0
    assert result.max_overlap < 1.0


def test_same_seed_gives_the_same_run(channel) -> None:
    params = rods.RunParams(rods.SimParams(), duration=3.0, injection_rate=5.0, seed=7)
    first, second = rods.run(params, channel), rods.run(params, channel)
    np.testing.assert_array_equal(first.frames[-1].position, second.frames[-1].position)
    other = rods.run(replace(params, seed=8), channel)
    assert not np.array_equal(first.frames[-1].position, other.frames[-1].position)


def test_nothing_swims_before_the_field_is_switched_on() -> None:
    sim = rods.SimParams(swim_speed=20e-6, field_on_time=1.0, noise=False)
    position, angle = np.zeros((1, 2)), np.array([0.0])
    rng = np.random.default_rng(0)
    before, _, _ = rods.step(position, angle, 0.5, sim, None, rng)
    after, _, _ = rods.step(position, angle, 1.5, sim, None, rng)
    assert np.allclose(before, 0)
    # 長軸が x 向き、推進の角 90° なので y 向きに泳ぐ
    np.testing.assert_allclose(after[0], [0, 20e-6 * sim.dt], atol=1e-15)


def test_passive_rods_split_like_the_flow_at_a_junction() -> None:
    environment = build_environment(t_junction(), FLOW, right_share=0.8, wall_spacing=0.5 * UM)
    passive = experiments.conditions()[0]
    summary = experiments.run_condition(environment, passive, duration=45.0)
    assert sum(summary.exit_counts.values()) > 50
    assert summary.outlet_share("right") == pytest.approx(0.8, abs=0.12)
    assert summary.returned_fraction == 0
