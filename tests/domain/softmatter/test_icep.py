"""ICEP の速さの式。Gangwal ら (PRL 100, 058302) の条件と照合する。"""

import numpy as np
import pytest

from physlab.domain.softmatter import icep

RADIUS = 2.85e-6  # 直径 5.7 µm
FIELD = 3.0e4  # 300 V/cm


def test_theory_and_measured_speed_of_a_janus_sphere() -> None:
    theory = icep.sphere_speed(RADIUS, FIELD) * 1e6
    assert theory == pytest.approx(251, rel=0.02)
    measured = icep.sphere_speed(RADIUS, FIELD, efficiency=icep.MEASURED_EFFICIENCY) * 1e6
    assert 20 < measured < 30  # 同論文の実測は 20〜30 µm/s の程度


def test_speed_is_quadratic_in_the_field_and_ignores_its_sign() -> None:
    base = icep.sphere_speed(RADIUS, FIELD)
    assert icep.sphere_speed(RADIUS, 2 * FIELD) == pytest.approx(4 * base)
    assert icep.sphere_speed(RADIUS, -FIELD) == pytest.approx(base)


def test_compact_layer_reduces_the_speed() -> None:
    assert icep.sphere_speed(RADIUS, FIELD, delta=1.0) == pytest.approx(
        icep.sphere_speed(RADIUS, FIELD) / 2
    )


def test_frequency_dependence() -> None:
    factor = icep.frequency_factor(np.array([0.0, 1.0, 2.0]), 1.0)
    np.testing.assert_allclose(factor, [1.0, 0.5, 0.2])
