"""流路の形の定義。"""

import numpy as np
import pytest

from physlab.domain.softmatter.channel import SHAPES, UM, serpentine, straight, t_junction


def test_straight_channel_is_forty_micrometres_wide() -> None:
    shape = straight()
    points = np.array([[100, 0], [100, 19.9], [100, 20.1], [100, -25]]) * UM
    assert list(shape.contains(points)) == [True, True, False, False]


def test_serpentine_has_a_wall_between_its_legs() -> None:
    shape = serpentine()
    on_the_path = np.array([[60, 0], [155, 35], [90, 70], [25, 105], [120, 140]]) * UM
    assert shape.contains(on_the_path).all()
    between_the_legs = np.array([[90, 35], [90, 105]]) * UM
    assert not shape.contains(between_the_legs).any()


def test_t_junction_opens_downwards_and_to_both_sides() -> None:
    shape = t_junction()
    assert shape.contains(np.array([[0, -100], [0, 0], [-100, 0], [100, 0]]) * UM).all()
    assert not shape.contains(np.array([[60, -60], [-60, -60]]) * UM).any()
    assert shape.inlet == "bottom"
    assert set(shape.outlets) == {"left", "right"}


@pytest.mark.parametrize("name", sorted(SHAPES))
def test_openings_lie_on_the_box(name: str) -> None:
    shape = SHAPES[name]()
    x0, x1, y0, y1 = shape.box
    for edge in (shape.inlet, *shape.outlets):
        along = np.linspace(y0, y1, 801) if edge in ("left", "right") else np.linspace(x0, x1, 801)
        fixed = np.full_like(along, {"left": x0, "right": x1, "bottom": y0, "top": y1}[edge])
        pair = (fixed, along) if edge in ("left", "right") else (along, fixed)
        opening = shape.contains(np.stack(pair, axis=1)).sum() * (along[1] - along[0])
        assert opening == pytest.approx(shape.width, rel=0.02), edge
