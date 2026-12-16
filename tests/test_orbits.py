import pytest
from interface_energy.independent import check_orbits, all_placements, fixed_animals


def test_anchored_generation_disagrees_with_incomplete_orbits():
    shapes = [((0, 0), (1, 0), (0, 1)), ((0, 0), (1, 0), (2, 0))]
    assert len(all_placements(shapes, 3)) == 6
    assert len(fixed_animals(3)) == 6
    assert set(all_placements(shapes[:1], 3)) != fixed_animals(3)
    assert check_orbits(7)[-1] == (7, 108, 760)


def test_conflicting_rotation_detected():
    with pytest.raises(ValueError):
        all_placements([((0, 0), (1, 0)), ((0, 0), (0, 1))], 2)
