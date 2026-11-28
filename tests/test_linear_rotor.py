"""A linear group cannot be a rotor: it has no inertia about its own axis."""
import os

import pytest

from rotmoments import compute
from rotmoments.rotor import MIN_I_ALPHA

DATA = os.path.join(os.path.dirname(__file__), 'data', 'rotors')


def test_cyano_group_is_rejected():
    # C#N of p-cyanophenol: atoms 9 (C) and 10 (N) on the C3...C9 line
    with pytest.raises(ValueError, match='no moment of inertia about the rotor axis'):
        compute(os.path.join(DATA, 'p-cyanophenol-model.xyz'), rotor_atoms=[9, 10])


@pytest.mark.parametrize('axis', ['auto', 'bond', 'com-frame'])
def test_ethynyl_group_is_rejected(axis):
    # C#CH of propyne: no atom is off the axis, whatever line is chosen
    with pytest.raises(ValueError, match='no moment of inertia about the rotor axis'):
        compute(os.path.join(DATA, 'propyne.xyz'), rotor_atoms=[1, 2, 3], rotor_axis_def=axis)


def test_hydroxyl_stays_above_the_floor():
    r = compute(os.path.join(os.path.dirname(__file__), 'data', 'phenol_rs_larsen1979.xyz'),
                rotor_atoms=[6, 12]).rotor
    assert r.i_alpha > 10 * MIN_I_ALPHA
