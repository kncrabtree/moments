"""A linear group cannot be a rotor: it has no inertia about its own axis."""
import dataclasses
import math
import os

import numpy as np
import pytest

from rotmoments import compute
from rotmoments.geometry import read_geometry
from rotmoments.rotor import MIN_AXIS_OFFSET, MIN_I_ALPHA

DATA = os.path.join(os.path.dirname(__file__), 'data', 'rotors')


def test_cyano_group_is_rejected():
    # C#N of p-cyanophenol: atoms 9 (C) and 10 (N) on the C3...C9 line
    with pytest.raises(ValueError, match='nearly linear group'):
        compute(os.path.join(DATA, 'p-cyanophenol-model.xyz'), rotor_atoms=[9, 10])


@pytest.mark.parametrize('axis', ['auto', 'bond', 'com-frame'])
def test_ethynyl_group_is_rejected(axis):
    # C#CH of propyne: no atom is off the axis, whatever line is chosen
    with pytest.raises(ValueError, match='nearly linear group'):
        compute(os.path.join(DATA, 'propyne.xyz'), rotor_atoms=[1, 2, 3], rotor_axis_def=axis)


@pytest.mark.parametrize('bend', [0.0, 1.0, 2.0, 4.0])
def test_bent_cyano_group_is_rejected(bend):
    # C#N of p-cyanophenol turned by `bend` degrees about C3 in the ring plane: every atom
    # stays within MIN_AXIS_OFFSET of the axis
    g = read_geometry(os.path.join(DATA, 'p-cyanophenol-model.xyz'))
    x = np.array(g.coords)
    t = math.radians(bend)
    rot = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    x[[9, 10]] = (x[[9, 10]]-x[3]) @ rot.T+x[3]
    with pytest.raises(ValueError, match=f'within {MIN_AXIS_OFFSET:g} A of the rotor axis'):
        compute(dataclasses.replace(g, coords=x), rotor_atoms=[9, 10])


def test_hydroxyl_stays_above_the_floor():
    r = compute(os.path.join(os.path.dirname(__file__), 'data', 'phenol_rs_larsen1979.xyz'),
                rotor_atoms=[6, 12]).rotor
    assert r.i_alpha > 10 * MIN_I_ALPHA
