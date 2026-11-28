"""A linear group cannot be a rotor: it has no inertia about its own axis."""
import math

import numpy as np
import pytest

from conftest import DATA, calc, get, read_xyz, write_xyz

ROTORS = DATA / 'rotors'


def test_cyano_group_is_rejected():
    # C#N of p-cyanophenol: atoms 9 (C) and 10 (N) on the C3...C9 line
    with pytest.raises(ValueError, match='nearly linear group'):
        calc(ROTORS / 'p-cyanophenol-model.xyz', rotor_atoms=[9, 10])


@pytest.mark.parametrize('axis', ['auto', 'bond', 'com-frame'])
def test_ethynyl_group_is_rejected(axis):
    # C#CH of propyne: no atom is off the axis, whatever line is chosen
    with pytest.raises(ValueError, match='nearly linear group'):
        calc(ROTORS / 'propyne.xyz', rotor_atoms=[1, 2, 3], rotor_axis_def=axis)


@pytest.mark.parametrize('bend', [0.0, 1.0, 2.0, 4.0])
def test_bent_cyano_group_is_rejected(bend, tmp_path):
    # C#N of p-cyanophenol turned by `bend` degrees about C3: every atom stays within 0.15 A of the axis
    syms, x = read_xyz(ROTORS / 'p-cyanophenol-model.xyz')
    x = np.array(x, float)
    t = math.radians(bend)
    rot = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
    x[[9, 10]] = (x[[9, 10]] - x[3]) @ rot.T + x[3]
    path = write_xyz(tmp_path / 'bent.xyz', syms, x)
    with pytest.raises(ValueError, match='within 0.15 A of the rotor axis'):
        calc(path, rotor_atoms=[9, 10])


def test_hydroxyl_stays_above_the_floor():
    df = calc(DATA / 'phenol_rs_larsen1979.xyz', rotor_atoms=[6, 12])
    assert get(df, 'I_alpha', 'amu A^2') > 1e-2
