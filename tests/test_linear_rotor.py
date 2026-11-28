"""A linear group cannot be a rotor: it has no inertia about its own axis."""
import pytest

from conftest import DATA, calc, get

ROTORS = DATA / 'rotors'


def test_cyano_group_is_rejected():
    # C#N of p-cyanophenol: atoms 9 (C) and 10 (N) on the C3...C9 line
    with pytest.raises(ValueError, match='no moment of inertia about the rotor axis'):
        calc(ROTORS / 'p-cyanophenol-model.xyz', rotor_atoms=[9, 10])


@pytest.mark.parametrize('axis', ['auto', 'bond', 'com-frame'])
def test_ethynyl_group_is_rejected(axis):
    # C#CH of propyne: no atom is off the axis, whatever line is chosen
    with pytest.raises(ValueError, match='no moment of inertia about the rotor axis'):
        calc(ROTORS / 'propyne.xyz', rotor_atoms=[1, 2, 3], rotor_axis_def=axis)


def test_hydroxyl_stays_above_the_floor():
    df = calc(DATA / 'phenol_rs_larsen1979.xyz', rotor_atoms=[6, 12])
    assert get(df, 'I_alpha', 'amu A^2') > 1e-2
