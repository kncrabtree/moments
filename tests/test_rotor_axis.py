"""The 'auto' axis rule: the matched type's axis, else com-frame below 4 atoms and bond at 4 or more."""
import os

import numpy as np
import pytest

from rotmoments import compute
from rotmoments.detect import find_rotors
from rotmoments.elements import Atom

DATA = os.path.join(os.path.dirname(__file__), 'data', 'rotors')

PHENYL = [0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16]
CASES = [
    # file, rotor atoms, expected type, expected nominal sigma, expected auto definition
    ('sf5-benzene.xyz', PHENYL, 'unmatched', 0, 'bond'),
    ('sf5-benzene.xyz', [6, 7, 8, 9, 10, 11], 'pentafluorosulfanyl', 4, 'principal'),
    ('toluene.xyz', [6, 7, 8, 9], 'methyl', 3, 'principal'),
    ('ch3sf5.xyz', [1, 2, 3, 4, 5, 6], 'pentafluorosulfanyl', 4, 'principal'),
    ('tert-butylbenzene.xyz', [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18], 'tert-butyl', 3, 'principal'),
    ('ethylbenzene.xyz', [6, 7, 8, 9, 10, 11, 12], 'unmatched', 0, 'bond'),
    ('acetamide.xyz', [0, 1, 3, 6, 7, 8], 'unmatched', 0, 'bond'),
    ('methyl-formate.xyz', [2, 0, 1, 3], 'unmatched', 0, 'bond'),
    ('nitrobenzene.xyz', None, 'nitro', 2, 'com-frame'),
    ('ethanol.xyz', [1, 2], 'hydroxyl', 1, 'com-frame'),
    ('aniline.xyz', [6, 7, 8], 'unmatched', 0, 'com-frame'),
    ('ph-bf2.xyz', None, 'unmatched', 0, 'com-frame'),
]


def read(name):
    lines = open(os.path.join(DATA, name)).read().splitlines()[2:]
    rows = [l.split() for l in lines if l.split()[0] != 'X']
    return [r[0] for r in rows], np.array([[float(x) for x in r[1:4]] for r in rows])


def i_about_line(symbols, xyz, atoms, direction, point):
    m = np.array([Atom(symbols[i]).mass for i in atoms])
    r = xyz[atoms]-point
    perp = r-np.outer(r @ direction, direction)
    return float(np.sum(m*np.sum(perp**2, axis=1)))


def atoms_of(name, atoms):
    if atoms is not None:
        return atoms
    # the NO2 of nitrobenzene; the BF2 of ph-bf2, which is not a type and so is not listed
    return [11, 12, 13] if name == 'ph-bf2.xyz' else list(find_rotors(os.path.join(DATA, name),
                                                                       folds=(2,)).candidates[0].atoms)


@pytest.mark.parametrize('name,atoms,rtype,sigma,definition', CASES)
def test_auto_resolves_by_rotor_type(name, atoms, rtype, sigma, definition):
    r = compute(os.path.join(DATA, name), rotor_atoms=atoms_of(name, atoms)).rotor
    assert (r.rotor_type, r.rotor_sigma, r.axis_definition) == (rtype, sigma, definition)
    assert r.auto_axis_definition == definition
    assert r.axis_definition_requested == 'auto'


def test_explicit_axis_keeps_the_type_and_the_auto_resolution():
    r = compute(os.path.join(DATA, 'toluene.xyz'), rotor_atoms=[6, 7, 8, 9], rotor_axis_def='bond').rotor
    assert (r.rotor_type, r.axis_definition, r.auto_axis_definition) == ('methyl', 'bond', 'principal')


def test_phenyl_is_unmatched_and_takes_the_bond_line_through_its_c2_axis():
    r = compute(os.path.join(DATA, 'sf5-benzene.xyz'), rotor_atoms=PHENYL).rotor
    assert r.rotor_type == 'unmatched' and r.axis_definition == 'bond'
    # the ring's C2 axis is the x axis (y = z = 0 by symmetry), which is also its principal axis nearest the bond
    assert r.axis_angles['principal'] < 1e-6
    syms, xyz = read('sf5-benzene.xyz')
    expected = i_about_line(syms, xyz, PHENYL, np.array([1.0, 0, 0]), np.zeros(3))
    assert r.i_alpha == pytest.approx(expected, rel=1e-9)
    principal = compute(os.path.join(DATA, 'sf5-benzene.xyz'), rotor_atoms=PHENYL, rotor_axis_def='principal').rotor
    assert r.i_alpha == pytest.approx(principal.i_alpha, rel=1e-9)


def test_asymmetric_rotor_uses_the_bond_line():
    for name, atoms in [('ethylbenzene.xyz', CASES[5][1]), ('acetamide.xyz', CASES[6][1])]:
        auto = compute(os.path.join(DATA, name), rotor_atoms=atoms).rotor
        bond = compute(os.path.join(DATA, name), rotor_atoms=atoms, rotor_axis_def='bond').rotor
        assert auto.axis_definition == 'bond'
        assert auto.i_alpha == bond.i_alpha and auto.F == bond.F
        assert np.array_equal(auto.axis, bond.axis)


def test_unmatched_three_atom_group_uses_com_frame():
    for name, atoms in [('aniline.xyz', [6, 7, 8]), ('ph-bf2.xyz', [11, 12, 13])]:
        auto = compute(os.path.join(DATA, name), rotor_atoms=atoms).rotor
        com = compute(os.path.join(DATA, name), rotor_atoms=atoms, rotor_axis_def='com-frame').rotor
        assert np.array_equal(auto.axis, com.axis) and auto.F == com.F


@pytest.mark.parametrize('name,atoms', [('toluene.xyz', [6, 7, 8, 9]), ('ch3sf5.xyz', [0, 7, 8, 9])])
def test_methyl_axis_is_the_c3_axis(name, atoms):
    r = compute(os.path.join(DATA, name), rotor_atoms=atoms).rotor
    assert r.axis_definition == 'principal'
    assert r.axis_angles['bond'] < 1e-6
