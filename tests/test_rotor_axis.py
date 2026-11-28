"""The 'auto' axis rule and the principal axis nearest the bond line."""
import os

import numpy as np
import pytest

from rotmoments import compute
from rotmoments.elements import Atom
from rotmoments.symmetry import symmetry_number

DATA = os.path.join(os.path.dirname(__file__), 'data', 'rotors')

PHENYL = [0, 1, 2, 3, 4, 5, 12, 13, 14, 15, 16]
CASES = [
    # file, rotor atoms, expected sigma, expected auto definition
    ('sf5-benzene.xyz', PHENYL, 2, 'principal'),
    ('sf5-benzene.xyz', [6, 7, 8, 9, 10, 11], 4, 'principal'),
    ('toluene.xyz', [6, 7, 8, 9], 3, 'principal'),
    ('ch3sf5.xyz', [1, 2, 3, 4, 5, 6], 4, 'principal'),
    ('tert-butylbenzene.xyz', [6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18], 3, 'principal'),
    ('ethylbenzene.xyz', [6, 7, 8, 9, 10, 11, 12], 1, 'bond'),
    ('acetamide.xyz', [0, 1, 3, 6, 7, 8], 1, 'bond'),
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


@pytest.mark.parametrize('name,atoms,sigma,definition', CASES)
def test_auto_resolves_by_symmetry_number(name, atoms, sigma, definition):
    r = compute(os.path.join(DATA, name), rotor_atoms=atoms).rotor
    assert r.axis_definition == definition
    assert r.axis_definition_requested == 'auto'
    syms, xyz = read(name)
    # sigma from the principal axis of the rotor, as the rule computes it
    p = compute(os.path.join(DATA, name), rotor_atoms=atoms, rotor_axis_def='principal').rotor
    pc = compute(os.path.join(DATA, name), rotor_atoms=atoms).pas_coords
    assert symmetry_number(pc, syms, atoms, p.axis, p.axis_point)[0] == sigma


def test_phenyl_axis_is_the_c2_axis_through_the_bond():
    # the principal axis nearest the bond is the in-plane C2 axis, not the ring normal
    r = compute(os.path.join(DATA, 'sf5-benzene.xyz'), rotor_atoms=PHENYL).rotor
    assert r.axis_angles['bond'] < 1e-6
    syms, xyz = read('sf5-benzene.xyz')
    # the ring's C2 axis is the x axis (y = z = 0 by symmetry)
    expected = i_about_line(syms, xyz, PHENYL, np.array([1.0, 0, 0]), np.zeros(3))
    assert r.i_alpha == pytest.approx(expected, rel=1e-9)
    bond_def = compute(os.path.join(DATA, 'sf5-benzene.xyz'), rotor_atoms=PHENYL, rotor_axis_def='bond').rotor
    assert r.i_alpha == pytest.approx(bond_def.i_alpha, rel=1e-9)


def test_asymmetric_rotor_uses_the_bond_line():
    for name, atoms in [('ethylbenzene.xyz', CASES[5][1]), ('acetamide.xyz', CASES[6][1])]:
        auto = compute(os.path.join(DATA, name), rotor_atoms=atoms).rotor
        bond = compute(os.path.join(DATA, name), rotor_atoms=atoms, rotor_axis_def='bond').rotor
        assert auto.axis_definition == 'bond'
        assert auto.i_alpha == bond.i_alpha and auto.F == bond.F
        assert np.array_equal(auto.axis, bond.axis)


@pytest.mark.parametrize('name,atoms', [('toluene.xyz', [6, 7, 8, 9]), ('ch3sf5.xyz', [0, 7, 8, 9])])
def test_methyl_axis_is_the_c3_axis(name, atoms):
    r = compute(os.path.join(DATA, name), rotor_atoms=atoms).rotor
    assert r.axis_definition == 'principal'
    assert r.axis_angles['bond'] < 1e-6
