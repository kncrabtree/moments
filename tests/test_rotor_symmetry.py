"""The symmetry number of a top: attachment and bond-angle guards and the angular tolerance."""
import dataclasses
import math
import os

import numpy as np
import pytest

from rotmoments import compute
from rotmoments.detect import find_rotors
from rotmoments.geometry import read_geometry
from rotmoments.symmetry import rotate

DATA = os.path.join(os.path.dirname(__file__), 'data', 'rotors')


def geom(name):
    return read_geometry(os.path.join(DATA, name))


def pyramidal_aniline(tau):
    """Aniline with the NH2 hydrogens turned out of the ring plane: tau is the angle (deg)
    between the C-N bond and the bisector of the HNH angle."""
    g = geom('aniline.xyz')
    x = np.array(g.coords)
    n = x[6]
    t = math.radians(tau)
    bis = np.array([math.cos(t), 0.0, math.sin(t)])
    half = math.radians(113.0)/2
    for k, sign in ((7, 1), (8, -1)):
        x[k] = n+1.01*(math.cos(half)*bis+sign*math.sin(half)*np.array([0.0, 1.0, 0.0]))
    return dataclasses.replace(g, coords=x)


def sigma_of(search, group):
    return next(c.symmetry_number for c in search.candidates+search.other_folds if c.group == group)


def test_formyl_ester_group_is_not_a_c2_top():
    # HC(=O)O- of methyl formate maps onto itself by a pseudo-C2 turn about a principal axis that
    # misses the attached atom by far more than 0.15 A: auto takes the bond line, sigma is 1
    r = compute(os.path.join(DATA, 'methyl-formate.xyz'), rotor_atoms=[2, 0, 1, 3]).rotor
    assert r.axis_definition == 'bond'
    assert r.axis_angles['principal'] < 1.0
    p = compute(os.path.join(DATA, 'methyl-formate.xyz'), rotor_atoms=[2, 0, 1, 3], rotor_axis_def='principal').rotor
    assert r.F != pytest.approx(p.F, rel=1e-3)


@pytest.mark.parametrize('tau,sigma', [(0, 2), (10, 2), (20, 1), (37, 1), (42, 1)])
def test_amino_group_is_two_fold_only_when_planar(tau, sigma):
    s = find_rotors(pyramidal_aniline(tau), folds=None)
    assert sigma_of(s, 'NH2') == sigma


@pytest.mark.parametrize('twist', [0, 5, 9])
def test_tert_butyl_survives_a_methyl_twist(twist):
    g = geom('tert-butylbenzene.xyz')
    x = np.array(g.coords)
    x[[10, 11, 12]] = rotate(x[[10, 11, 12]], x[7]-x[6], x[7], math.radians(twist))
    s = find_rotors(dataclasses.replace(g, coords=x), folds=None)
    assert sigma_of(s, 'C4H9') == 3


@pytest.mark.parametrize('twist', [15, 30])
def test_a_large_methyl_twist_breaks_the_fold(twist):
    g = geom('tert-butylbenzene.xyz')
    x = np.array(g.coords)
    x[[10, 11, 12]] = rotate(x[[10, 11, 12]], x[7]-x[6], x[7], math.radians(twist))
    s = find_rotors(dataclasses.replace(g, coords=x), folds=None)
    assert not any(c.group == 'C4H9' for c in s.candidates+s.other_folds)


@pytest.mark.parametrize('name,group,sigma', [('toluene.xyz', 'CH3', 3), ('ch3sf5.xyz', 'CH3', 3),
                                              ('nitrobenzene.xyz', 'NO2', 2), ('sf5-benzene.xyz', 'SF5', 4)])
def test_true_tops_keep_their_fold(name, group, sigma):
    assert sigma_of(find_rotors(os.path.join(DATA, name), folds=None), group) == sigma


def test_phenol_ring_top_stays_two_fold():
    # the r_s ring is distorted: its para hydrogen sits 0.05 A off the principal axis, so a C2 turn
    # moves it 0.10 A, which the floor of the angular test must accept
    path = os.path.join(os.path.dirname(__file__), 'data', 'phenol_rs_larsen1979.xyz')
    r = compute(path, rotor_atoms=[0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11]).rotor
    assert r.axis_definition == 'principal'
