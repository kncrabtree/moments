"""The symmetry diagnostic of a top: its angle error, the warning and the fact that it never changes a type."""
import dataclasses
import math
import os
import warnings

import numpy as np
import pytest

from rotmoments import RotorSymmetryWarning, compute
from rotmoments.detect import find_rotors
from rotmoments.geometry import read_geometry
from rotmoments.rotortypes import SYMMETRY_WARN_ANGLE
from rotmoments.symmetry import rotate

DATA = os.path.join(os.path.dirname(__file__), 'data', 'rotors')


def geom(name):
    return read_geometry(os.path.join(DATA, name))


def twisted_tbu(twist):
    g = geom('tert-butylbenzene.xyz')
    x = np.array(g.coords)
    x[[10, 11, 12]] = rotate(x[[10, 11, 12]], x[7]-x[6], x[7], math.radians(twist))
    return dataclasses.replace(g, coords=x)


def tbu(search):
    return next(c for c in search.candidates if c.group == 'C4H9')


def test_formyl_ester_group_is_of_no_type():
    # HC(=O)O- of methyl formate matches no type: auto takes the bond line, though a pseudo-C2 axis exists
    r = compute(os.path.join(DATA, 'methyl-formate.xyz'), rotor_atoms=[2, 0, 1, 3]).rotor
    assert (r.rotor_type, r.rotor_sigma, r.axis_definition) == ('unmatched', 0, 'bond')
    assert r.axis_angles['principal'] < 1.0
    p = compute(os.path.join(DATA, 'methyl-formate.xyz'), rotor_atoms=[2, 0, 1, 3], rotor_axis_def='principal').rotor
    assert r.F != pytest.approx(p.F, rel=1e-3)


@pytest.mark.parametrize('twist,angle', [(0, 0.0), (5, 3.56), (9, 6.41), (15, 10.66), (30, 21.13)])
def test_tert_butyl_angle_error_tracks_the_twist(twist, angle):
    c = tbu(find_rotors(twisted_tbu(twist), folds=None))
    assert c.symmetry_number == 3 and c.type == 'tert-butyl' and c.axis_definition == 'principal'
    assert c.symmetry_angle == pytest.approx(angle, abs=0.01)
    assert (c.symmetry_deviation > 1e-6) == (twist > 0)


@pytest.mark.parametrize('twist,warned', [(5, False), (9, False), (15, True), (30, True)])
def test_a_large_twist_is_listed_with_a_note_and_changes_nothing(twist, warned):
    s = find_rotors(twisted_tbu(twist), folds=None)
    c = tbu(s)
    assert any('deviates' in n for n in c.notes) == warned
    assert c.type == 'tert-butyl' and c.symmetry_number == 3
    assert tbu(find_rotors(twisted_tbu(0), folds=None)).axis_definition == c.axis_definition


def test_compute_warns_for_a_distorted_matched_group():
    path = os.path.join(DATA, 'toluene-h-off20.xyz')
    with pytest.warns(RotorSymmetryWarning, match=r'methyl deviates 20\.\d deg from 3-fold symmetry; check the geometry') as w:
        r = compute(path, rotor_atoms=[11, 12, 13, 14]).rotor
    assert len(w) == 1
    # the type, sigma and axis are those of the undistorted group
    assert (r.rotor_type, r.rotor_sigma, r.axis_definition) == ('methyl', 3, 'principal')
    assert SYMMETRY_WARN_ANGLE == 10.0


@pytest.mark.parametrize('name,atoms', [('toluene.xyz', [6, 7, 8, 9]), ('nitrobenzene.xyz', None)])
def test_compute_is_silent_for_ideal_groups(name, atoms):
    if atoms is None:
        atoms = find_rotors(os.path.join(DATA, name), folds=(2,)).candidates[0].atoms
    with warnings.catch_warnings():
        warnings.simplefilter('error', RotorSymmetryWarning)
        compute(os.path.join(DATA, name), rotor_atoms=list(atoms))


def test_compute_is_silent_for_groups_of_no_type_and_for_sigma_one():
    with warnings.catch_warnings():
        warnings.simplefilter('error', RotorSymmetryWarning)
        compute(os.path.join(DATA, 'ethylbenzene.xyz'), rotor_atoms=[6, 7, 8, 9, 10, 11, 12])
        compute(os.path.join(DATA, 'ethanol.xyz'), rotor_atoms=[1, 2])


@pytest.mark.parametrize('name,group,sigma', [('toluene.xyz', 'CH3', 3), ('ch3sf5.xyz', 'CH3', 3),
                                              ('nitrobenzene.xyz', 'NO2', 2), ('sf5-benzene.xyz', 'SF5', 4)])
def test_true_tops_keep_their_fold(name, group, sigma):
    s = find_rotors(os.path.join(DATA, name), folds=None)
    c = next(c for c in s.candidates if c.group == group)
    assert c.symmetry_number == sigma and c.symmetry_angle < 1.0


def test_undistorted_idealized_tops_have_no_deviation():
    for name in ('ph-ccl3.xyz', 'ph-sih3.xyz', 'ph-geh3.xyz', 'anilinium.xyz', 'ammonia-borane.xyz'):
        (c,) = find_rotors(os.path.join(DATA, name), folds=None).candidates
        assert c.symmetry_angle < 1e-6
