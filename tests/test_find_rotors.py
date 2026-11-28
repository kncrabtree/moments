"""Rotor detection: find_rotors, rotor_spec and --find-rotors."""
import os

import numpy as np
import pytest

import rotmoments.detect as detect
from rotmoments import compute
from rotmoments.detect import find_rotors, rotor_spec
from rotmoments.selection import resolve_atoms

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'tests', 'data', 'rotors')


def rot(name):
    return os.path.join(DATA, name)


def tops(search, which='candidates'):
    return {c.atoms for c in getattr(search, which)}


def combined(search):
    return [search.candidates[k].atoms for k in search.combined]


def read_xyz(path):
    lines = open(path).read().splitlines()[2:]
    rows = [l.split() for l in lines if l.split() and l.split()[0] != 'X']
    return [r[0] for r in rows], np.array([[float(x) for x in r[1:4]] for r in rows])


def write_xyz(path, symbols, xyz):
    with open(path, 'w') as f:
        f.write(f'{len(symbols)}\npermuted\n')
        for s, r in zip(symbols, xyz):
            f.write(f'{s} {r[0]:.10f} {r[1]:.10f} {r[2]:.10f}\n')
    return str(path)


# The combined command reproduces the -r sets of the golden cases.
GOLDEN_SETS = [
    ('examples/acetaldehyde/acetaldehyde.xyz', [[1, 4, 5, 6]]),
    ('examples/ac-ala-ome/ac-ala-ome.xyz', [[0, 1, 2, 3], [13, 14, 15, 16], [17, 18, 19, 20]]),
    ('tests/golden/dmse/dmse_rs.xyz', [[1, 2, 3, 4], [5, 6, 7, 8]]),
    ('tests/golden/methyl-acetate/ma_mp2_6311ppgdp.xyz', [[3, 4, 5, 6], [7, 8, 9, 10]]),
    ('tests/golden/35dma/35dma_b3lypd3bj_6311ppgdp.xyz', [[6, 10, 11, 12], [7, 13, 14, 15], [9, 16, 17, 18]]),
    ('tests/golden/4mnp/4mnp1_mp2.xyz', [[8, 13, 14, 15]]),
    ('tests/golden/tape5/tape5.xyz', [[0, 1, 2, 3], [13, 14, 15, 16], [17, 18, 19, 20]]),
]


@pytest.mark.parametrize('path,expected', GOLDEN_SETS)
def test_combined_command_reproduces_golden_rotors(path, expected):
    s = find_rotors(os.path.join(ROOT, path))
    assert combined(s) == [tuple(e) for e in expected]


def test_phenol_oh_is_a_one_fold_top():
    path = os.path.join(ROOT, 'tests', 'data', 'phenol_rs_larsen1979.xyz')
    s = find_rotors(path, folds=(1,))
    assert combined(s) == [(6, 12)]
    c = s.candidates[0]
    assert (c.group, c.symmetry_number, c.axis_definition) == ('OH', 1, 'com-frame')
    assert find_rotors(path).candidates == ()
    assert tops(find_rotors(path), 'other_folds') == {(6, 12)}


def test_listing_matches_compute():
    s = find_rotors(rot('toluene.xyz'))
    (c,) = s.candidates
    assert c.atoms == (6, 7, 8, 9) and c.frame_atom == 0
    assert (c.group, c.symmetry_number, c.periodicity, c.bond) == ('CH3', 3, 6, 'single')
    r = compute(rot('toluene.xyz'), rotor_atoms=list(c.atoms)).rotor
    assert c.i_alpha == r.i_alpha and c.F == r.F and c.F0 == r.F0
    assert c.i_alpha == pytest.approx(3.193, abs=1e-3)


def test_isotopes_change_only_the_kinetics():
    s = find_rotors(rot('toluene-ch2d.xyz'))
    (c,) = s.candidates
    assert c.symmetry_number == 3 and c.i_alpha == pytest.approx(4.244, abs=1e-3)
    assert any('isotopes: H7-2' in n for n in c.notes)
    s0 = find_rotors(rot('toluene.xyz'), isotopes={7: 2})
    assert s0.candidates[0].i_alpha == pytest.approx(c.i_alpha, rel=1e-12)
    assert s0.candidates[0].symmetry_number == 3


def test_sf5_fold_filter_and_periodicity():
    path = rot('sf5-benzene.xyz')
    s3 = find_rotors(path)
    assert s3.candidates == () and s3.combined == ()
    (hidden,) = s3.other_folds
    assert (hidden.group, hidden.symmetry_number) == ('SF5', 4)
    s4 = find_rotors(path, folds=(4,))
    (c,) = s4.candidates
    assert c.atoms == (6, 7, 8, 9, 10, 11) and c.symmetry_number == 4 and c.periodicity == 4
    assert {x.group for x in find_rotors(path, folds=None).candidates} == {'SF5'}
    s34 = find_rotors(path, folds=(3, 4))
    assert tops(s34) == {c.atoms}


def test_methyl_on_sf5_has_twelve_fold_potential():
    s = find_rotors(rot('ch3sf5.xyz'))
    (c,) = s.candidates
    assert c.group == 'CH3' and c.symmetry_number == 3 and c.frame_symmetry == 4 and c.periodicity == 12


def test_fold_filter_is_exact():
    path = rot('tert-butylbenzene.xyz')
    assert {c.symmetry_number for c in find_rotors(path, folds=(3,)).candidates} == {3}
    assert find_rotors(path, folds=(6,)).candidates == ()
    assert find_rotors(path, folds=(1,)).candidates == ()
    nitro = rot('nitrobenzene.xyz')
    assert find_rotors(nitro, folds=(2,)).candidates[0].group == 'NO2'
    assert find_rotors(nitro, folds=(1, 3)).candidates == ()
    with pytest.raises(ValueError):
        find_rotors(nitro, folds=(0,))


def test_only_supported_types_are_listed():
    # ethanol: OH and CH3 are listed; the ethyl group of ethylbenzene, CHO of benzaldehyde, the vinyl
    # group of styrene, the phenyl groups of biphenyl and the NH2 of aniline are of no type
    assert tops(find_rotors(rot('ethanol.xyz'), folds=None)) == {(1, 2), (3, 6, 7, 8)}
    assert tops(find_rotors(rot('ethylbenzene.xyz'), folds=None)) == {(7, 10, 11, 12)}
    assert find_rotors(rot('benzaldehyde.xyz'), folds=None).candidates == ()
    assert find_rotors(rot('styrene.xyz'), folds=None).candidates == ()
    assert find_rotors(rot('biphenyl.xyz'), folds=None).candidates == ()
    assert find_rotors(rot('aniline.xyz'), folds=None).candidates == ()


def test_larger_side_with_threefold_symmetry_is_the_top():
    # methanol and CF3OH: the 3-fold side is the top whatever its mass; t-BuOH: t-Bu
    assert tops(find_rotors(rot('methanol.xyz'))) == {(0, 3, 4, 5)}
    assert tops(find_rotors(rot('cf3oh.xyz'))) == {(0, 3, 4, 5)}
    s = find_rotors(rot('tert-butanol.xyz'))
    assert (0, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14) in tops(s)


def test_acid_carbonyl_bond_is_excluded():
    s = find_rotors(rot('formic-acid.xyz'), folds=None)
    assert s.candidates == ()
    assert s.rejected == (((2, 4), 'acid or thioacid C(=O)-X bond'),)


@pytest.mark.parametrize('name', ['acetamide.xyz', 'aniline.xyz'])
def test_nh2_gets_an_excluded_line_whatever_the_folds(name):
    for folds in ((3,), None):
        s = find_rotors(rot(name), folds=folds)
        assert [r for _, r in s.rejected] == ['NH2 is not a supported rotor type']


def test_nitrile_and_ethynyl_groups_are_not_candidates():
    s = find_rotors(rot('p-cyanophenol-model.xyz'), folds=None)
    assert s.rejected == ()
    assert tops(s) == {(6, 13)}


def test_linear_frame_methyl_fails_validation():
    # the methyl of propyne sits on a linear frame: matched, then rejected by compute
    s = find_rotors(rot('propyne.xyz'), folds=None)
    assert s.candidates == ()
    assert len(s.rejected) == 1 and 'degenerate' in s.rejected[0][1]


def test_acetamide_keeps_only_the_methyl():
    s = find_rotors(rot('acetamide.xyz'), folds=None)
    assert tops(s) == {(3, 6, 7, 8)}


def test_conjugated_bonds_are_listed():
    s = find_rotors(rot('nitrobenzene.xyz'), folds=None)
    assert [(c.type, c.bond) for c in s.candidates] == [('nitro', 'conjugated')]
    # a pi-capable top on a frame atom at its lowest valence is single, as is a top of no lone pair
    assert [c.bond for c in find_rotors(rot('ethanol.xyz'), folds=None).candidates] == ['single', 'single']
    phenol = os.path.join(ROOT, 'tests', 'data', 'phenol_rs_larsen1979.xyz')
    assert [c.bond for c in find_rotors(phenol, folds=None).candidates] == ['conjugated']


def test_periodicity_of_a_listed_top():
    n = find_rotors(rot('nitrobenzene.xyz'), folds=(2,)).candidates[0]
    assert n.periodicity == 2


def test_nesting_and_equivalence():
    s = find_rotors(rot('tert-butylbenzene.xyz'))
    tbu = next(i for i, c in enumerate(s.candidates) if c.group == 'C4H9')
    inner = [i for i in range(len(s.candidates)) if i != tbu]
    assert set(s.candidates[tbu].contains) == set(inner)
    assert all(s.candidates[i].within == (tbu,) for i in inner)
    # the combined command takes the leaf methyls, not the t-Bu group
    assert set(s.combined) == set(inner)
    # the two methyls off the mirror plane are images of each other
    ops = [{j: op for j, op in s.candidates[i].equivalent} for i in inner]
    assert any(ops) and all(op == 'sigma(ac)' for d in ops for op in d.values())
    d = find_rotors(rot('dimethylsulfone.xyz'))
    assert d.candidates[0].equivalent == ((1, 'C2(b)'),)


def test_same_torsion_is_left_out_of_the_combined_command():
    s = find_rotors(rot('2-butyne.xyz'))
    assert len(s.candidates) == 2 and len(s.combined) == 1
    assert s.candidates[1].same_torsion_as == 0
    assert any('same torsion as [1]' in n for n in s.candidates[1].notes)


@pytest.mark.parametrize('name', ['toluene.xyz', 'tert-butylbenzene.xyz', 'ethanol.xyz', 'sf5-benzene.xyz',
                                  'dimethylsulfone.xyz'])
def test_candidates_invariant_under_permutation_rotation_translation(tmp_path, name):
    syms, xyz = read_xyz(rot(name))
    n = len(syms)
    ref = find_rotors(rot(name), folds=None)
    rng = np.random.default_rng(7)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    perm = rng.permutation(n)               # new atom k is old atom perm[k]
    new_of_old = {int(o): k for k, o in enumerate(perm)}
    path = write_xyz(tmp_path / 'p.xyz', [syms[o] for o in perm], xyz[perm] @ q.T + [1.5, -2.0, 0.7])
    got = find_rotors(path, folds=None)

    def key(atoms):
        return atoms[0], frozenset(atoms)

    want = {key([new_of_old[a] for a in c.atoms]): c for c in ref.candidates}
    have = {key(c.atoms): c for c in got.candidates}
    assert set(want) == set(have)
    for k, c in want.items():
        d = have[k]
        assert (d.type, d.symmetry_number, d.periodicity, d.bond, d.axis_definition, d.group) == \
            (c.type, c.symmetry_number, c.periodicity, c.bond, c.axis_definition, c.group)
        assert d.symmetry_angle == pytest.approx(c.symmetry_angle, abs=1e-6)
        assert d.i_alpha == pytest.approx(c.i_alpha, rel=1e-9) and d.F == pytest.approx(c.F, rel=1e-9)
    assert {frozenset(new_of_old[a] for a in ref.candidates[k].atoms) for k in ref.combined} == \
        {frozenset(got.candidates[k].atoms) for k in got.combined}


@pytest.mark.parametrize('name', ['toluene.xyz', 'sf5-benzene.xyz', 'nitrobenzene.xyz', 'tert-butylbenzene.xyz',
                                  'ethanol.xyz'])
@pytest.mark.parametrize('one_based', [False, True])
def test_every_listed_spec_round_trips_through_selection_and_compute(name, one_based):
    s = find_rotors(rot(name), folds=None)
    for c in s.candidates:
        spec = rotor_spec(s.symbols, c.atoms, one_based)
        atoms = resolve_atoms(spec, s.symbols, one_based)
        assert atoms == list(c.atoms)
        assert compute(rot(name), rotor_atoms=atoms).rotor.i_alpha == pytest.approx(c.i_alpha, rel=1e-12)


def test_rotor_spec_format():
    s = find_rotors(rot('sf5-benzene.xyz'), folds=(4,))
    assert rotor_spec(s.symbols, s.candidates[0].atoms) == 'S6,F7-F11'
    assert rotor_spec(s.symbols, s.candidates[0].atoms, one_based=True) == 'S7,F8-F12'
    syms, _ = read_xyz(rot('biphenyl.xyz'))
    assert rotor_spec(syms, (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10)) == 'C0,C1-C5,H6-H10'


def test_geometry_object_and_path_agree():
    from rotmoments import read_geometry
    g = read_geometry(rot('toluene.xyz'))
    assert find_rotors(g).candidates == find_rotors(rot('toluene.xyz')).candidates
    with pytest.raises(ValueError, match='frame and input_format'):
        find_rotors(g, frame=0)


def test_dependent_torsions_have_their_own_exception_type(tmp_path):
    from rotmoments.rotor import DependentTorsionsError
    with pytest.raises(DependentTorsionsError):
        compute(rot('2-butyne.xyz'), rotor_atoms=[[0, 4, 5, 6], [3, 7, 8, 9]])
    assert issubclass(DependentTorsionsError, ValueError)


def test_search_is_json_serializable():
    import dataclasses
    import json
    for name in ('toluene.xyz', 'propyne.xyz', '2-butyne.xyz', 'dimethylsulfone.xyz'):
        s = find_rotors(rot(name), folds=None)
        text = json.dumps(dataclasses.asdict(s))
        assert json.loads(text)['symbols'] == list(s.symbols)


def test_equivalent_sides_tie_whatever_the_round_off():
    # moments about the bond that differ by round-off straddle a rounding boundary; the tie goes
    # to fewer atoms, then the lower attached-atom index
    below, above = 2.5000005-1e-13, 2.5000005+1e-13
    a = dict(i_bond=below, atoms=set(range(4)), attach=7)
    b = dict(i_bond=above, atoms=set(range(4)), attach=3)
    assert not detect._top_first(a, b) and detect._top_first(b, a)
    c = dict(i_bond=above, atoms=set(range(3)), attach=9)
    assert detect._top_first(c, a) and not detect._top_first(a, c)
    assert detect._top_first(dict(i_bond=1.0, atoms={1}, attach=9), dict(i_bond=1.1, atoms={1}, attach=0))


def periodicities(path):
    s = find_rotors(path, folds=None)
    return {(c.group, c.frame_atom): (c.frame_symmetry, c.periodicity) for c in s.candidates+s.other_folds}


@pytest.mark.parametrize('path,expected', [
    ('tests/data/phenol_rs_larsen1979.xyz', {('OH', 0): (2, 2)}),
    ('tests/data/rotors/toluene.xyz', {('CH3', 0): (2, 6)}),
    ('tests/data/rotors/nitromethane.xyz', {('CH3', 1): (2, 6)}),
    ('tests/data/rotors/sf5-benzene.xyz', {('SF5', 0): (2, 4)}),
    ('tests/data/rotors/ch3sf5.xyz', {('CH3', 1): (4, 12)}),
    ('tests/data/rotors/methyl-formate.xyz', {('CH3', 2): (1, 3)}),
    ('tests/golden/35dma/35dma_b3lypd3bj_6311ppgdp.xyz', {('CH3', 2): (1, 3), ('CH3', 4): (1, 3), ('CH3', 8): (1, 3)}),
    ('tests/golden/4mnp/4mnp1_mp2.xyz', {('CH3', 3): (1, 3), ('NO2', 1): (1, 2), ('OH', 0): (1, 1)}),
])
def test_periodicity_estimate_uses_the_frame_axis(path, expected):
    assert periodicities(os.path.join(ROOT, path)) == expected


def test_frame_axis_must_follow_the_top_axis(tmp_path):
    # toluene with the ring tilted 8 degrees about an in-plane axis: the frame's principal axis
    # nearest the top axis is then more than 5 degrees from it, so the frame gives no fold
    from rotmoments.symmetry import rotate
    syms, xyz = read_xyz(rot('toluene.xyz'))
    xyz = np.array(xyz)
    ring = [i for i in range(len(syms)) if i not in (6, 7, 8, 9)]
    xyz[ring] = rotate(xyz[ring], np.array([0.0, 0.0, 1.0]), xyz[0], np.radians(8.0))
    path = write_xyz(tmp_path / 'tilted.xyz', syms, xyz)
    assert periodicities(path) == {('CH3', 0): (1, 3)}


def test_tellurol_top_is_listed(tmp_path):
    # gauche CH3CH2TeH built from ideal internal coordinates: C-C 1.53, C-Te 2.14, Te-H 1.66 A
    tet = np.deg2rad(109.47)

    def place(a, b, c, r, ang, tors):
        bc = (c - b) / np.linalg.norm(c - b)
        n = np.cross(b - a, bc)
        n /= np.linalg.norm(n)
        m = np.cross(n, bc)
        d = np.array([-np.cos(ang), np.sin(ang)*np.cos(tors), np.sin(ang)*np.sin(tors)])
        return c + r*(d[0]*bc + d[1]*m + d[2]*n)

    c1, c2 = np.array([0., 0, 0]), np.array([1.53, 0, 0])
    te = c2 + 2.14*np.array([np.cos(np.pi - tet), np.sin(np.pi - tet), 0])
    h = place(c1, c2, te, 1.66, np.deg2rad(95), np.deg2rad(60))
    xyz, sym = [c1, c2, te, h], ['C', 'C', 'Te', 'H']
    for t in (60, 180, 300):
        xyz.append(place(te, c2, c1, 1.09, tet, np.deg2rad(t)))
        sym.append('H')
    for t in (120, 240):
        xyz.append(place(te, c1, c2, 1.09, tet, np.deg2rad(t)))
        sym.append('H')
    path = write_xyz(tmp_path / 'etsh.xyz', sym, np.array(xyz))
    s = find_rotors(path, folds=None)
    assert tops(s) == {(2, 3), (0, 4, 5, 6)}
    te_top = [c for c in s.candidates if c.atoms == (2, 3)][0]
    assert (te_top.group, te_top.symmetry_number, te_top.axis_definition) == ('TeH', 1, 'com-frame')
    assert te_top.type == 'tellanyl'
