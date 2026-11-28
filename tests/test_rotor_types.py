"""The rotor-type table: patterns on the bond graph, geometries, invariance, and the record and report."""
import os

import numpy as np
import pytest

from rotmoments import compute, to_record
from rotmoments.cli import main
from rotmoments.detect import find_rotors
from rotmoments.geometry import read_geometry
from rotmoments.rotortypes import PATTERNS, UNMATCHED, match_rotor_type, unmatched_axis

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, 'data', 'rotors')


def build(spec, frame='C'):
    """(symbols, adjacency, group atoms, attached atom, frame atom) of a group spec: (element, [substituents]),
    a substituent being a bare element string (a terminal atom) or another spec. Atom 0 is the frame atom
    and atom 1 the attached atom."""
    syms, edges = [frame, spec[0]], [(0, 1)]

    def add(parent, sub):
        if isinstance(sub, str):
            syms.append(sub)
            edges.append((parent, len(syms)-1))
            return
        syms.append(sub[0])
        me = len(syms)-1
        edges.append((parent, me))
        for s in sub[1]:
            add(me, s)

    for s in spec[1]:
        add(1, s)
    adj = [[] for _ in syms]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    return syms, adj, set(range(1, len(syms))), 1, 0


def match(spec, frame='C'):
    syms, adj, atoms, attach, fr = build(spec, frame)
    return match_rotor_type(syms, adj, atoms, attach, fr)


def x3(c, x):
    return (c, [x]*3)


POSITIVE = [
    # spec, type, nominal sigma, auto axis
    (x3('C', 'H'), 'methyl', 3, 'principal'),
    (x3('C', 'F'), 'trifluoromethyl', 3, 'principal'),
    (x3('C', 'Cl'), 'trichloromethyl', 3, 'principal'),
    (x3('Si', 'H'), 'silyl', 3, 'principal'),
    (x3('Ge', 'H'), 'germyl', 3, 'principal'),
    (x3('Sn', 'H'), 'stannyl', 3, 'principal'),
    (x3('Si', 'F'), 'trifluorosilyl', 3, 'principal'),
    (x3('N', 'H'), 'ammonio', 3, 'principal'),
    (x3('B', 'H'), 'boranyl', 3, 'principal'),
    (('C', [x3('C', 'H')]*3), 'tert-butyl', 3, 'principal'),
    (('S', ['F']*5), 'pentafluorosulfanyl', 4, 'principal'),
    (('N', ['O']*2), 'nitro', 2, 'com-frame'),
    (('O', ['H']), 'hydroxyl', 1, 'com-frame'),
    (('S', ['H']), 'sulfanyl', 1, 'com-frame'),
    (('Se', ['H']), 'selanyl', 1, 'com-frame'),
    (('Te', ['H']), 'tellanyl', 1, 'com-frame'),
]
NEGATIVE = {
    'CBr3': x3('C', 'Br'), 'CI3': x3('C', 'I'),
    'SiMe3': ('Si', [x3('C', 'H')]*3), 'GeMe3': ('Ge', [x3('C', 'H')]*3), 'SnMe3': ('Sn', [x3('C', 'H')]*3),
    'SiCl3': x3('Si', 'Cl'), 'GeF3': x3('Ge', 'F'), 'SnCl3': x3('Sn', 'Cl'), 'SiH2Cl': ('Si', ['H', 'H', 'Cl']),
    'BF2': ('B', ['F']*2), 'BH2': ('B', ['H']*2), 'BCl2': ('B', ['Cl']*2), 'BHF': ('B', ['H', 'F']),
    'NH2': ('N', ['H']*2), 'PH2': ('P', ['H']*2), 'AsH2': ('As', ['H']*2),
    'CHO': ('C', ['O', 'H']), 'acetyl': ('C', ['O', x3('C', 'H')]), 'vinyl': ('C', ['H', ('C', ['H', 'H'])]),
    'ethyl': ('C', ['H', 'H', x3('C', 'H')]), 'CH3O': ('O', [x3('C', 'H')]),
    'CH2F': ('C', ['H', 'H', 'F']), 'CHF2': ('C', ['H', 'F', 'F']), 'CH2Cl': ('C', ['H', 'H', 'Cl']),
    'CHCl2': ('C', ['H', 'Cl', 'Cl']), 'CCl2F': ('C', ['Cl', 'Cl', 'F']),
    'C(CF3)3': ('C', [x3('C', 'F')]*3), 'NMe3+': ('N', [x3('C', 'H')]*3),
    'SF4': ('S', ['F']*4), 'SF6': ('S', ['F']*6), 'NO3': ('N', ['O']*3), 'SO2': ('S', ['O']*2),
    'OOH': ('O', [('O', ['H'])]), 'isopropyl': ('C', ['H', x3('C', 'H'), x3('C', 'H')]),
}


@pytest.mark.parametrize('spec,name,sigma,axis', POSITIVE, ids=[p[1] for p in POSITIVE])
def test_every_type_matches_its_pattern(spec, name, sigma, axis):
    t = match(spec)
    assert (t.name, t.sigma, t.axis) == (name, sigma, axis)


def test_the_table_is_what_the_tests_cover():
    assert [(p[0], p[1], p[2]) for p in PATTERNS] == [(p[1], p[2], p[3]) for p in POSITIVE]


@pytest.mark.parametrize('name', sorted(NEGATIVE))
def test_groups_outside_the_table_match_no_type(name):
    assert match(NEGATIVE[name]) is None


@pytest.mark.parametrize('frame', ['C', 'N', 'O', 'S', 'Si', 'B', 'P'])
def test_the_frame_element_never_decides_the_type(frame):
    assert match(x3('C', 'H'), frame).name == 'methyl'
    assert match(('N', ['O']*2), frame).name == 'nitro'
    assert match(('O', ['H']), frame).name == 'hydroxyl'


def test_the_match_must_cover_the_group_exactly():
    syms, adj, atoms, attach, fr = build(x3('C', 'H'))
    assert match_rotor_type(syms, adj, atoms-{2}, attach, fr) is None
    assert match_rotor_type(syms, adj, atoms | {99}, attach, fr) is None
    # hydrogens bonded to each other are not a methyl (a broken frame)
    adj2 = [list(a) for a in adj]
    adj2[2].append(3)
    adj2[3].append(2)
    assert match_rotor_type(syms, adj2, atoms, attach, fr) is None
    # a hydrogen carrying a further atom is not a methyl hydrogen
    syms3, adj3 = syms+['C'], [list(a) for a in adj]+[[2]]
    adj3[2].append(len(syms))
    assert match_rotor_type(syms3, adj3, atoms | {len(syms)}, attach, fr) is None


def test_the_order_of_the_atom_set_does_not_matter():
    syms, adj, atoms, attach, fr = build(('S', ['F']*5))
    assert match_rotor_type(syms, adj, sorted(atoms, reverse=True), attach, fr).name == 'pentafluorosulfanyl'


def test_unmatched_axis_rule():
    assert [unmatched_axis(n) for n in (2, 3, 4, 10)] == ['com-frame', 'com-frame', 'bond', 'bond']


# ---- geometries ---------------------------------------------------------------------------------------

LISTED = [
    # file, type of the listed top, nominal sigma, axis
    ('toluene.xyz', 'methyl', 3, 'principal'),
    ('ph-ccl3.xyz', 'trichloromethyl', 3, 'principal'),
    ('trifluorotoluene.xyz', 'trifluoromethyl', 3, 'principal'),
    ('ph-sih3.xyz', 'silyl', 3, 'principal'),
    ('ph-geh3.xyz', 'germyl', 3, 'principal'),
    ('anilinium.xyz', 'ammonio', 3, 'principal'),
    ('ammonia-borane.xyz', 'ammonio', 3, 'principal'),
    ('sf5-benzene.xyz', 'pentafluorosulfanyl', 4, 'principal'),
    ('nitrobenzene.xyz', 'nitro', 2, 'com-frame'),
]


@pytest.mark.parametrize('name,rtype,sigma,axis', LISTED)
def test_listed_candidate_and_compute_agree_on_type_and_axis(name, rtype, sigma, axis):
    (c,) = find_rotors(os.path.join(DATA, name), folds=None).candidates
    assert (c.type, c.symmetry_number, c.axis_definition) == (rtype, sigma, axis)
    r = compute(os.path.join(DATA, name), rotor_atoms=list(c.atoms)).rotor
    assert (r.rotor_type, r.rotor_sigma, r.axis_definition) == (rtype, sigma, axis)


def test_tert_butyl_and_its_methyls_are_listed_together():
    s = find_rotors(os.path.join(DATA, 'tert-butylbenzene.xyz'), folds=None)
    assert sorted(c.type for c in s.candidates) == ['methyl', 'methyl', 'methyl', 'tert-butyl']


@pytest.mark.parametrize('name', ['ph-bf2.xyz', '4-phenylpyridine.xyz', '2-phenylpyridine.xyz',
                                  'pentafluorobiphenyl.xyz', '4-cyanobiphenyl.xyz', 'biphenyl.xyz',
                                  'aniline-tau0.xyz', 'aniline-tau42.xyz', 'benzaldehyde.xyz', 'styrene.xyz',
                                  'fulvene.xyz'])
def test_groups_of_no_type_and_aryl_groups_are_never_listed(name):
    assert find_rotors(os.path.join(DATA, name), folds=None).candidates == ()


def test_sime3_lists_its_methyls_and_not_the_group():
    s = find_rotors(os.path.join(DATA, 'ph-sime3.xyz'), folds=None)
    assert [c.type for c in s.candidates] == ['methyl']*3


def test_nh2_planarity_changes_nothing():
    for name in ('aniline-tau0.xyz', 'aniline-tau42.xyz'):
        path = os.path.join(DATA, name)
        s = find_rotors(path, folds=None)
        assert s.candidates == () and [r for _, r in s.rejected] == ['NH2 is not a supported rotor type']
        r = compute(path, rotor_atoms=[11, 12, 13]).rotor
        assert (r.rotor_type, r.axis_definition) == (UNMATCHED, 'com-frame')


def test_deuterated_methyl_is_a_methyl():
    g = read_geometry(os.path.join(DATA, 'toluene.xyz'))
    for iso in ({7: 2}, {7: 2, 8: 2}, {7: 2, 8: 2, 9: 2}):
        (c,) = find_rotors(g, isotopes=iso).candidates
        assert (c.type, c.symmetry_number, c.axis_definition) == ('methyl', 3, 'principal')
        r = compute(g, rotor_atoms=[6, 7, 8, 9], isotopes=iso).rotor
        assert (r.rotor_type, r.rotor_sigma, r.axis_definition) == ('methyl', 3, 'principal')


# ---- invariance ---------------------------------------------------------------------------------------

def read_xyz(name):
    lines = open(os.path.join(DATA, name)).read().splitlines()[2:]
    rows = [l.split() for l in lines if l.split()]
    return [r[0] for r in rows], np.array([[float(x) for x in r[1:4]] for r in rows])


@pytest.mark.parametrize('name', ['toluene.xyz', 'ph-ccl3.xyz', 'ammonia-borane.xyz', 'sf5-benzene.xyz',
                                  'nitrobenzene.xyz', 'ethanol.xyz', 'tert-butylbenzene.xyz', 'toluene-h-off20.xyz',
                                  'aniline-tau42.xyz', 'biphenyl.xyz', 'formic-acid.xyz'])
def test_types_axes_and_diagnostics_are_invariant_under_permutation_and_rotation(tmp_path, name):
    syms, xyz = read_xyz(name)
    ref = find_rotors(os.path.join(DATA, name), folds=None)
    for seed in (1, 2, 3):
        rng = np.random.default_rng(seed)
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        perm = rng.permutation(len(syms))
        new_of_old = {int(o): k for k, o in enumerate(perm)}
        path = tmp_path/f'p{seed}.xyz'
        path.write_text(f'{len(syms)}\npermuted\n'+''.join(
            f'{syms[o]} {r[0]:.10f} {r[1]:.10f} {r[2]:.10f}\n' for o, r in zip(perm, xyz[perm] @ q.T+[0.3, -1.0, 2.0])))
        got = find_rotors(str(path), folds=None)
        want = {(c.type, frozenset(new_of_old[a] for a in c.atoms)): c for c in ref.candidates}
        have = {(c.type, frozenset(c.atoms)): c for c in got.candidates}
        assert set(want) == set(have)
        for k, c in want.items():
            d = have[k]
            assert (d.axis_definition, d.symmetry_number) == (c.axis_definition, c.symmetry_number)
            assert d.symmetry_angle == pytest.approx(c.symmetry_angle, abs=1e-6)
        assert sorted(r for _, r in ref.rejected) == sorted(r for _, r in got.rejected)


@pytest.mark.parametrize('name,atoms,isotopes', [
    ('toluene.xyz', [6, 7, 8, 9], {6: 13, 7: 2}),
    ('sf5-benzene.xyz', [6, 7, 8, 9, 10, 11], {6: 34}),
    ('ethylbenzene.xyz', [6, 7, 8, 9, 10, 11, 12], {7: 13}),
    ('nitrobenzene.xyz', [6, 7, 8], {6: 15}),
])
def test_type_and_axis_are_independent_of_isotopes_and_atom_order(name, atoms, isotopes):
    path = os.path.join(DATA, name)
    if name == 'nitrobenzene.xyz':
        atoms = list(find_rotors(path, folds=(2,)).candidates[0].atoms)
        isotopes = {atoms[0]: 15}
    ref = compute(path, rotor_atoms=atoms).rotor
    shuffled = compute(path, rotor_atoms=[atoms[0], *atoms[1:][::-1]]).rotor
    iso = compute(path, rotor_atoms=atoms, isotopes=isotopes).rotor
    for r in (shuffled, iso):
        assert (r.rotor_type, r.rotor_sigma, r.axis_definition) == (ref.rotor_type, ref.rotor_sigma, ref.axis_definition)


# ---- record and report --------------------------------------------------------------------------------

def test_record_holds_the_type_of_every_rotor():
    dmse = os.path.join(HERE, 'golden', 'dmse', 'dmse_rs.xyz')
    m = to_record(compute(dmse, rotor_atoms=[[1, 2, 3, 4], [5, 6, 7, 8]])).metadata
    assert [r['type'] for r in m['rotors']] == ['methyl', 'methyl']
    m = to_record(compute(os.path.join(DATA, 'ethylbenzene.xyz'), rotor_atoms=[6, 7, 8, 9, 10, 11, 12])).metadata
    assert [r['type'] for r in m['rotors']] == ['unmatched']


def run(capsys, *args):
    main([*args, '-d', '-s'])
    return capsys.readouterr().out


def test_report_gives_one_type_line_per_rotor(capsys):
    out = run(capsys, os.path.join(DATA, 'toluene.xyz'), '-r', '6,7,8,9')
    assert out.count('Rotor type: ') == 1
    assert ('Rotor: atoms C6 H7 H8 H9 (frame atom C0)\n'
            'Rotor type: methyl (nominal symmetry number 3, auto axis principal)\n') in out
    out = run(capsys, os.path.join(DATA, 'ethylbenzene.xyz'), '-r', '6,7,8,9,10,11,12')
    assert 'Rotor type: unmatched (auto axis bond)\n' in out
    out = run(capsys, os.path.join(DATA, 'ethylbenzene.xyz'), '-r', '6,7,8,9,10,11,12', '-ra', 'principal')
    assert 'Rotor type: unmatched (auto axis bond)\n' in out and 'Rotor axis definition: principal' in out
    out = run(capsys, os.path.join(DATA, 'tert-butylbenzene.xyz'), '-r', '7,10,11,12', '-r', '8,13,14,15')
    assert out.count('Rotor type: methyl') == 2
    assert 'Rotor 1: atoms' in out and 'Rotor 2: atoms' in out


def test_cli_prints_the_symmetry_warning_once_per_run(capsys):
    path = os.path.join(DATA, 'toluene-h-off20.xyz')
    main([path, '-r', '11,12,13,14', '-d', '-s', '-a', 'H'])
    err = capsys.readouterr().err
    assert err.count('warning: methyl deviates 20.6 deg from 3-fold symmetry; check the geometry') == 1


# ---- aryl: axis-only -----------------------------------------------------------------------------------

def ring(ortho=('H', 'H'), meta=('H', 'H'), para='H', n_para='C'):
    """(symbols, adjacency, group atoms, attached atom, frame atom) of a six-ring attached through ring atom 1
    to frame atom 0. ortho, meta: substituents of the ring atoms next to and two from the attachment; para: a
    terminal element, or 'CN' for a C#N chain, or 'CH3' for a methyl; n_para: the para ring atom's element."""
    syms = ['C', 'C', 'C', 'C', n_para, 'C', 'C']
    edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 1)]
    for atom, x in ((2, ortho[0]), (6, ortho[1]), (3, meta[0]), (5, meta[1])):
        if x is not None:
            syms.append(x)
            edges.append((atom, len(syms)-1))
    if n_para == 'C' and para is not None:
        if para == 'CN':
            syms += ['C', 'N']
            edges += [(4, len(syms)-2), (len(syms)-2, len(syms)-1)]
        elif para == 'CH3':
            syms += ['C', 'H', 'H', 'H']
            edges += [(4, len(syms)-4)]+[(len(syms)-4, len(syms)-i) for i in (1, 2, 3)]
        else:
            syms.append(para)
            edges.append((4, len(syms)-1))
    adj = [[] for _ in syms]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    return syms, adj, set(range(1, len(syms))), 1, 0


@pytest.mark.parametrize('kw', [
    {}, {'para': 'F'}, {'para': 'Cl'}, {'para': 'CN'}, {'ortho': ('F', 'F')}, {'meta': ('Cl', 'Cl')},
    {'ortho': ('F', 'F'), 'meta': ('F', 'F'), 'para': 'F'}, {'n_para': 'N', 'para': None}],
    ids=['phenyl', 'p-F', 'p-Cl', 'p-CN', '2,6-F2', '3,5-Cl2', 'C6F5', '4-pyridyl'])
def test_symmetric_aryl_matches(kw):
    syms, adj, atoms, attach, fr = ring(**kw)
    t = match_rotor_type(syms, adj, atoms, attach, fr)
    assert (t.name, t.sigma, t.axis) == ('aryl', 2, 'principal')
    assert match_rotor_type(syms, adj, atoms, attach, fr, detectable=True) is None


@pytest.mark.parametrize('kw', [
    {'ortho': ('F', 'H')}, {'meta': ('F', 'H')}, {'para': 'CH3'}, {'ortho': ('F', 'Cl')}, {'meta': ('H', None)},
    {'para': None}],
    ids=['o-F', 'm-F', 'p-tolyl', 'o-F,Cl', 'm-missing', 'p-missing-on-C'])
def test_asymmetric_or_unsupported_aryl_is_unmatched(kw):
    syms, adj, atoms, attach, fr = ring(**kw)
    assert match_rotor_type(syms, adj, atoms, attach, fr) is None


RINGS = [
    # file, ring atoms (attached atom first)
    ('biphenyl.xyz', list(range(11))),
    ('biphenyl.xyz', list(range(11, 22))),
    ('pentafluorobiphenyl.xyz', list(range(11, 22))),
    ('4-cyanobiphenyl.xyz', list(range(11, 23))),
    ('4-phenylpyridine.xyz', list(range(11, 21))),
    ('4-phenylpyridine.xyz', list(range(11))),
]


@pytest.mark.parametrize('name,atoms', RINGS)
def test_explicit_aryl_takes_the_principal_axis(name, atoms):
    path = os.path.join(DATA, name)
    r = compute(path, rotor_atoms=atoms).rotor
    assert (r.rotor_type, r.rotor_sigma, r.auto_axis_definition, r.axis_definition) == ('aryl', 2, 'principal', 'principal')
    assert r.axis_angles['bond'] == pytest.approx(0, abs=1e-3)
    rec = to_record(compute(path, rotor_atoms=atoms))
    assert rec.metadata['rotors'][0]['type'] == 'aryl'
    assert find_rotors(path, folds=None).candidates == ()


def test_the_unsymmetric_ring_of_2_phenylpyridine_is_unmatched():
    r = compute(os.path.join(DATA, '2-phenylpyridine.xyz'), rotor_atoms=list(range(11, 21))).rotor
    assert (r.rotor_type, r.axis_definition) == (UNMATCHED, 'bond')


def test_the_report_marks_aryl_as_not_auto_detected(capsys):
    main([os.path.join(DATA, 'biphenyl.xyz'), '-r', ','.join(map(str, range(11))), '-d'])
    assert 'Rotor type: aryl (nominal symmetry number 2, auto axis principal, not auto-detected)' in capsys.readouterr().out
