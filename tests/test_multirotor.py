"""Several internal rotors: per-rotor values equal the one-rotor goldens, the
torsional coupling matches an independent finite-difference metric and XIAM's
symmetric-top model for principal axes, and invalid rotor sets are rejected."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

import rotmoments
from conftest import ROOT, calc, random_rotation, read_xyz, write_xyz
from rotmoments import (Atom, Result, amuMHz, compute, from_json, moments_calc, read_csv, rotor_kinetics, to_json,
                        to_record, write_csv)
from rotmoments.rotor import torsion_displacements
from rotmoments.tidy import param_info

DMSE = ROOT / 'tests' / 'golden' / 'dmse' / 'dmse_rs.xyz'
TOPS = [[1, 2, 3, 4], [5, 6, 7, 8]]


def methyl(c_pos, axis, phase=0.3, d_ch=1.09, ang_hcx=109.5):
    """Ideal C3v methyl hydrogens around `axis`, pointing away from the frame."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    u = np.cross(axis, [0.3, 0.5, 0.8])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    t = np.radians(180 - ang_hcx)
    return [c_pos + d_ch * (np.cos(t) * axis + np.sin(t) * (np.cos(phi) * u + np.sin(phi) * v))
            for phi in (phase + 2 * np.pi * k / 3 for k in range(3))]


@pytest.fixture
def three_tops(tmp_path):
    """Three methyls on a bent, asymmetric three-carbon frame. Rotors are
    [3,4,5,6], [7,8,9,10] and [11,12,13,14]."""
    frame = np.array([[0.0, 0.0, 0.0], [1.45, 0.3, 0.2], [2.2, 1.5, -0.3]])
    dirs = [np.array([-1.0, 0.4, 0.6]), np.array([0.2, -1.0, 0.5]), np.array([0.8, 0.5, -1.0])]
    syms, xyz = ['C'] * 3, list(frame)
    for k, (f, d) in enumerate(zip(frame, dirs)):
        c = f + 1.5 * d / np.linalg.norm(d)
        syms += ['C', 'H', 'H', 'H']
        xyz += [c, *methyl(c, d, phase=0.3 + 0.7 * k)]
    path = write_xyz(tmp_path / 'three.xyz', syms, xyz)
    return path, [[3, 4, 5, 6], [7, 8, 9, 10], [11, 12, 13, 14]]


def fd_metric(result, tops):
    """F (MHz) and rho of the torsions from the kinetic metric of
    (translations, rotations, torsions) by central finite differences of the
    geometry maps, with no center-of-mass correction and no Schur algebra."""
    r0, m = result.pas_coords, result.masses

    def geom(q):
        r = r0.copy()
        for (atoms, d, p), a in zip(tops, q[6:]):
            r[atoms] = (r[atoms] - p) @ Rotation.from_rotvec(a * d).as_matrix().T + p
        return r @ Rotation.from_rotvec(q[3:6]).as_matrix().T + q[:3]

    n, h = 6 + len(tops), 1e-5
    D = []
    for a in range(n):
        e = np.zeros(n)
        e[a] = h
        D.append((geom(e) - geom(-e)) / (2 * h))
    g = np.array([[np.sum(m[:, None] * D[a] * D[b]) for b in range(n)] for a in range(n)])
    gi = np.linalg.inv(g)
    return amuMHz * gi[6:, 6:], -gi[3:6, 6:] @ np.linalg.inv(gi[6:, 6:])


def tops_of(result):
    return [(list(r.rotor_atoms), r.axis, r.axis_point) for r in result.rotors]


def momentum(result, k):
    """P_t = sum_i m_i d_ti, the momentum of top k per unit torsion."""
    r = result.rotors[k]
    atoms = list(r.rotor_atoms)
    d = np.cross(r.axis[None, :], result.pas_coords[atoms] - r.axis_point[None, :])
    return result.masses[atoms] @ d


# --- one-rotor behavior is unchanged -----------------------------------------

def test_two_rotor_dmse_rotor_values_are_bit_identical_to_one_rotor_goldens():
    rec = to_record(compute(str(DMSE), rotor_atoms=TOPS))
    for n in (1, 2):
        gold = read_csv(ROOT / 'tests' / 'golden' / 'dmse' / f'dmse-top{n}-moments.csv')
        for k, x in gold.values.items():
            if k.startswith('rotor1.'):
                assert rec.values[f'rotor{n}.' + k[len('rotor1.'):]] == x, (n, k)
    assert [r['atoms'] for r in rec.metadata['rotors']] == TOPS


def test_two_rotor_dmse_coupled_values():
    c = compute(str(DMSE), rotor_atoms=TOPS).coupling
    assert c.F[0, 0] == pytest.approx(166082.6188, abs=1e-3)
    assert c.F[1, 1] == pytest.approx(166082.6188, abs=1e-3)
    assert c.F[0, 1] == pytest.approx(-4987.0381, abs=1e-3)
    assert c.i_alpha[0, 0] == pytest.approx(3.246782, abs=1e-6)
    assert c.i_red[0, 0] == pytest.approx(3.045684, abs=1e-6)
    # the coupled F exceeds the frozen-partner F, and the diagonals agree with the rotors
    res = compute(str(DMSE), rotor_atoms=TOPS)
    for k, r in enumerate(res.rotors):
        assert c.F[k, k] > r.F
        assert c.i_alpha[k, k] == r.i_alpha
        assert c.i_red[k, k] == r.r * r.i_alpha


def test_one_rotor_forms_agree_and_have_no_coupling():
    flat = compute(str(DMSE), rotor_atoms=[1, 2, 3, 4])
    nested = compute(str(DMSE), rotor_atoms=[[1, 2, 3, 4]])
    arr = compute(str(DMSE), rotor_atoms=np.array([1, 2, 3, 4]))
    assert flat.coupling is None and nested.coupling is None and arr.coupling is None
    assert to_record(flat) == to_record(nested) == to_record(arr)
    assert flat.rotor is flat.rotors[0]
    assert not any(k.startswith('coupling.') for k in to_record(flat).values)
    assert compute(str(DMSE)).coupling is None


def test_result_rotor_raises_for_two_rotors():
    res = compute(str(DMSE), rotor_atoms=TOPS)
    assert len(res.rotors) == 2
    with pytest.raises(ValueError, match='Result.rotors'):
        res.rotor


def test_moments_calc_two_rotors_quiet(tmp_path):
    out = tmp_path / 'dmse.csv'
    df, figs, axes = moments_calc(str(DMSE), rotor_atoms=TOPS, quiet=True, noplots=True, outfile=str(out))
    assert figs == [] and axes == []
    assert df['unit']['coupling.F.1.2'] == 'MHz'
    assert df['value']['coupling.F.1.2'] == pytest.approx(-4987.0381, abs=1e-3)
    assert out.exists() and out.with_suffix('.json').exists()


# --- axis definitions per rotor ------------------------------------------------

def test_axis_definition_per_rotor():
    both = compute(str(DMSE), rotor_atoms=TOPS, rotor_axis_def='bond')
    assert [r.axis_definition for r in both.rotors] == ['bond', 'bond']
    mixed = compute(str(DMSE), rotor_atoms=TOPS, rotor_axis_def=['bond', 'principal'])
    assert [r.axis_definition for r in mixed.rotors] == ['bond', 'principal']
    assert [r.axis_definition_requested for r in mixed.rotors] == ['bond', 'principal']
    assert np.array_equal(mixed.rotors[0].axis, both.rotors[0].axis)
    auto = compute(str(DMSE), rotor_atoms=TOPS)
    assert [r.axis_definition for r in auto.rotors] == ['principal', 'principal']
    assert [r.axis_definition_requested for r in auto.rotors] == ['auto', 'auto']
    assert to_record(compute(str(DMSE), rotor_atoms=TOPS, rotor_axis_def=['auto', 'auto'])) == to_record(auto)


def test_axis_definition_list_of_one_for_one_rotor():
    a = compute(str(DMSE), rotor_atoms=[1, 2, 3, 4], rotor_axis_def=['bond'])
    b = compute(str(DMSE), rotor_atoms=[1, 2, 3, 4], rotor_axis_def='bond')
    assert to_record(a) == to_record(b)


# --- coupling physics ----------------------------------------------------------

@pytest.mark.parametrize('axis_def,iso', [
    ('principal', None), ('bond', None), ('com-frame', None),
    (['bond', 'principal'], None), (['com-frame', 'bond'], None),
    ('bond', {2: 2, 0: 77}),             # one CH2D top, 77Se
    ('principal', {2: 2, 6: 2}),         # both tops CH2D
])
def test_dmse_coupling_matches_finite_difference_metric(axis_def, iso):
    res = compute(str(DMSE), rotor_atoms=TOPS, rotor_axis_def=axis_def, isotopes=iso)
    F_fd, rho_fd = fd_metric(res, tops_of(res))
    assert np.max(np.abs(F_fd - res.coupling.F)) < 2e-5
    for k, r in enumerate(res.rotors):
        assert np.max(np.abs(rho_fd[:, k] - r.rho)) < 1e-9


def test_three_rotor_coupling_matches_finite_difference_metric(three_tops):
    path, rotors = three_tops
    res = compute(path, rotor_atoms=rotors, rotor_axis_def=['bond', 'principal', 'com-frame'])
    assert res.coupling.F.shape == (3, 3)
    F_fd, rho_fd = fd_metric(res, tops_of(res))
    assert np.max(np.abs(F_fd - res.coupling.F)) < 2e-5
    for k, r in enumerate(res.rotors):
        assert np.max(np.abs(rho_fd[:, k] - r.rho)) < 1e-9
    # off-diagonal coupling is not negligible for this geometry
    assert abs(res.coupling.F[0, 1]) > 1.0


def test_three_rotor_keys(three_tops):
    path, rotors = three_tops
    rec = to_record(compute(path, rotor_atoms=rotors))
    for name in ('F', 'F_xiam_model', 'I_red'):
        for i in (1, 2, 3):
            for j in range(i, 4):
                assert f'coupling.{name}.{i}.{j}' in rec.values
    assert 'coupling.I_alpha.2.3' in rec.values and 'coupling.I_alpha.2.2' not in rec.values
    assert 'rotor3.F' in rec.values and len(rec.metadata['rotors']) == 3


@pytest.mark.parametrize('iso', [None, {2: 2, 6: 2}])
def test_principal_axes_give_the_xiam_model_for_parent_tops(iso):
    res = compute(str(DMSE), rotor_atoms=TOPS, rotor_axis_def='principal', isotopes=iso)
    c = res.coupling
    if iso is None:
        assert np.max(np.abs(c.F - c.F_xiam_model) / np.abs(c.F)) < 1e-12
    else:
        # an isotopologue that moves a top's center of mass off the line breaks the model
        assert np.max(np.abs(c.F - c.F_xiam_model) / np.abs(c.F)) > 1e-3


def test_three_principal_tops_give_the_xiam_model(three_tops):
    path, rotors = three_tops
    c = compute(path, rotor_atoms=rotors).coupling
    assert np.max(np.abs(c.F - c.F_xiam_model) / np.abs(c.F)) < 1e-12


def test_xiam_model_differs_for_other_axes():
    c = compute(str(DMSE), rotor_atoms=TOPS, rotor_axis_def='com-frame').coupling
    assert abs(c.F[0, 1] / c.F_xiam_model[0, 1] - 1) > 0.05


@pytest.mark.parametrize('axis_def,iso', [('bond', None), ('principal', {2: 2, 6: 2}), ('principal', None)])
def test_k12_is_minus_p1_p2_over_m(axis_def, iso):
    res = compute(str(DMSE), rotor_atoms=TOPS, rotor_axis_def=axis_def, isotopes=iso)
    expect = -momentum(res, 0) @ momentum(res, 1) / np.sum(res.masses)
    assert res.coupling.i_alpha[0, 1] == pytest.approx(expect, rel=1e-9, abs=1e-12)
    if axis_def == 'bond':
        assert abs(expect) > 1e-6
    if iso is None and axis_def == 'principal':
        assert abs(res.coupling.i_alpha[0, 1]) < 1e-12


def test_coupling_inertias_match_finite_difference_displacements():
    """I_alpha and K_12 from central differences of the rotated geometry, with
    the center-of-mass drift removed, not from the displacement formula."""
    res = compute(str(DMSE), rotor_atoms=TOPS, rotor_axis_def='bond')
    r0, m, h = res.pas_coords, res.masses, 1e-6
    u = []
    for atoms, d, p in tops_of(res):
        def turned(a):
            r = r0.copy()
            r[atoms] = (r[atoms] - p) @ Rotation.from_rotvec(a * d).as_matrix().T + p
            return r
        du = (turned(h) - turned(-h)) / (2 * h)
        u.append(du - (m @ du) / m.sum())
    K = np.array([[np.sum(m[:, None] * u[i] * u[j]) for j in range(2)] for i in range(2)])
    assert K[0, 1] != 0 and abs(K[0, 1]) > 1e-6
    assert np.allclose(K, res.coupling.i_alpha, rtol=1e-8, atol=1e-9)


def test_xiam_model_f12_for_com_frame_axes():
    # the value XIAM echoes for this deck (GHz to 9 places, with its own constants)
    c = compute(str(DMSE), rotor_atoms=TOPS, rotor_axis_def='com-frame').coupling
    assert c.F_xiam_model[0, 1] == pytest.approx(-3619.106939, abs=1e-5)


# --- invariance ----------------------------------------------------------------

def coupling_values(res):
    rec = to_record(res)
    keys = [k for k in rec.values if k.startswith('coupling.')]
    keys += [f'rotor{n}.{q}' for n in range(1, len(res.rotors) + 1) for q in ('F', 'I_alpha', 'rho', 'r')]
    return {k: rec.values[k] for k in keys}


def test_invariant_to_rigid_rotation_and_translation(tmp_path, rng, three_tops):
    path, rotors = three_tops
    syms, xyz = read_xyz(path)
    moved = write_xyz(tmp_path / 'moved.xyz', syms, xyz @ random_rotation(rng).T + np.array([1.3, -2.1, 0.7]))
    defs = ['bond', 'principal', 'com-frame']
    a = coupling_values(compute(path, rotor_atoms=rotors, rotor_axis_def=defs))
    b = coupling_values(compute(moved, rotor_atoms=rotors, rotor_axis_def=defs))
    assert a.keys() == b.keys()
    for k in a:
        assert b[k] == pytest.approx(a[k], rel=1e-8, abs=1e-8), k


def test_dmse_invariant_to_rigid_motion(tmp_path, rng):
    syms, xyz = read_xyz(DMSE)
    moved = write_xyz(tmp_path / 'moved.xyz', syms, xyz @ random_rotation(rng).T + np.array([5.0, 0.5, -3.0]))
    a = coupling_values(compute(str(DMSE), rotor_atoms=TOPS, rotor_axis_def='bond'))
    b = coupling_values(compute(moved, rotor_atoms=TOPS, rotor_axis_def='bond'))
    for k in a:
        assert b[k] == pytest.approx(a[k], rel=1e-8, abs=1e-8), k


def test_rotor_order_permutes_the_matrices(three_tops):
    path, rotors = three_tops
    defs = ['bond', 'principal', 'com-frame']
    ref = compute(path, rotor_atoms=rotors, rotor_axis_def=defs)
    p = [2, 0, 1]
    got = compute(path, rotor_atoms=[rotors[i] for i in p], rotor_axis_def=[defs[i] for i in p])
    ix = np.ix_(p, p)
    for name in ('F', 'F_xiam_model', 'i_red', 'i_alpha'):
        assert np.allclose(getattr(got.coupling, name), getattr(ref.coupling, name)[ix], rtol=1e-12, atol=1e-12), name
    for k, i in enumerate(p):
        assert got.rotors[k].F == ref.rotors[i].F
        assert np.array_equal(got.rotors[k].rho, ref.rotors[i].rho)


# --- output --------------------------------------------------------------------

def test_two_rotor_json_and_csv_round_trip_exactly(tmp_path):
    res = compute(str(DMSE), rotor_atoms=TOPS, rotor_axis_def=['bond', 'principal'])
    rec = to_record(res)
    write_csv(res, tmp_path / 'r.csv')
    to_json(res, tmp_path / 'r.json')
    assert read_csv(tmp_path / 'r.csv') == rec
    assert from_json(tmp_path / 'r.json') == rec
    assert rec.metadata['rotors'][1]['axis_definition'] == 'principal'


def test_coupling_key_registry():
    assert param_info('coupling.F.1.2')[0] == 'MHz'
    assert param_info('coupling.F_xiam_model.2.2')[0] == 'MHz'
    assert param_info('coupling.I_red.1.3')[0] == 'amu A^2'
    assert param_info('coupling.I_alpha.1.2')[0] == 'amu A^2'
    for bad in ('coupling.F.2.1', 'coupling.F.0.1', 'coupling.I_alpha.1.1', 'coupling.G.1.2', 'coupling.F.1'):
        with pytest.raises(KeyError):
            param_info(bad)


def test_batch_of_two_rotor_isotopologues_shares_the_rotor_list():
    recs = [to_record(compute(str(DMSE), rotor_atoms=TOPS, isotopes=iso)) for iso in (None, {0: 77})]
    tab = rotmoments.batch_table(recs)
    assert 'coupling.F.1.2' in tab.index
    assert tab.attrs['metadata']['rotors'] == recs[0].metadata['rotors']


# --- errors --------------------------------------------------------------------

def test_overlapping_rotors_raise():
    with pytest.raises(ValueError, match=r'Rotors 1 and 2 share atoms \[4\]'):
        compute(str(DMSE), rotor_atoms=[[1, 2, 3, 4], [4, 5, 6, 7]])


def test_nested_rotors_raise():
    with pytest.raises(ValueError, match='Rotors 1 and 2 are nested'):
        compute(str(DMSE), rotor_atoms=[[1, 2, 3, 4], [1, 2]])
    with pytest.raises(ValueError, match='Rotors 1 and 2 are nested'):
        compute(str(DMSE), rotor_atoms=[[2, 3], [1, 2, 3, 4]])


def test_rotor_attached_to_another_rotor_raises():
    # rotor 2 starts at H3, which is bonded to C1 of rotor 1 and not to the frame
    with pytest.raises(ValueError, match=r'Rotor 1: .*found 3: C1-Se0, C1-H3 \(rotor 2\), C1-H4 \(rotor 2\)'):
        compute(str(DMSE), rotor_atoms=[[1, 2], [3, 4]])


def test_no_frame_raises():
    with pytest.raises(ValueError, match='frame needs at least one atom'):
        compute(str(DMSE), rotor_atoms=[[0, 1, 2, 3, 4], [5, 6, 7, 8]])


def write_dimethylacetylene(tmp_path, noise=0.0, bend=0.0, seed=1):
    """Dimethylacetylene on the z axis: both methyls on the C-C triple-bond line,
    with no frame inertia about it unless the frame is perturbed. Atoms 1 and 2
    are the frame carbons; rotors are [0,4,5,6] and [3,7,8,9]."""
    syms = ['C', 'C', 'C', 'C'] + ['H'] * 6
    xyz = [[0, 0, -2.06], [0, 0, -0.6], [0, 0, 0.6], [0, 0, 2.06]]
    xyz += methyl(np.array(xyz[0]), [0, 0, -1.0], phase=0.0) + methyl(np.array(xyz[3]), [0, 0, 1.0], phase=0.4)
    xyz = np.array(xyz)
    xyz[2, 0] += bend
    xyz += noise * np.random.default_rng(seed).normal(size=xyz.shape)
    return write_xyz(tmp_path / 'dma.xyz', syms, xyz)


@pytest.mark.parametrize('noise,bend', [(0.0, 0.0), (1e-6, 0.0), (1e-4, 0.0), (0.0, 1e-3)])
def test_singular_torsion_matrix_raises(tmp_path, noise, bend):
    path = write_dimethylacetylene(tmp_path, noise, bend)
    with pytest.raises(ValueError, match='smallest normalized eigenvalue is'):
        compute(path, rotor_atoms=[[0, 4, 5, 6], [3, 7, 8, 9]])
    # each methyl alone sees the other as part of the frame
    assert compute(path, rotor_atoms=[0, 4, 5, 6]).rotor.r > 0.4


def test_singular_message_gives_the_value(tmp_path):
    path = write_dimethylacetylene(tmp_path, bend=1e-3)
    with pytest.raises(ValueError, match=r'eigenvalue is [0-9.e+-]+ \(below 0.001\)'):
        compute(path, rotor_atoms=[[0, 4, 5, 6], [3, 7, 8, 9]])


def test_one_rotor_methylacetylene_raises(tmp_path):
    # CH3-C#C-H: no frame inertia about the rotor axis
    syms = ['C', 'C', 'C', 'H'] + ['H'] * 3
    xyz = [[0, 0, -2.06], [0, 0, -0.6], [0, 0, 0.6], [0, 0, 1.66]]
    xyz += methyl(np.array(xyz[0]), [0, 0, -1.0], phase=0.0)
    path = write_xyz(tmp_path / 'mea.xyz', syms, xyz)
    with pytest.raises(ValueError, match=r'I_red/I_alpha = [0-9.e+-]+ \(below 0.001\)'):
        compute(path, rotor_atoms=[0, 4, 5, 6])


def test_real_rotors_pass_the_degeneracy_check(three_tops):
    res = compute(str(DMSE), rotor_atoms=TOPS)
    lam = np.linalg.eigvalsh(res.coupling.i_red / np.sqrt(np.outer(np.diag(res.coupling.i_alpha),
                                                                   np.diag(res.coupling.i_alpha))))
    assert lam[0] > 0.9
    four = ROOT / 'tests' / 'golden' / '4mnp' / '4mnp1_mp2.xyz'
    res = compute(str(four), rotor_atoms=[[8, 13, 14, 15], [6, 11], [7, 9, 10]])
    assert min(r.r for r in res.rotors) > 0.5
    path, rotors = three_tops
    assert compute(path, rotor_atoms=rotors).coupling.F.shape == (3, 3)


# --- rotor bonding -------------------------------------------------------------

@pytest.mark.parametrize('rotors,match', [
    ([[1, 2, 3, 4], [5, 6]], r'Rotor 2: .*exactly one bond.*found 3: C5-Se0, C5-H7, C5-H8'),
    ([5, 6], r'exactly one bond.*found 3: C5-Se0, C5-H7, C5-H8'),
    ([1, 2, 3], r'exactly one bond.*found 2: C1-Se0, C1-H4'),
])
def test_incomplete_rotor_raises(rotors, match):
    with pytest.raises(ValueError, match=match):
        compute(str(DMSE), rotor_atoms=rotors)


def test_rotor_closed_into_a_ring_raises(tmp_path):
    # a ring: the rotor is bonded to the frame at both ends
    syms = ['C', 'C', 'C', 'C', 'H', 'H']
    xyz = [[0, 0, 0], [1.5, 0, 0], [1.5, 1.5, 0], [0, 1.5, 0], [-0.5, -0.5, 0.8], [2.0, -0.5, -0.8]]
    path = write_xyz(tmp_path / 'ring.xyz', syms, xyz)
    with pytest.raises(ValueError, match='exactly one bond'):
        compute(path, rotor_atoms=[1, 2])


def test_rotor_bonded_to_frame_through_a_non_first_atom_raises():
    # the first atom C1 is not the only atom bonded to the frame: H2 is bonded to H6 of the frame
    with pytest.raises(ValueError, match='exactly one bond'):
        compute(str(DMSE), rotor_atoms=[[1, 2, 3, 4], [5, 6, 7, 8]][:1] + [[5, 8, 7]])


@pytest.mark.parametrize('rotors', [[6], [[1, 2, 3, 4], [5]], [[1], [5, 6, 7, 8]]])
def test_rotor_with_fewer_than_two_atoms_raises(rotors):
    with pytest.raises(ValueError, match='at least 2 atoms'):
        compute(str(DMSE), rotor_atoms=rotors)


# --- input handling ------------------------------------------------------------

def test_rotor_axis_def_none_raises():
    with pytest.raises(ValueError, match='auto, com-frame, bond, principal, centroid, normal'):
        compute(str(DMSE), rotor_atoms=[1, 2, 3, 4], rotor_axis_def=None)
    with pytest.raises(ValueError, match='auto, com-frame'):
        compute(str(DMSE), rotor_atoms=TOPS, rotor_axis_def=['bond', None])


@pytest.mark.parametrize('rotors', [{1, 2, 3, 4}, frozenset([1, 2, 3, 4]), {1: 0, 2: 0, 3: 0, 4: 0},
                                    [{1, 2, 3, 4}, {5, 6, 7, 8}], [[1, 2, 3, 4], {5, 6, 7, 8}]])
def test_unordered_rotor_containers_raise(rotors):
    with pytest.raises(TypeError, match='ordered|set or dict'):
        compute(str(DMSE), rotor_atoms=rotors)


def test_any_ordered_sequence_is_accepted():
    ref = to_record(compute(str(DMSE), rotor_atoms=TOPS))
    assert to_record(compute(str(DMSE), rotor_atoms=[range(1, 5), range(5, 9)])) == ref
    assert to_record(compute(str(DMSE), rotor_atoms=((1, 2, 3, 4), np.array([5, 6, 7, 8])))) == ref
    assert to_record(compute(str(DMSE), rotor_atoms=np.array(TOPS))) == ref
    one = to_record(compute(str(DMSE), rotor_atoms=[1, 2, 3, 4]))
    assert to_record(compute(str(DMSE), rotor_atoms=range(1, 5))) == one


def test_printed_report_with_two_rotors_raises_before_output(tmp_path, capsys):
    out = tmp_path / 'x.csv'
    with pytest.raises(ValueError, match='printed report supports one rotor; pass quiet=True'):
        moments_calc(str(DMSE), rotor_atoms=TOPS, noplots=True, outfile=str(out))
    assert capsys.readouterr().out == ''
    assert not out.exists()


def test_wrong_length_axis_definition_raises():
    with pytest.raises(ValueError, match='3 entries for 2 rotors'):
        compute(str(DMSE), rotor_atoms=TOPS, rotor_axis_def=['bond', 'bond', 'bond'])
    with pytest.raises(ValueError, match='1 entries for 2 rotors'):
        compute(str(DMSE), rotor_atoms=TOPS, rotor_axis_def=['bond'])
    with pytest.raises(ValueError, match='2 entries for 1 rotor'):
        compute(str(DMSE), rotor_atoms=[1, 2, 3, 4], rotor_axis_def=['bond', 'bond'])


def test_unavailable_axis_definition_names_the_rotor():
    with pytest.raises(ValueError, match="Rotor 2: Rotor axis definition 'bogus'"):
        compute(str(DMSE), rotor_atoms=TOPS, rotor_axis_def=['bond', 'bogus'])


def test_per_rotor_checks_name_the_rotor():
    with pytest.raises(ValueError, match='Rotor 2: Rotor atom indices must be unique; repeated: \\[6\\]'):
        compute(str(DMSE), rotor_atoms=[[1, 2, 3, 4], [5, 6, 6, 7]])
    with pytest.raises(ValueError, match='Rotor 2: Rotor atom index out of range: 9 '):
        compute(str(DMSE), rotor_atoms=[[1, 2, 3, 4], [5, 6, 7, 9]])
    with pytest.raises(ValueError, match='Rotor 2: The first rotor atom .* must be the rotor atom'):
        compute(str(DMSE), rotor_atoms=[[1, 2, 3, 4], [6, 5, 7, 8]])
    with pytest.raises(ValueError, match='Rotor 1: Rotor atoms .* not bonded to the rest of the rotor'):
        compute(str(DMSE), rotor_atoms=[[1, 2, 3, 6], [5, 7, 8]])


def test_rotor_atoms_type_errors():
    with pytest.raises(TypeError):
        compute(str(DMSE), rotor_atoms=[1, [2, 3]])
    with pytest.raises(TypeError):
        compute(str(DMSE), rotor_atoms=[1.0, 2.0, 3.0, 4.0])
    with pytest.raises(TypeError):
        compute(str(DMSE), rotor_atoms=[[1, 2, 3, 4], [5.5, 6, 7, 8]])
    with pytest.raises(TypeError):
        compute(str(DMSE), rotor_atoms=[True, False])
    with pytest.raises(ValueError):
        compute(str(DMSE), rotor_atoms=[])
