"""Limits and textbook cases checked against independent formulas."""
import numpy as np
import pytest

import moments
from conftest import DATA, ROOT, calc, get, values, write_xyz

M = {s: moments.Atom(s).mass for s in ('H', 'C', 'N', 'O', 'F', 'S', 'Ar')}
MHZ = moments.amuMHz        # B (MHz) = MHZ / I (amu A^2)


def methyl(c_pos, axis, d_ch=1.09, ang_hcx=109.5, phase=0.3):
    """Ideal C3v methyl: H positions around `axis` (pointing away from the frame)."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    u = np.cross(axis, [0.3, 0.5, 0.8])
    u /= np.linalg.norm(u)
    v = np.cross(axis, u)
    t = np.radians(180 - ang_hcx)
    hs = []
    for k in range(3):
        phi = phase + 2 * np.pi * k / 3
        hs.append(c_pos + d_ch * (np.cos(t) * axis + np.sin(t) * (np.cos(phi) * u + np.sin(phi) * v)))
    return hs


# --- limits -----------------------------------------------------------------

def test_linear_ocs():
    df = calc(DATA / 'ocs.xyz')
    z = np.array([0.0, 1.17, -1.57])
    m = np.array([M['C'], M['O'], M['S']])
    zc = z - (m @ z) / m.sum()
    I = m @ zc**2
    assert np.isclose(get(df, 'B', 'MHz'), MHZ / I, rtol=1e-10)
    assert np.isclose(get(df, 'C', 'MHz'), MHZ / I, rtol=1e-10)
    assert np.isclose(get(df, 'Paa', 'amu A^2'), I, rtol=1e-10)
    assert abs(get(df, 'Pbb', 'amu A^2')) < 1e-10
    assert abs(get(df, 'Pcc', 'amu A^2')) < 1e-10


def test_symmetric_top_ch3f(tmp_path):
    """Prolate symmetric top: B = C and A = hbar^2/2I from the H3 ring alone."""
    c = np.zeros(3)
    f_atom = np.array([0, 0, -1.382])
    hs = methyl(c, [0, 0, 1])
    path = write_xyz(tmp_path / 'ch3f.xyz', ['C', 'F', 'H', 'H', 'H'], [c, f_atom, *hs])
    df = calc(path)
    rperp = 1.09 * np.sin(np.radians(180 - 109.5))
    assert np.isclose(get(df, 'A', 'MHz'), MHZ / (3 * M['H'] * rperp**2), rtol=1e-10)
    assert np.isclose(get(df, 'B', 'MHz'), get(df, 'C', 'MHz'), rtol=1e-10)


def test_planar_inertial_defect():
    df = calc(DATA / 'phenol_rs_larsen1979.xyz')
    assert abs(get(df, 'Delta', 'amu A^2')) < 1e-9
    assert abs(get(df, 'Pcc', 'amu A^2')) < 1e-9


# --- rotor kinetics -----------------------------------------------------------

def ch3cf3(tmp_path):
    """CH3-CF3 along z: a symmetric top with its methyl on the a axis."""
    c1 = np.array([0, 0, 0.0])
    c2 = np.array([0, 0, 1.53])
    hs = methyl(c1, [0, 0, -1])
    fs = methyl(c2, [0, 0, 1], d_ch=1.34, ang_hcx=111.0)
    return write_xyz(tmp_path / 'ch3cf3.xyz', ['C', 'H', 'H', 'H', 'C', 'F', 'F', 'F'],
                     [c1, *hs, c2, *fs])


def ring_moment(mass, d, ang):
    return 3 * mass * (d * np.sin(np.radians(180 - ang)))**2


@pytest.mark.parametrize('axis', ['auto', 'principal', 'com-frame', 'bond', 'centroid', 'normal'])
def test_symmetric_top_rotor_textbook(tmp_path, axis):
    """Methyl about the a axis of a symmetric top: rho = I_alpha/I_a and
    I_red = I_alpha*I_frame/(I_alpha+I_frame)."""
    path = ch3cf3(tmp_path)
    d = values(calc(path, rotor_atoms=[0, 1, 2, 3], rotor_axis_def=axis))
    i_alpha = ring_moment(M['H'], 1.09, 109.5)
    i_frame = ring_moment(M['F'], 1.34, 111.0)
    i_a = i_alpha + i_frame
    assert np.isclose(MHZ / d[('A', 'MHz')], i_a, rtol=1e-10)
    assert np.isclose(d[('I_alpha', 'amu A^2')], i_alpha, rtol=1e-10)
    assert np.isclose(abs(d[('lambda_a', '')]), 1.0, atol=1e-12)
    assert np.isclose(d[('rho', '')], i_alpha / i_a, rtol=1e-9)
    assert np.isclose(d[('r', '')], 1 - i_alpha / i_a, rtol=1e-9)
    assert np.isclose(d[('F0', 'MHz')], MHZ / i_alpha, rtol=1e-10)
    assert np.isclose(d[('F', 'MHz')], MHZ * (i_alpha + i_frame) / (i_alpha * i_frame), rtol=1e-9)
    assert np.isclose(d[('F (XIAM model)', 'MHz')], d[('F', 'MHz')], rtol=1e-10)
    assert abs(d[('D_ab', 'MHz')]) < 1e-6 and abs(d[('D_ac', 'MHz')]) < 1e-6


def ch3x_top(tmp_path, tilt_deg=35.0):
    """Ideal C3v methyl on a planar, asymmetric frame, axis tilted from a."""
    t = np.radians(tilt_deg)
    axis = np.array([np.cos(t), np.sin(t), 0.0])
    c1 = np.zeros(3)
    c2 = -1.50 * axis
    o = c2 + 1.21 * np.array([np.cos(t + 2.1), np.sin(t + 2.1), 0])
    h = c2 + 1.10 * np.array([np.cos(t - 2.1), np.sin(t - 2.1), 0])
    hs = methyl(c1, axis)
    atoms = ['C', 'H', 'H', 'H', 'C', 'O', 'H']
    return write_xyz(tmp_path / 'ch3x.xyz', atoms, [c1, *hs, c2, o, h])


def test_symmetric_rotor_exact_equals_xiam_model(tmp_path):
    """For a C3v top about its C3 axis, L = I_alpha*lambda, so the exact rho
    equals the XIAM model rho_g = lambda_g I_alpha / I_g."""
    path = ch3x_top(tmp_path)
    d = values(calc(path, rotor_atoms=[0, 1, 2, 3], rotor_axis_def='principal'))
    assert d[('rho model angle', 'deg')] < 1e-6
    assert np.isclose(d[('F', 'MHz')], d[('F (XIAM model)', 'MHz')], rtol=1e-10)
    lam = np.array([d[('lambda_a', '')], d[('lambda_b', '')], d[('lambda_c', '')]])
    rho = np.array([d[('rho_a', '')], d[('rho_b', '')], d[('rho_c', '')]])
    pmoi = MHZ / np.array([d[('A', 'MHz')], d[('B', 'MHz')], d[('C', 'MHz')]])
    i_alpha = d[('I_alpha', 'amu A^2')]
    assert np.allclose(rho, lam * i_alpha / pmoi, rtol=1e-9, atol=1e-12)
    r = 1 - i_alpha * np.sum(lam**2 / pmoi)
    assert np.isclose(d[('r', '')], r, rtol=1e-10)
    assert np.isclose(d[('F', 'MHz')], MHZ / (r * i_alpha), rtol=1e-10)
    # principal, centroid and normal all coincide with the C3 axis here
    assert d[('angle(centroid)', 'deg')] < 1e-6
    assert d[('angle(normal)', 'deg')] < 1e-6


def test_ram_constants_preserve_tensor(tmp_path):
    """The RAM constants are a rotation of diag(A,B,C): trace and det survive,
    and rho lies along the RAM a axis."""
    d = values(calc(DATA / 'ac-ala-ome.xyz', rotor_atoms=[13, 14, 15, 16]))
    A, B, C = d[('A', 'MHz')], d[('B', 'MHz')], d[('C', 'MHz')]
    T = np.array([[d[('A_ram', 'MHz')], d[('D_ab', 'MHz')], d[('D_ac', 'MHz')]],
                  [d[('D_ab', 'MHz')], d[('B_ram', 'MHz')], d[('D_bc', 'MHz')]],
                  [d[('D_ac', 'MHz')], d[('D_bc', 'MHz')], d[('C_ram', 'MHz')]]])
    assert np.isclose(np.trace(T), A + B + C, rtol=1e-10)
    assert np.allclose(np.sort(np.linalg.eigvalsh(T)), np.sort([A, B, C]), rtol=1e-9)


def test_phenol_oh_od_ratio():
    """Parent-mass axis + exact kinetics give F(OD)/F(OH) = 0.5333
    (0.5331 required by the Larsen & Nicolaisen 1974 fits)."""
    f = DATA / 'phenol_rs_larsen1979.xyz'
    oh = get(calc(f, rotor_atoms=[6, 12]), 'F', 'MHz')
    od = get(calc(f, rotor_atoms=[6, 12], isotopes={12: 2}), 'F', 'MHz')
    assert np.isclose(od / oh, 0.5333, atol=1e-4)
    # regression value of the OH F with the default (com-frame) axis
    assert np.isclose(oh, 673090.417, rtol=1e-8)


def test_axis_isotope_independent():
    """The rotor axis line is built from parent masses: deuterating the methyl
    does not move the line, so its angle to the other definitions is unchanged."""
    f = DATA / 'acetaldehyde.xyz'
    d0 = values(calc(f, rotor_atoms=[1, 4, 5, 6]))
    d1 = values(calc(f, rotor_atoms=[1, 4, 5, 6], isotopes={4: 2, 1: 13}))
    for k in d0:
        if k[0].startswith('angle('):
            assert np.isclose(d0[k], d1[k], rtol=1e-10), k


# --- XIAM angles --------------------------------------------------------------

REPS = {'Ir': [1, 2, 0], 'IIr': [2, 0, 1], 'IIIr': [0, 1, 2],
        'Il': [2, 1, 0], 'IIl': [0, 2, 1], 'IIIl': [1, 0, 2]}


@pytest.mark.parametrize('fname,rotor', [('ac-ala-ome.xyz', [13, 14, 15, 16]),
                                         ('acetaldehyde.xyz', [1, 4, 5, 6]),
                                         ('phenol_rs_larsen1979.xyz', [6, 12])])
def test_xiam_angles_rebuild_vectors(fname, rotor):
    d = values(calc(DATA / fname, rotor_atoms=rotor))
    lam = np.array([d[('lambda_a', '')], d[('lambda_b', '')], d[('lambda_c', '')]])
    pmoi = MHZ / np.array([d[('A', 'MHz')], d[('B', 'MHz')], d[('C', 'MHz')]])
    rho_sym = lam * d[('I_alpha', 'amu A^2')] / pmoi
    rho_sym /= np.linalg.norm(rho_sym)
    for rep, ax in REPS.items():
        de, ep = d[(f'd{rep}', 'rad')], d[(f'e{rep}', 'rad')]
        be, ga = d[(f'b{rep}', 'rad')], d[(f'g{rep}', 'rad')]
        assert np.allclose([np.sin(de) * np.cos(ep), np.sin(de) * np.sin(ep), np.cos(de)],
                           lam[ax], atol=1e-9), rep
        assert np.allclose([np.sin(be) * np.cos(ga), np.sin(be) * np.sin(ga), np.cos(be)],
                           rho_sym[ax], atol=1e-9), rep
        assert np.isclose(np.degrees(de), d[(f'd{rep}', 'deg')])


def test_xiam_rotational_constants():
    d = values(calc(DATA / 'acetaldehyde.xyz', rotor_atoms=[1, 4, 5, 6]))
    rc = np.array([d[('A', 'MHz')], d[('B', 'MHz')], d[('C', 'MHz')]]) / 1000
    for rep, ax in REPS.items():
        x, y, z = rc[ax]
        assert np.isclose(d[(f'BJ{rep}', 'GHz')], (x + y) / 2)
        assert np.isclose(d[(f'BK{rep}', 'GHz')], z - (x + y) / 2)
        assert np.isclose(d[(f'B-{rep}', 'GHz')], (x - y) / 2)


# --- error checks -------------------------------------------------------------

def test_rotor_order_error():
    with pytest.raises(ValueError, match='must be the rotor atom'):
        calc(DATA / 'phenol_rs_larsen1979.xyz', rotor_atoms=[12, 6])


def test_rotor_axis_not_available():
    with pytest.raises(ValueError, match='not available'):
        calc(DATA / 'phenol_rs_larsen1979.xyz', rotor_atoms=[6, 12], rotor_axis_def='principal')


def test_rotor_repeated_index_error():
    with pytest.raises(ValueError, match=r'must be unique; repeated: \[4\]'):
        calc(DATA / 'acetaldehyde.xyz', rotor_atoms=[1, 4, 4, 5, 6])


def test_rotor_index_too_large_error():
    with pytest.raises(ValueError, match='out of range: 7 '):
        calc(DATA / 'acetaldehyde.xyz', rotor_atoms=[1, 4, 5, 7])


def test_rotor_negative_index_error():
    with pytest.raises(ValueError, match='out of range: -1 '):
        calc(DATA / 'acetaldehyde.xyz', rotor_atoms=[1, 4, 5, -1])


def water_argon(tmp_path, second_ar=False):
    atoms = ['Ar', 'O', 'H', 'H']
    coords = [[-3.5, 0, 0], [0, 0, 0], [0.586, 0.757, 0], [0.586, -0.757, 0]]
    if second_ar:
        atoms.append('Ar')
        coords.append([4.5, 0, 0])
    return write_xyz(tmp_path / 'h2o-ar.xyz', atoms, np.array(coords, float))


def test_rotor_not_bonded_to_frame(tmp_path):
    with pytest.raises(ValueError, match='not bonded to the frame'):
        calc(water_argon(tmp_path), rotor_atoms=[1, 2, 3])


def test_rotor_disconnected(tmp_path):
    with pytest.raises(ValueError, match='not bonded to the rest of the rotor'):
        calc(water_argon(tmp_path, second_ar=True), rotor_atoms=[1, 2, 3, 4])


def test_rotor_single_atom_error():
    with pytest.raises(ValueError, match=r"at least 2 atoms; got \['O6'\]"):
        calc(DATA / 'phenol_rs_larsen1979.xyz', rotor_atoms=[6])


def test_rotor_incomplete_methyl_error():
    """Se plus one methyl H leaves the other methyl H atoms in the frame."""
    with pytest.raises(ValueError, match=r'exactly one bond.*found 3.*C5-Se0'):
        calc(ROOT / 'tests' / 'golden' / 'dmse' / 'dmse_rs.xyz', rotor_atoms=[5, 6])


def test_rotor_ring_error(tmp_path):
    """A rotor closed into a ring with the frame is bonded to it twice."""
    path = write_xyz(tmp_path / 'ring.xyz', ['C', 'C', 'C', 'C'],
                     [[0, 0, 0], [1.5, 0, 0], [2.2, 1.3, 0], [0.6, 1.9, 0]])
    with pytest.raises(ValueError, match=r'exactly one bond.*found 2.*C1-C0, C2-C3'):
        calc(path, rotor_atoms=[1, 2])



def test_rotor_axial_methyl_degenerate_kinetics(tmp_path):
    """CH3-C#C-H with the methyl on the molecular axis: I_red = 0."""
    c1 = np.array([0, 0, 0.0])
    c2 = np.array([0, 0, 1.46])
    c3 = np.array([0, 0, 2.66])
    h = np.array([0, 0, 3.72])
    path = write_xyz(tmp_path / 'propyne.xyz', ['C', 'H', 'H', 'H', 'C', 'C', 'H'],
                     [c1, *methyl(c1, [0, 0, -1]), c2, c3, h])
    with pytest.raises(ValueError, match=r'I_red/I_alpha = [0-9.e+-]+ < 1e-3'):
        calc(path, rotor_atoms=[0, 1, 2, 3])


def nitrobenzene(tmp_path, twist_deg=0.0):
    """Benzene ring with an NO2 group along +x, NO2 plane twisted by twist_deg."""
    ring = [np.array([1.39 * np.cos(t), 1.39 * np.sin(t), 0.0]) for t in np.radians(np.arange(0, 360, 60))]
    hs = [2.47 / 1.39 * r for r in ring[1:]]
    n = ring[0] * (1.39 + 1.47) / 1.39
    t = np.radians(twist_deg)
    o = [n + 1.22 * np.array([np.cos(np.radians(62)), s * np.sin(np.radians(62)) * np.cos(t),
                              s * np.sin(np.radians(62)) * np.sin(t)]) for s in (1, -1)]
    atoms = ['C'] * 6 + ['H'] * 5 + ['N', 'O', 'O']
    return write_xyz(tmp_path / 'nb.xyz', atoms, [*ring, *hs, n, *o])


@pytest.mark.parametrize('twist', [0.0, 35.0])
def test_three_atom_principal_is_c2_axis(tmp_path, twist):
    """For a planar AB2 top, 'principal' is its C2 axis, which here coincides
    with com-frame, bond and centroid."""
    path = nitrobenzene(tmp_path, twist)
    d = values(calc(path, rotor_atoms=[11, 12, 13], rotor_axis_def='principal'))
    for k in ('com-frame', 'bond', 'centroid'):
        assert d[(f'angle({k})', 'deg')] < 1e-6, k
