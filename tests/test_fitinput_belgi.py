"""BELGI &CSTE parameter block: values, frames, Cs/C1 choice, grammar, input
paths, invariance, batch output, errors, the command-line options and
(optionally) BELGI itself (http://info.ifpan.edu.pl/~kisiel/prospe.htm)."""
import os
import re
import subprocess

import numpy as np
import pytest

import rotmoments as rm
from conftest import DATA, ROOT, random_rotation, read_xyz, write_xyz

CM = 29979.2458
ACET = DATA / 'acetaldehyde.xyz'
ROTOR = [1, 4, 5, 6]
TAPE5 = ROOT / 'tests' / 'golden' / 'tape5' / 'tape5.xyz'
TAPE5_ROTOR = [0, 1, 2, 3]
MA = ROOT / 'tests' / 'golden' / 'methyl-acetate' / 'ma_mp2_6311ppgdp.xyz'
MNP = ROOT / 'tests' / 'golden' / '4mnp' / '4mnp1_mp2.xyz'
AAO = DATA / 'ac-ala-ome.xyz'
DMSE = ROOT / 'tests' / 'golden' / 'dmse' / 'dmse_rs.xyz'

#acetaldehyde, rotor 1,4,5,6 (the block without its version line)
ACET_BLOCK = """\
! cm-1 (MHz divided by 29979.2458) for the CM-1 units line; paste inside the CSTE namelist group, after any earlier values of the same names
! top: rotor atoms 1 4 5 6; axis principal; I_alpha 3.191302 amu A^2; exact kinetics F 230823.9395 MHz
! rho 0.331378528; angle to the nearest principal plane 0.000002 deg
! symmetry: mirror plane containing the top axis, normal along principal axis c; largest atom-image mismatch 3.5e-04 A (tolerance 0.01 A)
! RAM frame: a along rho; c along principal axis c, the normal of the mirror plane (the rotmoments RAM frame when that is c)
! not written (no static term in BELGI-Cs): D_ac 0.002026 MHz and D_bc -0.000150 MHz
! not set: V3 and all higher-order and distortion terms
  OA     =      1.887358839720943,
  B      =      0.346636900358520,
  C      =      0.302759918050522,
  DAB    =     -0.117166856676669,
  RHORHO =      0.331378528153889,
  F      =      7.699457852963503,
"""

#PROSPE's ABC utility (http://info.ifpan.edu.pl/~kisiel/prospe.htm) fed the block tensors of the acetaldehyde Cs
#block and the TAPE5 C1 block (11 decimals): eigenvalues in cm-1 (c, b, a order) and the absolute direction cosines
#of the top (a, b, c) with their print precision
ABC_ACET = {'eig': (0.3027599181, 0.3377776856, 1.8962180545), 'cos': (0.92050620, 0.39072796, 0.0)}
ABC_TAPE5 = {'eig': (0.0199968988, 0.0225229787, 0.1005528859), 'cos': (0.71417602, 0.68382334, 0.14945990)}

NAMES = {'cs': ['OA', 'B', 'C', 'DAB', 'RHORHO', 'F'], 'c1': ['OA', 'B', 'C', 'DAB', 'DACI', 'DBCI', 'RHORHO', 'F']}
ENTRY = re.compile(r'^  ([A-Z]{1,6}) *= *(-?\d+\.\d{15}),$')


def acet(**kw):
    return rm.compute(str(ACET), rotor_atoms=ROTOR, **kw)


def calc(path, rotor, **kw):
    return rm.compute(str(path), rotor_atoms=rotor, **kw)


def entries(text):
    out = {}
    for line in text.split('\n'):
        m = ENTRY.match(line)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def tensor(text):
    """The RAM tensor (cm-1) of a block, a, b, c order."""
    d = entries(text)
    z = lambda k: d.get(k, 0.0)
    return np.array([[d['OA'], d['DAB'], z('DACI')], [d['DAB'], d['B'], z('DBCI')],
                     [z('DACI'), z('DBCI'), d['C']]])


def rho_vec(res, n=1):
    v = rm.to_record(res).values
    return np.array([v[f'rotor{n}.rho_{g}'] for g in 'abc'])


def abc_of(res):
    v = rm.to_record(res).values
    return np.array([v['A'], v['B'], v['C']])


def methyl(c, u):
    u = np.asarray(u, float) / np.linalg.norm(u)
    p = np.cross(u, [0, 0, 1.0])
    if np.linalg.norm(p) < 0.1:
        p = np.cross(u, [1.0, 0, 0])
    p /= np.linalg.norm(p)
    q = np.cross(u, p)
    th = np.radians(70.5)
    return [c + 1.09 * (np.cos(th) * u + np.sin(th) * (np.cos(2 * np.pi * k / 3) * p + np.sin(2 * np.pi * k / 3) * q))
            for k in range(3)]


def planar_top(tmp_path):
    """A planar CClClBr frame with a methyl along the in-plane axis (a Cs molecule whose
    methyl lies in the symmetry plane); returns the path and rotor atoms."""
    frame = [('C', [0, 0, 0]), ('Cl', [1.9, -0.6, 0]), ('Br', [-2.0, -0.9, 0])]
    cpos = np.array([0.3, 1.45, 0.0])
    syms = [s for s, _ in frame] + ['C', 'H', 'H', 'H']
    xyz = [np.asarray(x, float) for _, x in frame] + [cpos] + methyl(cpos, cpos)
    return write_xyz(tmp_path / 'planar.xyz', syms, xyz), [3, 4, 5, 6]


def acetaldehyde_with_he(tmp_path, d):
    """Acetaldehyde plus two He atoms at +-d above and below the plane: still Cs, with the
    plane normal along b (d = 2) or a (d = 4)."""
    syms, xyz = read_xyz(ACET)
    path = write_xyz(tmp_path / f'he{d}.xyz', syms + ['He', 'He'], np.vstack([xyz, [0.3, 0.2, d], [0.3, 0.2, -d]]))
    return path



def sym_acetaldehyde(tmp_path, shift=0.0, extra=()):
    """Acetaldehyde made exactly Cs (the plane z = 0 of the file; H5 and H6 mirror images),
    with H5 moved by shift A along x, parallel to the plane, and extra atoms (symbol, xyz)."""
    syms, xyz = read_xyz(ACET)
    xyz = xyz.copy()
    xyz[:5, 2] = 0.0
    h = (xyz[5] + xyz[6] * [1, 1, -1]) / 2
    xyz[5], xyz[6] = h, h * [1, 1, -1]
    xyz[5, 0] += shift
    path = tmp_path / f'sym{shift}-{len(extra)}.xyz'
    return write_xyz(path, syms + [e[0] for e in extra], np.vstack([xyz] + [e[1] for e in extra]), name='sym')


def symmetry_line(text):
    return next(l for l in text.split('\n') if l.startswith('! symmetry: '))


# ---- values and frames

def test_acetaldehyde_block():
    text = rm.belgi_block(acet())
    first, rest = text.split('\n', 1)
    assert first == f'! rotmoments {rm.__version__} BELGI-Cs parameter block: acetaldehyde, Parent'
    assert rest == ACET_BLOCK


def test_cs_values_equal_ram_constants_when_plane_is_ab():
    res = acet()
    v = rm.to_record(res).values
    d = entries(rm.belgi_block(res))
    assert d['OA'] == pytest.approx(v['rotor1.A_ram'] / CM, rel=1e-8)
    assert d['B'] == pytest.approx(v['rotor1.B_ram'] / CM, rel=1e-8)
    assert d['C'] == pytest.approx(v['rotor1.C_ram'] / CM, rel=1e-8)
    assert d['DAB'] == pytest.approx(v['rotor1.D_ab'] / CM, rel=1e-8)
    assert d['RHORHO'] == pytest.approx(v['rotor1.rho'], rel=1e-12)
    assert d['F'] == pytest.approx(v['rotor1.F'] / CM, rel=1e-12)


def test_cs_frame_identity_for_rho_in_plane_exactly(tmp_path):
    #dmse: rho_c = 0 to round-off, so the Cs frame is the rotmoments RAM frame
    res = calc(DMSE, [1, 2, 3, 4])
    v = rm.to_record(res).values
    d = entries(rm.belgi_block(res))
    for key, name in (('A_ram', 'OA'), ('B_ram', 'B'), ('C_ram', 'C'), ('D_ab', 'DAB')):
        assert d[name] == pytest.approx(v['rotor1.' + key] / CM, rel=1e-12, abs=1e-14), name
    assert d['RHORHO'] == pytest.approx(v['rotor1.rho'], rel=1e-12)
    assert d['F'] == pytest.approx(v['rotor1.F'] / CM, rel=1e-12)


@pytest.mark.parametrize('case', ['acet', 'tape5', 'aao17'])
def test_tensor_has_the_principal_constants_and_a_along_rho(case):
    res, variant = {'acet': (acet(), 'auto'), 'tape5': (calc(TAPE5, TAPE5_ROTOR), 'auto'),
                    'aao17': (calc(AAO, [17, 18, 19, 20]), 'c1')}[case]
    T = tensor(rm.belgi_block(res, variant))
    w, U = np.linalg.eigh(T * CM)
    abc = abc_of(res)
    assert np.sort(w)[::-1] == pytest.approx(abc, rel=1e-12)
    #the RAM a axis in the principal axes is row 0 of U (for the eigenvalue order A, B, C)
    a_pam = np.abs(U[0, ::-1])
    rho = rho_vec(res)
    assert a_pam == pytest.approx(np.abs(rho) / np.linalg.norm(rho), abs=1e-7)


@pytest.mark.parametrize('case, ref', [('acet', ABC_ACET), ('tape5', ABC_TAPE5)])
def test_abc_fixtures(case, ref):
    res = acet() if case == 'acet' else calc(TAPE5, TAPE5_ROTOR)
    text = rm.belgi_block(res)
    d = entries(text)
    #ABC reads the tensor with 11 decimals
    T = np.round(tensor(text), 11)
    w = np.linalg.eigvalsh(T)
    assert w == pytest.approx(ref['eig'], abs=2e-10)
    #ABC's direction cosines are those of L = I rho, i.e. rho / (A, B, C), in the principal axes
    L = rho_vec(res) / abc_of(res)
    L = np.abs(L / np.linalg.norm(L))
    #the Cs block drops rho_c (4e-8 of |rho|), which ABC's c cosine therefore lacks
    assert L == pytest.approx(ref['cos'], abs=5e-7 if case == 'acet' else 2e-8)
    assert d['RHORHO'] == pytest.approx(np.linalg.norm(rho_vec(res)), rel=1e-12)


def test_c1_frames_give_the_same_principal_constants():
    res = calc(TAPE5, TAPE5_ROTOR)
    abc = abc_of(res)
    tm = tensor(rm.belgi_block(res, 'c1', c1_frame='minimal'))
    tr = tensor(rm.belgi_block(res, 'c1'))
    for T in (tm, tr):
        assert np.sort(np.linalg.eigvalsh(T * CM))[::-1] == pytest.approx(abc, rel=1e-12)
    assert tr[1, 2] == 0.0
    assert abs(tm[1, 2]) > 1e-4
    #the frames differ by a rotation about a: a-a is shared, and so is D_ab^2 + D_ac^2
    assert tr[0, 0] == pytest.approx(tm[0, 0], rel=1e-13)
    assert tr[0, 1] ** 2 + tr[0, 2] ** 2 == pytest.approx(tm[0, 1] ** 2 + tm[0, 2] ** 2, rel=1e-10)
    #the tensor is fixed only up to a rotation about a, which leaves every level unchanged but moves
    #the D's (and their product) continuously, so the two frames write different numbers
    assert rm.belgi_block(res, 'c1', c1_frame='reduced') != rm.belgi_block(res, 'c1', c1_frame='minimal')
    #the reduced frame is the default
    assert rm.belgi_block(res) == rm.belgi_block(res, c1_frame='reduced')


def test_c1_minimal_frame_is_the_ram_frame():
    res = calc(TAPE5, TAPE5_ROTOR)
    v = rm.to_record(res).values
    d = entries(rm.belgi_block(res, c1_frame='minimal'))
    assert d['DAB'] == pytest.approx(v['rotor1.D_ab'] / CM, rel=1e-10)
    assert d['DACI'] == pytest.approx(v['rotor1.D_ac'] / CM, rel=1e-10)
    assert d['DBCI'] == pytest.approx(v['rotor1.D_bc'] / CM, rel=1e-10)


# ---- Cs or C1

@pytest.mark.parametrize('path, rotor, variant', [
    (ACET, ROTOR, 'cs'),
    (MA, [3, 4, 5, 6], 'cs'), (MA, [7, 8, 9, 10], 'cs'),
    (DMSE, [1, 2, 3, 4], 'cs'),
    (TAPE5, TAPE5_ROTOR, 'c1'), (MNP, [8, 13, 14, 15], 'c1'),
    (AAO, [13, 14, 15, 16], 'c1'), (AAO, [17, 18, 19, 20], 'c1')])
def test_auto_variant(path, rotor, variant):
    res = calc(path, rotor)
    assert rm.belgi_variant(res) == variant
    assert (f'BELGI-{variant.capitalize()} parameter block' in rm.belgi_block(res).split('\n')[0])
    assert list(entries(rm.belgi_block(res))) == NAMES[variant]


@pytest.mark.parametrize('d', [2.0, 4.0])
def test_cs_with_plane_normal_b_and_a(tmp_path, d):
    path = acetaldehyde_with_he(tmp_path, d)
    res = calc(path, ROTOR)
    assert rm.belgi_variant(res) == 'cs'
    text = rm.belgi_block(res)
    assert f'c along principal axis {"b" if d == 2.0 else "a"}' in text
    e = entries(text)
    assert list(e) == NAMES['cs']
    #the in-plane tensor: OA is the rotational constant along rho and DAB follows from the
    #tensor's norm, as the Cs block drops only D_ac and D_bc
    abc = abc_of(res)
    rho = rho_vec(res)
    r = rho / np.linalg.norm(rho)
    oa = r @ (abc * r)
    assert e['OA'] * CM == pytest.approx(oa, rel=1e-9)
    assert (e['DAB'] * CM) ** 2 == pytest.approx(np.sum((abc * r) ** 2) - oa ** 2, rel=1e-6)
    #the same constants as the tensor of the minimal-rotation frame would give for the in-plane
    #part; the minimal frame itself would leave a large D_ac
    v = rm.to_record(res).values
    assert max(abs(v['rotor1.D_ac']), abs(v['rotor1.D_bc'])) > 100


def test_planar_cs_top_without_he(tmp_path):
    path, rotor = planar_top(tmp_path)
    assert rm.belgi_variant(calc(path, rotor)) == 'cs'



def test_symmetry_line():
    assert symmetry_line(rm.belgi_block(acet())) == (
        '! symmetry: mirror plane containing the top axis, normal along principal axis c; '
        'largest atom-image mismatch 3.5e-04 A (tolerance 0.01 A)')
    for text in (rm.belgi_block(calc(TAPE5, TAPE5_ROTOR)), rm.belgi_block(calc(TAPE5, TAPE5_ROTOR), 'cs')):
        assert symmetry_line(text) == ('! symmetry: no mirror plane of this isotopologue contains the top axis '
                                       '(atom-image tolerance 0.01 A)')
    #a forced c1 block still reports the plane
    assert 'normal along principal axis c' in symmetry_line(rm.belgi_block(acet(), 'c1'))


@pytest.mark.parametrize('isotopes, variant', [
    ({}, 'cs'), ({0: 13}, 'cs'), ({1: 13}, 'cs'), ({2: 18}, 'cs'), ({3: 2}, 'cs'), ({4: 2}, 'cs'),
    ({5: 2}, 'c1'), ({6: 2}, 'c1'), ({5: 2, 6: 2}, 'cs'), ({4: 2, 5: 2}, 'c1')])
def test_isotopologue_keeps_or_breaks_the_plane(isotopes, variant):
    #acetaldehyde's plane holds every atom but H5 and H6, which are mirror images
    res = acet(isotopes=isotopes)
    assert rm.belgi_variant(res) == variant
    text = rm.belgi_block(res)
    assert f'BELGI-{variant.capitalize()}' in text.split('\n')[0]
    assert 'warning: cs forced' not in text


def test_exactly_symmetric_structure(tmp_path):
    res = calc(sym_acetaldehyde(tmp_path), ROTOR)
    line = symmetry_line(rm.belgi_block(res))
    assert 'normal along principal axis c' in line
    dev = float(re.search(r'mismatch (\S+) A', line).group(1))
    assert dev < 1e-9
    #the Cs frame then drops only round-off
    assert re.search(r'D_ac -?0\.000000 MHz and D_bc -?0\.000000 MHz', rm.belgi_block(res))


@pytest.mark.parametrize('shift, variant', [(0.009, 'cs'), (0.02, 'c1'), (-0.009, 'cs'), (-0.02, 'c1')])
def test_tolerance_edge(tmp_path, shift, variant):
    res = calc(sym_acetaldehyde(tmp_path, shift), ROTOR)
    assert rm.belgi_variant(res) == variant
    text = rm.belgi_block(res)
    if variant == 'cs':
        #H5 sits shift away from the image of H6; the principal axes move by far less
        dev = float(re.search(r'mismatch (\S+) A', symmetry_line(text)).group(1))
        assert dev == pytest.approx(abs(shift), rel=0.05)
    else:
        assert 'no mirror plane' in symmetry_line(text)


def test_refined_plane_passes_where_the_principal_axis_does_not(tmp_path):
    #H5 sits 0.0105 A from the image of H6, past the tolerance for the plane normal c itself, but the plane
    #that best maps the atoms onto their partners tilts to a smaller largest mismatch
    res = calc(sym_acetaldehyde(tmp_path, 0.0105), ROTOR)
    n, dev, g = rm.fitinput._mirror_plane(rm.to_record(res), 0)
    assert g is None and dev < rm.fitinput.BELGI_MIRROR_TOL
    assert n[2] > 0.9999 and abs(n[0]) > 1e-4
    assert rm.belgi_variant(res) == 'cs'


def test_top_must_map_onto_itself():
    #dmse with D on H3 and H7: the plane through Se normal to a maps the molecule onto itself but swaps the
    #tops, and the heavy-atom plane no longer maps H3 onto H4
    res = calc(DMSE, [1, 2, 3, 4], isotopes={3: 2, 7: 2})
    assert rm.belgi_variant(res) == 'c1'
    assert rm.belgi_variant(calc(DMSE, [1, 2, 3, 4], isotopes={3: 2, 4: 2})) == 'cs'
    both = rm.compute(str(DMSE), rotor_atoms=[[1, 2, 3, 4], [5, 6, 7, 8]])
    assert rm.belgi_variant(both, rotor=1) == rm.belgi_variant(both, rotor=2) == 'cs'


def degenerate_acetaldehyde(tmp_path, shift=1e-4):
    """Cs acetaldehyde plus He atoms at (0.3, 0.2, +-d), d chosen so that the moment about the
    plane normal equals an in-plane moment, with H5 moved by shift so that the principal axes of
    the degenerate pair are no longer the plane normal (shift, in A)."""
    def ab(d):
        res = calc(sym_acetaldehyde(tmp_path, extra=(('He', [0.3, 0.2, d]), ('He', [0.3, 0.2, -d]))), ROTOR)
        v = rm.to_record(res).values
        return v['A'], v['B']
    lo, hi = 2.25, 2.5
    normal_b = ab(lo)[1]
    for _ in range(60):
        mid = (lo + hi) / 2
        a, b = ab(mid)
        lo, hi = (mid, hi) if b == pytest.approx(normal_b, rel=1e-12) and a > b else (lo, mid)
    he = (('He', [0.3, 0.2, lo]), ('He', [0.3, 0.2, -lo]))
    return calc(sym_acetaldehyde(tmp_path, shift, he), ROTOR)


def test_degenerate_moments(tmp_path):
    res = degenerate_acetaldehyde(tmp_path)
    v = rm.to_record(res).values
    assert v['A'] == pytest.approx(v['B'], rel=1e-5)
    text = rm.belgi_block(res)
    assert rm.belgi_variant(res) == 'cs'
    line = symmetry_line(text)
    assert 'normal (' in line and 'principal axis' not in line
    n = rm.fitinput._mirror_plane(rm.to_record(res), 0)[0]
    assert n == pytest.approx([float(x) for x in re.search(r'normal \((.*)\) in', line).group(1).split(',')],
                              abs=1e-6)
    #the plane normal is far from every principal axis, and rho lies in the plane
    assert np.max(np.abs(n)) < 0.99
    rho = rho_vec(res)
    #(the 1e-4 A distortion tilts rho by 1e-5 rad)
    assert abs(n @ rho) / np.linalg.norm(rho) < 1e-4
    assert '! RAM frame: a along rho; c along the normal of the mirror plane' in text
    T = tensor(text)
    assert np.sort(np.linalg.eigvalsh(T * CM))[::-1] == pytest.approx(abc_of(res), rel=1e-6)
    dac, dbc = (float(x) for x in re.search(r'D_ac (\S+) MHz and D_bc (\S+) MHz', text).groups())
    #(the best-fit plane of the 1e-4 A distortion tilts the frame by 1e-5 rad, which moves D by 0.1 MHz)
    assert max(abs(dac), abs(dbc)) < 0.2

def permuted(path, rotor, order, tmp_path):
    """The calculation of the xyz file at path with its atoms reordered by order (a permutation that keeps
    the rotor atoms, indices 0-5 here, in place)."""
    syms, xyz = read_xyz(path)
    return calc(write_xyz(tmp_path / 'perm.xyz', [syms[i] for i in order], xyz[order]), rotor)


@pytest.mark.parametrize('shift', [1e-4, 0.009])
def test_pair_derived_plane_ignores_atom_order(tmp_path, shift):
    res = degenerate_acetaldehyde(tmp_path, shift)
    syms, xyz = read_xyz(tmp_path / f'sym{shift}-2.xyz')
    n0, dev0, g = rm.fitinput._mirror_plane(rm.to_record(res), 0)
    assert g is None and dev0 < rm.fitinput.BELGI_MIRROR_TOL
    #the sign convention: n.c >= 0
    assert n0[2] > 0
    rng = np.random.default_rng(3)
    for _ in range(4):
        order = list(range(7)) + list(rng.permutation(np.arange(7, len(syms))))
        path = write_xyz(tmp_path / 'perm.xyz', [syms[i] for i in order], xyz[order])
        n, dev, g = rm.fitinput._mirror_plane(rm.to_record(calc(path, ROTOR)), 0)
        assert g is None
        assert n == pytest.approx(n0, abs=1e-8)
        assert dev == pytest.approx(dev0, abs=1e-8)


def test_pair_derived_plane_is_the_best_fit(tmp_path):
    #H5 and H6 differ from exact mirror images by 0.009 A: the raw H5-H6 direction misses the plane by more than
    #the tolerance, the refined normal does not
    res = degenerate_acetaldehyde(tmp_path, 0.009)
    n, dev, g = rm.fitinput._mirror_plane(rm.to_record(res), 0)
    assert g is None and dev < rm.fitinput.BELGI_MIRROR_TOL
    assert rm.belgi_variant(res) == 'cs'
    assert abs(n @ rho_vec(res)) / np.linalg.norm(rho_vec(res)) < 1e-2


def test_cost_of_a_large_c1_molecule(tmp_path):
    import time
    rng = np.random.default_rng(1)
    top = [[0, 0, 0], [1.5, 0, 0], [1.86, 1.03, 0], [1.86, -0.51, 0.89], [1.86, -0.51, -0.89]]
    pts = []
    while len(pts) < 200:
        p = rng.uniform(-12, 0, 3)
        p[1:] = rng.uniform(-6, 6, 2)
        if (np.linalg.norm(p) > 1.2 and np.linalg.norm(p - top[1]) > 3
                and all(np.linalg.norm(p - q) > 1.0 for q in pts)):
            pts.append(p)
    syms = ['C', 'C', 'H', 'H', 'H'] + list(rng.choice(['C', 'H'], 200))
    path = write_xyz(tmp_path / 'big.xyz', syms, np.vstack([top, pts]))
    res = calc(path, [1, 2, 3, 4])
    t = time.perf_counter()
    text = rm.belgi_block(res)
    assert time.perf_counter() - t < 1.0
    assert 'BELGI-C1' in text.split('\n')[0]


def test_record_without_atoms(tmp_path):
    rec = rm.to_record(acet())
    bare = rm.Record(rec.metadata, {k: x for k, x in rec.values.items() if not k.startswith('atom.')})
    for variant in ('auto', 'cs'):
        with pytest.raises(ValueError, match='atom'):
            rm.belgi_block(bare, variant)
    text = rm.belgi_block(bare, 'c1')
    assert '! symmetry: not tested' in symmetry_line(text)
    assert entries(text) == pytest.approx(entries(rm.belgi_block(acet(), 'c1')), abs=1e-12)


def test_forced_variants():
    res = calc(TAPE5, TAPE5_ROTOR)
    text = rm.belgi_block(res, 'cs')
    assert list(entries(text)) == NAMES['cs']
    warning = [l for l in text.split('\n') if l.startswith('! warning: cs forced')]
    assert len(warning) == 1 and 'D_ac -93.932769 MHz' in warning[0] and 'D_bc 19.502201 MHz' in warning[0]
    assert 'no mirror plane contains the top axis' in warning[0]
    assert '! RAM frame: a along rho; c along principal axis c, the one nearest perpendicular to rho' in text
    #forcing cs on a Cs molecule is silent, and so is the automatic choice
    assert 'warning' not in rm.belgi_block(acet(), 'cs')
    assert 'warning' not in rm.belgi_block(res)
    #forcing c1 on a Cs molecule writes D's that vanish
    d = entries(rm.belgi_block(acet(), 'c1'))
    assert list(d) == NAMES['c1']
    assert max(abs(d['DACI']), abs(d['DBCI'])) < 1e-7


def test_tolerance_is_in_angstrom():
    assert rm.BELGI_MIRROR_TOL == 0.01


# ---- grammar

def check_grammar(text, variant):
    assert text.isascii() and text.endswith('\n') and not text.endswith('\n\n')
    lines = text.split('\n')[:-1]
    names = []
    for line in lines:
        if line.startswith('!'):
            assert line.startswith('! ') and len(line) <= 200
            assert not set('/&$') & set(line)
        else:
            m = ENTRY.match(line)
            assert m, line
            names.append(m.group(1))
            assert not m.group(2).startswith('-0.000000000000000')
    assert names == NAMES[variant]
    assert not {'DAC', 'DBC', 'RHO'} & set(names)
    assert lines[0].startswith('! ') and all(l.startswith('! ') for l in lines[:len(lines) - len(names)])


def test_grammar():
    check_grammar(rm.belgi_block(acet()), 'cs')
    check_grammar(rm.belgi_block(calc(TAPE5, TAPE5_ROTOR)), 'c1')
    check_grammar(rm.belgi_block(calc(TAPE5, TAPE5_ROTOR), 'cs'), 'cs')


def test_header_text_is_sanitized(tmp_path):
    syms, xyz = read_xyz(ACET)
    path = write_xyz(tmp_path / 'a.xyz', syms, xyz, name='a/b & c$d é')
    text = rm.belgi_block(rm.compute(str(path), rotor_atoms=ROTOR))
    assert text.split('\n')[0] == f'! rotmoments {rm.__version__} BELGI-Cs parameter block: a-b - c-d ?, Parent'


def test_no_negative_zero():
    text = rm.belgi_block(calc(DMSE, [1, 2, 3, 4]), 'c1')
    assert '-0.000000000000000' not in text


# ---- input paths and invariance

def batch_results():
    return [acet(), acet(isotopes={0: 13}), acet(isotopes={4: 2})]


def test_all_input_paths_agree(tmp_path):
    for res in (acet(), calc(TAPE5, TAPE5_ROTOR), acet(isotopes={5: 2}), calc(sym_acetaldehyde(tmp_path), ROTOR)):
        want = rm.belgi_block(res)
        rec = rm.to_record(res)
        rm.write_csv(res, tmp_path / 'a.csv')
        rm.to_json(res, tmp_path / 'a.json')
        for obj in (rec, rm.to_table(res), rm.to_table(rec), rm.read_csv(tmp_path / 'a.csv'),
                    rm.from_json(tmp_path / 'a.json'), rm.from_json((tmp_path / 'a.json').read_text())):
            for kw in ({}, {'variant': 'cs'}, {'variant': 'c1', 'c1_frame': 'minimal'}):
                assert rm.belgi_block(obj, **kw) == rm.belgi_block(res, **kw)
            assert rm.belgi_block(obj) == want


def test_all_batch_input_paths_agree(tmp_path):
    results = batch_results()
    want = rm.belgi_blocks(results)
    recs = [rm.to_record(r) for r in results]
    rm.write_csv(results, tmp_path / 'b.csv')
    rm.to_json(results, tmp_path / 'b.json')
    for objs in (recs, [rm.to_table(r) for r in results], rm.batch_table(recs),
                 rm.read_csv(tmp_path / 'b.csv'), rm.from_json(tmp_path / 'b.json')):
        assert rm.belgi_blocks(objs) == want


def test_rotation_translation_invariance(tmp_path, rng):
    syms, c = read_xyz(ACET)
    want = entries(rm.belgi_block(acet()))
    for trial in range(3):
        c2 = c @ random_rotation(rng).T + rng.normal(size=3) * 5
        path = write_xyz(tmp_path / f'r{trial}.xyz', syms, c2)
        got = entries(rm.belgi_block(rm.compute(str(path), rotor_atoms=ROTOR)))
        assert got == pytest.approx(want, abs=1e-11)
    #the C1 values are orientation-invariant too
    syms, c = read_xyz(TAPE5)
    want = entries(rm.belgi_block(calc(TAPE5, TAPE5_ROTOR)))
    path = write_xyz(tmp_path / 't.xyz', syms, c @ random_rotation(rng).T + 3.0)
    assert entries(rm.belgi_block(rm.compute(str(path), rotor_atoms=TAPE5_ROTOR))) == pytest.approx(want, abs=1e-10)


def test_reduce_bc_keeps_b_at_least_c():
    rng = np.random.default_rng(5)
    reduce = rm.fitinput._reduce_bc
    for _ in range(50):
        abc = np.sort(rng.uniform(1.0, 10.0, 3))[::-1]
        R = random_rotation(rng)
        T = R.T @ np.diag(abc) @ R
        U = reduce(T).T @ T @ reduce(T)
        assert abs(U[1, 2]) < 1e-12
        assert U[1, 1] >= U[2, 2]
        assert np.sort(np.diag(U)[1:])[::-1] == pytest.approx(np.sort(np.linalg.eigvalsh(T[1:, 1:]))[::-1])
    #B = C with D_bc = 0 is left alone; D_bc nonzero at B = C needs the 45 degree turn
    assert reduce(np.diag([3.0, 2.0, 2.0])) == pytest.approx(np.eye(3))
    U = reduce(np.array([[3.0, 0, 0], [0, 2.0, 0.5], [0, 0.5, 2.0]]))
    assert U.T @ np.array([[3.0, 0, 0], [0, 2.0, 0.5], [0, 0.5, 2.0]]) @ U == pytest.approx(
        np.diag([3.0, 2.5, 1.5]))
    #the quarter-turn partner of an already diagonal tensor with B < C is chosen
    T = np.diag([3.0, 1.0, 2.0])
    assert (reduce(T).T @ T @ reduce(T)) == pytest.approx(np.diag([3.0, 2.0, 1.0]))


def test_reduced_c1_block_has_b_at_least_c():
    for case in (TAPE5, DMSE, ACET):
        rotor = TAPE5_ROTOR if case == TAPE5 else [1, 2, 3, 4] if case == DMSE else ROTOR
        d = entries(rm.belgi_block(calc(case, rotor), 'c1'))
        assert d['DBCI'] == 0.0 and d['B'] >= d['C']


def test_atom_permutation_changes_only_signs(tmp_path, rng):
    syms, c = read_xyz(TAPE5)
    n = len(syms)
    #reverse the order of the frame atoms after the rotor
    perm = list(range(4)) + list(range(n - 1, 3, -1))
    path = write_xyz(tmp_path / 'p.xyz', [syms[i] for i in perm], c[perm])
    base = entries(rm.belgi_block(calc(TAPE5, TAPE5_ROTOR), c1_frame='minimal'))
    got = entries(rm.belgi_block(rm.compute(str(path), rotor_atoms=TAPE5_ROTOR), c1_frame='minimal'))
    for k in ('OA', 'B', 'C', 'RHORHO', 'F'):
        assert got[k] == pytest.approx(base[k], abs=1e-10)
    for k in ('DAB', 'DACI', 'DBCI'):
        assert abs(got[k]) == pytest.approx(abs(base[k]), abs=1e-10)
    prod = lambda d: d['DAB'] * d['DACI'] * d['DBCI']
    assert prod(got) == pytest.approx(prod(base), rel=1e-6)


# ---- several rotors, batch, errors

def test_multirotor_selects_one_rotor():
    both = rm.compute(str(DMSE), rotor_atoms=[[1, 2, 3, 4], [5, 6, 7, 8]])
    for n, top in enumerate(([1, 2, 3, 4], [5, 6, 7, 8]), 1):
        text = rm.belgi_block(both, rotor=n)
        one = rm.belgi_block(calc(DMSE, top))
        body = lambda t: [l for l in t.split('\n') if ENTRY.match(l)]
        assert body(text) == body(one)
        assert f'rotor {n} of 2: the other rotors are frozen' in text
        assert 'coupling F(1,2) ' in text
    with pytest.raises(ValueError, match='covers one rotor; this calculation has 2'):
        rm.belgi_block(both)
    with pytest.raises(ValueError, match='rotor must be'):
        rm.belgi_block(both, rotor=3)


def test_one_rotor_accepts_rotor_one():
    assert rm.belgi_block(acet(), rotor=1) == rm.belgi_block(acet())
    with pytest.raises(ValueError, match='rotor must be'):
        rm.belgi_block(acet(), rotor=2)
    with pytest.raises(ValueError, match='rotor must be'):
        rm.belgi_block(acet(), rotor=0)


def test_batch_resolves_variant_and_warns_per_isotopologue(tmp_path):
    results = [calc(ACET, ROTOR), calc(ACET, ROTOR, isotopes={1: 13}), calc(ACET, ROTOR, isotopes={4: 2})]
    text = rm.belgi_blocks(results)
    blocks = text.split('\n\n')
    assert len(blocks) == 3
    assert [b.split('\n')[0].rsplit(', ', 1)[1] for b in blocks] == ['Parent', 'C1-13', 'H4-2']
    assert ['warning: rho model angle' in b for b in blocks] == [False, True, True]
    assert all('BELGI-Cs' in b.split('\n')[0] for b in blocks)
    #a deuterium on an out-of-plane methyl hydrogen makes that isotopologue C1 on its own
    d_out = calc(ACET, ROTOR, isotopes={5: 2})
    assert rm.belgi_variant(d_out) == 'c1'
    mixed = rm.belgi_blocks([calc(ACET, ROTOR), d_out])
    assert [b.split('\n')[0].split(' ')[3] for b in mixed.split('\n\n')] == ['BELGI-Cs', 'BELGI-C1']


def test_nonsymmetric_top_warning():
    text = rm.belgi_block(calc(ACET, ROTOR, isotopes={5: 2}))
    assert any(l.startswith('! warning: rho model angle') and 'BELGI assumes a C3v top' in l
               for l in text.split('\n'))
    assert 'warning' not in rm.belgi_block(acet())


def test_errors(tmp_path):
    with pytest.raises(ValueError, match='needs a rotor'):
        rm.belgi_block(rm.compute(str(ACET)))
    with pytest.raises(ValueError, match='unknown variant'):
        rm.belgi_block(acet(), 'c2')
    with pytest.raises(ValueError, match='unknown c1_frame'):
        rm.belgi_block(acet(), c1_frame='bc')
    with pytest.raises(ValueError, match='no calculations'):
        rm.belgi_blocks([])
    with pytest.raises(ValueError, match='linear'):
        rm.belgi_block(_linear_record(acet()))


def _linear_record(res):
    """A record with a rotor and the rotational constants of a linear molecule."""
    rec = rm.to_record(res)
    return rm.Record(rec.metadata, {**rec.values, 'A': np.inf})


# ---- BELGI itself (optional)

#BELGI-Cs and BELGI-C1 (http://info.ifpan.edu.pl/~kisiel/prospe.htm) built from PROSPE's sources with a Fortran
#compiler; the tests run them in a temporary directory, where they read input.txt. With IBGTME = 1 they print the
#upper and lower energy (cm-1) of every data line that has IAST = 1; each must be an eigenvalue of the
#principal-axis Hamiltonian F (p - rho.P)^2 + A Pa^2 + B Pb^2 + C Pc^2 + V3/2 (1 - cos 3g) built from the
#unrotated rho vector.
BELGI_CS = os.environ.get('ROTMOMENTS_BELGI_CS')
BELGI_C1 = os.environ.get('ROTMOMENTS_BELGI_C1')
needs_cs = pytest.mark.skipif(not BELGI_CS or not os.access(BELGI_CS or '', os.X_OK),
                              reason='ROTMOMENTS_BELGI_CS does not name an executable')
needs_c1 = pytest.mark.skipif(not BELGI_C1 or not os.access(BELGI_C1 or '', os.X_OK),
                              reason='ROTMOMENTS_BELGI_C1 does not name an executable')

V3 = 300.0
#data lines (A species, then after the -900 line E species) with J <= 2 and IAST = 1
CS_DATA = [' 10000.00000 0   1    0  +  0  0   0    0  +  0  1   1000',
           ' 10000.00000 0   2    0  +  0  0   1    0  +  0  1   1000',
           ' 10000.00000 0   2    1  -  0  0   1    1  -  0  1   1000',
           ' 10000.00000 0   2    1  +  0  0   1    1  +  0  1   1000',
           '  -900.00000 0   0    0  +  1  0   0    0  +  1  0      1',
           ' 10000.00000 0   1    0     0  0   0    0     0  1   1000',
           ' 10000.00000 0   2    0     0  0   1    0     0  1   1000',
           ' 10000.00000 0   2    1     0  0   1    1     0  1   1000',
           ' 10000.00000 0   2   -1     0  0   1   -1     0  1   1000']
C1_DATA = [' 14455.18200 0   1    0  +  2  0   0    0  +  1  1   1004',
           ' 26858.03600 0   2    0  +  3  0   1    0  +  2  1   1004',
           ' 16672.04700 0   1    1  +  2  0   0    0  +  1  1   1004',
           '  -900.00000 0   0    0  +  0  0   0    0  +  0  0      1',
           ' 14802.61820 0   1    0     2  0   0    0     1  1   1004',
           ' 22095.52700 0   2    0     3  0   1    0     2  1   1004',
           ' 14488.86100 0   1    1     3  0   0    0     2  1   1004',
           ' 27205.61200 0   2    1     3  0   1    0     2  1   1004',
           ' 13388.70500 0   1    1     2  0   1    0     2  1   1004']


def jmats(J):
    k = np.arange(-J, J + 1)
    jp = np.zeros((2 * J + 1, 2 * J + 1), complex)
    for i, kk in enumerate(k[:-1]):
        jp[i + 1, i] = np.sqrt(J * (J + 1) - kk * (kk + 1))
    return (jp + jp.T) / 2, (jp - jp.T) / 2j, np.diag(k).astype(complex)


def pam_levels(J, sigma, abc, rho, F, M=20):
    """Eigenvalues (cm-1) of the principal-axis Hamiltonian for rotational quantum number J and
    torsional symmetry sigma, in the basis exp(i (3m + sigma) g), z = a, x = b, y = c."""
    jx, jy, jz = jmats(J)
    k = 3 * np.arange(-M, M + 1) + sigma
    it, ir = np.eye(len(k)), np.eye(2 * J + 1)
    x = np.kron(np.diag(k).astype(complex), ir) - np.kron(it, rho[0] * jz + rho[1] * jx + rho[2] * jy)
    h = F * x @ x + np.kron(it, abc[0] * jz @ jz + abc[1] * jx @ jx + abc[2] * jy @ jy)
    cos3 = (np.eye(len(k), k=1) + np.eye(len(k), k=-1)) / 2
    h += V3 / 2 * np.kron(it - cos3, ir)
    return np.linalg.eigvalsh(h)


def belgi_deck(block, data, variant):
    if variant == 'cs':
        fit = '0,1,1,2     FITNU0,ITERATIONS,JKAKC,JMAX'
    else:
        fit = '0,1,1,2,0,15.,1     FITNU0,ITERATIONS,JKAKC,JMAX'
    return '\n'.join(['0.,0,0,0,1,0,0         NOTUSED', ' 10', '  1', 'CM-1', ' &CSTE', block.rstrip('\n'),
                      f'  V3     =    {V3},&END', '0.', '  1', 'V3    ', fit, *data]) + '\n'


def check_belgi(exe, res, variant, tmp_path, **kw):
    text = rm.belgi_block(res, variant, **kw)
    data = CS_DATA if variant == 'cs' else C1_DATA
    (tmp_path / 'input.txt').write_text(belgi_deck(text, data, variant))
    out = subprocess.run([exe], cwd=tmp_path, capture_output=True, text=True, timeout=600)
    #BELGI-C1 writes output.txt; BELGI-Cs writes to stdout
    out = (tmp_path / 'output.txt').read_text() if (tmp_path / 'output.txt').exists() else out.stdout
    sigma, idx = 0, []
    for line in data:
        if line.lstrip().startswith('-900'):
            sigma = 1
        else:
            idx.append(sigma)
    #the printed K counts the data lines of each cycle; the first cycle is the block's
    got = {}
    for k, eu, el in re.findall(r'K=\s+(\d+)\s+TME=\s+\S+\s+EUPPER=\s+(\S+)\s+ELOWER=\s+(\S+)', out):
        if int(k) in got:
            break
        got[int(k)] = (float(eu), float(el))
    assert sorted(got) == list(range(1, len(idx) + 1))
    abc = abc_of(res) / CM
    rho = rho_vec(res)
    F = rm.to_record(res).values['rotor1.F'] / CM
    levels = {s: np.concatenate([pam_levels(J, s, abc, rho, F) for J in range(3)]) for s in (0, 1)}
    for k, energies in got.items():
        for e in energies:
            #the energies print with 8 decimals in cm-1
            assert np.min(np.abs(levels[idx[k - 1]] - e)) * CM < 5e-4, (k, e)


@needs_cs
def test_belgi_cs_acetaldehyde(tmp_path):
    check_belgi(BELGI_CS, acet(), 'cs', tmp_path)


@needs_cs
def test_belgi_cs_plane_normal_b(tmp_path):
    check_belgi(BELGI_CS, calc(acetaldehyde_with_he(tmp_path, 2.0), ROTOR), 'cs', tmp_path)


@needs_cs
def test_belgi_cs_degenerate_moments(tmp_path):
    check_belgi(BELGI_CS, degenerate_acetaldehyde(tmp_path), 'cs', tmp_path)


@needs_c1
def test_belgi_c1_tape5(tmp_path):
    check_belgi(BELGI_C1, calc(TAPE5, TAPE5_ROTOR), 'c1', tmp_path)


@needs_c1
def test_belgi_c1_minimal_frame(tmp_path):
    check_belgi(BELGI_C1, calc(TAPE5, TAPE5_ROTOR), 'c1', tmp_path, c1_frame='minimal')


@needs_c1
def test_belgi_c1_rho_far_from_a(tmp_path):
    #ac-ala-ome rotor 17-20: rho lies near the bc plane, so the minimal rotation is large
    check_belgi(BELGI_C1, calc(AAO, [17, 18, 19, 20]), 'c1', tmp_path)
