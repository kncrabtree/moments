"""ERHAM parameter lines: angles, top 2, symmetry choice, forced options, periodicity, grammar,
input paths, selection, invariance, errors and (optionally) ERHAM itself
(http://info.ifpan.edu.pl/~kisiel/prospe.htm)."""
import os
import re
import subprocess

import numpy as np
import pytest

import rotmoments as rm
from conftest import DATA, ROOT, random_rotation, read_xyz, write_xyz
from rotmoments.inertia import amuMHz

ACET = DATA / 'acetaldehyde.xyz'
ROTOR = [1, 4, 5, 6]
GOLD = ROOT / 'tests' / 'golden'
TAPE5 = GOLD / 'tape5' / 'tape5.xyz'
MNP = GOLD / '4mnp' / '4mnp1_mp2.xyz'
AAO = DATA / 'ac-ala-ome.xyz'
MA = GOLD / 'methyl-acetate' / 'ma_mp2_6311ppgdp.xyz'
DMSE = GOLD / 'dmse' / 'dmse_rs.xyz'
DMA = GOLD / '35dma' / '35dma_b3lypd3bj_6311ppgdp.xyz'
PHENOL = GOLD / 'phenol' / 'phenol_rs_larsen1979.xyz'
PEROX = DATA / 'erham'
PEROX_TOPS = [[2, 3, 4, 5], [6, 7, 8, 9]]
MA_TOPS = [[3, 4, 5, 6], [7, 8, 9, 10]]
DMSE_TOPS = [[1, 2, 3, 4], [5, 6, 7, 8]]
DMA_TOPS = [[6, 10, 11, 12], [7, 13, 14, 15], [9, 16, 17, 18]]

DATA_LINE = re.compile(r'^(\d+)  (-?\d+\.\d{12})  ([01])  (-?\d+\.\d{10})  ([01])  (-?\d+\.\d{10})  ([01])   \S')
DUMMY_LINE = '1  0.00000001  0  0.00005  0  0.0005  0   no second top (ERHAM manual section H)'
ABC_LINE = re.compile(r'^\d+\.\d{6}  \d+\.\d{6}  \d+\.\d{6}$')
INPUT2 = re.compile(r'^! input 2 \(line 2 of the deck\): ISCD = (-?\d+), NC = (-?\d+);')


def calc(path, rotor, **kw):
    return rm.compute(str(path), rotor_atoms=rotor, **kw)


def acet(**kw):
    return calc(ACET, ROTOR, **kw)


def perox(name, **kw):
    return calc(PEROX / f'{name}.xyz', PEROX_TOPS, **kw)


def ma(**kw):
    return calc(MA, MA_TOPS, **kw)


def dmse(**kw):
    return calc(DMSE, DMSE_TOPS, **kw)


def dma(**kw):
    return calc(DMA, DMA_TOPS, **kw)


def direction(beta, alpha):
    b, a = np.radians(beta), np.radians(alpha)
    return np.array([np.cos(b), np.sin(b) * np.cos(a), np.sin(b) * np.sin(a)])


def parse(text):
    """The parts of a block: ISCD, NC, top lines [(N, RHO, BETA, ALPHA, IVALP)], the dummy flag, A B C
    and the header lines."""
    lines = text.rstrip('\n').split('\n')
    head = [l for l in lines if l.startswith('! ')]
    body = lines[len(head):]
    m = INPUT2.match(next(l for l in head if l.startswith('! input 2')))
    tops, dummy = [], False
    for l in body[:-1]:
        if l == DUMMY_LINE:
            dummy = True
            continue
        d = DATA_LINE.match(l)
        assert d, l
        tops.append((int(d[1]), float(d[2]), float(d[4]), float(d[6]), int(d[7])))
    return dict(iscd=int(m[1]), nc=int(m[2]), tops=tops, dummy=dummy, abc=np.array(body[-1].split(), float),
                head=head, lines=body)


def top_rho(line, top2=False):
    """The rho vector a data line stands for; a non-equivalent top 2 is written as 180 - beta."""
    n, r, b, a, _ = line
    return r * direction(180.0 - b if top2 else b, a)


def rho_of(res, k=1):
    v = rm.to_record(res).values
    return np.array([v[f'rotor{k}.rho_{g}'] for g in 'abc'])


def erham_derived(abc, rhos):
    """I_alpha, the angles to the axes and the F-numbers ERHAM prints, from the lines of a block."""
    inertia = amuMHz / abc
    ang = [inertia * r for r in rhos]
    ia = [np.linalg.norm(x) for x in ang]
    angles = [np.degrees(np.arccos(x / n)) for x, n in zip(ang, ia)]
    r11 = ia[0] - rhos[0] @ ang[0]
    if len(rhos) == 1:
        return ia, angles, [amuMHz / r11]
    r22, r12 = ia[1] - rhos[1] @ ang[1], -rhos[0] @ ang[1]
    det = r11 * r22 - r12 ** 2
    return ia, angles, [amuMHz * r22 / det, amuMHz * r11 / det, -amuMHz * r12 / det]


# ---- angles

@pytest.mark.parametrize('path, rotor, planar', [(ACET, ROTOR, True), (TAPE5, [0, 1, 2, 3], False),
                                                 (MNP, [8, 13, 14, 15], False), (AAO, [17, 18, 19, 20], False)])
def test_one_top_lines_reproduce_rho(path, rotor, planar):
    res = calc(path, rotor)
    p = parse(rm.erham_block(res))
    (n, r, b, a, ivalp), = p['tops']
    rho = rho_of(res)
    assert n == 3 and p['dummy'] and p['nc'] == -1
    assert -90.0 <= a <= 90.0 and -180.0 < b <= 180.0
    assert r == pytest.approx(np.linalg.norm(rho), rel=1e-11)
    if planar:
        #ISCD -1: alpha is exactly 0 and beta = atan2(rho_b, rho_a)
        assert p['iscd'] == -1 and a == 0.0 and ivalp == 0
        assert b == pytest.approx(np.degrees(np.arctan2(rho[1], rho[0])), abs=1e-9)
        assert top_rho(p['tops'][0]) == pytest.approx(rho, abs=1e-7 * r)
    else:
        assert p['iscd'] == 1 and ivalp == 1
        assert top_rho(p['tops'][0]) == pytest.approx(rho, rel=1e-9, abs=1e-12)
    assert p['abc'] == pytest.approx([rm.to_record(res).values[k] for k in 'ABC'], abs=5e-7)


def test_beta_is_signed_and_alpha_is_the_printed_alphaq():
    #rho_b < 0 gives a negative BETA (not XIAM's beta in [0, 180] with alpha = 180)
    for path, rotor in ((ACET, ROTOR), (MNP, [8, 13, 14, 15]), (TAPE5, [0, 1, 2, 3])):
        res = calc(path, rotor)
        (n, r, b, a, _), = parse(rm.erham_block(res))['tops']
        rho = rho_of(res)
        assert np.sign(b) == np.sign(rho[1])
        if rho[1] != 0.0 and parse(rm.erham_block(res))['iscd'] > 0:
            assert a == pytest.approx(np.degrees(np.arctan(rho[2] / rho[1])), abs=1e-9)


def test_top_two_is_written_as_180_minus_beta():
    for res in (ma(), perox('peroxC1')):
        p = parse(rm.erham_block(res))
        assert p['nc'] == -1 and not p['dummy'] and len(p['tops']) == 2
        for k, line in enumerate(p['tops'], 1):
            assert top_rho(line, top2=(k == 2)) == pytest.approx(rho_of(res, k), rel=1e-9,
                                                                  abs=(1e-4 if p['iscd'] < 0 else 1e-8) * line[1])
        #BETA2 = wrap(180 - beta_2) with beta_2 the signed beta of the exact rho
        b2 = np.degrees(np.arccos(rho_of(res, 2)[0] / np.linalg.norm(rho_of(res, 2)))) * np.sign(rho_of(res, 2)[1])
        wrapped = (180.0 - b2 + 180.0) % 360.0 - 180.0
        assert p['tops'][1][2] == pytest.approx(wrapped, abs=1e-8)


def test_erham_derived_header_equals_exact_values():
    #the values ERHAM derives from the written lines equal I_alpha and the F matrix of rotmoments
    for res, nrot in ((acet(), 1), (ma(), 2), (perox('peroxC1'), 2)):
        p = parse(rm.erham_block(res))
        v = rm.to_record(res).values
        rhos = [top_rho(l, top2=(k == 1 and p['nc'] == -1)) for k, l in enumerate(p['tops'])]
        ia, ang, f = erham_derived(p['abc'], rhos)
        if nrot == 1:
            assert ia[0] == pytest.approx(v['rotor1.I_alpha'], rel=1e-9)
            assert f[0] == pytest.approx(v['rotor1.F'], rel=1e-9)
        else:
            assert ia == pytest.approx([v['rotor1.I_alpha'], v['rotor2.I_alpha']], rel=1e-9)
            assert f == pytest.approx([v['coupling.F.1.1'], v['coupling.F.2.2'], v['coupling.F.1.2']], rel=1e-9)
        want = next(l for l in p['head'] if l.startswith('! ERHAM derives:'))
        assert f'{ia[0]:.6f}' in want and f'{f[0]:.2f}' in want


def test_dmse_header_f_numbers_equal_coupling():
    res = dmse()
    text = rm.erham_block(res)
    v = rm.to_record(res).values
    derived = next(l for l in text.split('\n') if l.startswith('! ERHAM derives:'))
    nums = [float(x) for x in re.findall(r'-?\d+\.\d+', derived.split("F1 F2 F'")[1])]
    assert nums == pytest.approx([v['coupling.F.1.1'], v['coupling.F.2.2'], v['coupling.F.1.2']], abs=0.006)


# ---- symmetry

@pytest.mark.parametrize('name, want', [
    ('peroxC2b', (2, -1, 'C2(b)')), ('peroxC2a', (2, 1, 'C2(a)')),
    ('peroxCsE1', (3, -1, 'sigma(bc)')), ('peroxCsE2', (3, 1, 'sigma(ac)')),
    ('peroxC2v', (-2, -1, 'C2(b)')), ('peroxC2va', (-2, 1, 'C2(a)')),
    #C2 along c and the trans C2h have no validated equivalent case: non-equivalent tops
    ('peroxC2', (1, -1, None)), ('peroxC2h', (-1, -1, None)),
    ('peroxC1', (1, -1, None)), ('peroxCs', (-1, -1, None))])
def test_synthetic_symmetry(name, want):
    res = perox(name)
    assert rm.erham_symmetry(res) == want
    p = parse(rm.erham_block(res))
    assert (p['iscd'], p['nc']) == want[:2]
    assert len(p['tops']) == (1 if abs(want[0]) >= 2 else 2) and not p['dummy']
    assert all(t[4] == (0 if want[0] < 0 else 1) for t in p['tops'])


@pytest.mark.parametrize('make, want', [
    (dmse, (-2, -1, 'C2(b)')), (ma, (-1, -1, None)), (acet, (-1, -1, None)),
    (lambda: calc(TAPE5, [0, 1, 2, 3]), (1, -1, None)), (lambda: calc(MNP, [8, 13, 14, 15]), (1, -1, None)),
    (lambda: calc(AAO, [17, 18, 19, 20]), (1, -1, None))])
def test_literature_symmetry(make, want):
    assert rm.erham_symmetry(make()) == want


def test_isotopologue_breaks_the_equivalence():
    assert rm.erham_symmetry(calc(DMSE, DMSE_TOPS, isotopes={1: 13})) == (-1, -1, None)
    results = [dmse(), calc(DMSE, DMSE_TOPS, isotopes={1: 13})]
    first, second = rm.erham_blocks(results).split('\n\n')
    assert 'ISCD = -2, NC = -1' in first and parse(first)['dummy'] is False and len(parse(first)['tops']) == 1
    assert 'ISCD = -1, NC = -1' in second and len(parse(second)['tops']) == 2
    assert first.split('\n')[0].endswith(', Parent') and 'C1-13' in second.split('\n')[0]


def unequal_kinetics(factor):
    """The DMSE record with I_alpha of top 2 scaled: rho relation intact, kinetics not."""
    rec = rm.to_record(dmse())
    rec.values['rotor2.I_alpha'] *= factor
    return rec


def test_equivalence_needs_equal_i_alpha():
    assert rm.erham_symmetry(unequal_kinetics(1 + 5e-5)) == (-2, -1, 'C2(b)')
    rec = unequal_kinetics(1 + 2e-4)
    assert rm.erham_symmetry(rec) == (-1, -1, None)
    p = parse(rm.erham_block(rec))
    assert (p['iscd'], p['nc'], len(p['tops'])) == (-1, -1, 2)
    with pytest.raises(ValueError, match='iscd -2 needs two symmetry-equivalent tops'):
        rm.erham_block(rec, iscd=-2)


def test_equivalence_needs_equal_periodicity():
    rel = rm.fitinput._erham_relations
    r = np.array([1.0, 0.5, 0.0])
    ops = rm.fitinput._ERHAM_OPS['C2(b)']
    assert rel(r, np.array(ops) * r, [1.0, 1.0], [3, 3]) == ['C2(b)', 'sigma(bc)']
    assert rel(r, np.array(ops) * r, [1.0, 1.0], [3, 2]) == []


def rotated_top_two(res, degrees):
    """The record of res with rho of top 2 turned about c: |rho| and I_alpha stay equal."""
    rec = rm.to_record(res)
    t = np.radians(degrees)
    ra, rb = rec.values['rotor2.rho_a'], rec.values['rotor2.rho_b']
    rec.values['rotor2.rho_a'] = np.cos(t) * ra - np.sin(t) * rb
    rec.values['rotor2.rho_b'] = np.sin(t) * ra + np.cos(t) * rb
    return rec


def test_near_symmetric_pair_names_the_relation():
    rec = rotated_top_two(perox('peroxC2b'), 0.03)
    assert rm.erham_symmetry(rec)[2] is None
    text = rm.erham_block(rec)
    note = [l for l in text.split('\n') if l.startswith('! tops 1 and 2 are within')]
    assert len(note) == 1 and len(note[0]) <= rm.fitinput.HEADER_MAX
    m = re.match(r'! tops 1 and 2 are within ([\d.]+) deg of the (C2\(b\)) relation; equivalent-top ISCD needs '
                 r'0\.01 deg \(symmetrize the structure to use it\)$', note[0])
    assert m and float(m[1]) == pytest.approx(0.03, rel=0.02)
    #beyond 1 deg, or equivalent, or forced: no note
    assert 'tops 1 and 2 are within' not in rm.erham_block(rotated_top_two(perox('peroxC2b'), 2.0))
    assert 'tops 1 and 2 are within' not in rm.erham_block(perox('peroxC2b'))
    assert 'tops 1 and 2 are within' not in rm.erham_block(rec, iscd=1)
    assert 'tops 1 and 2 are' not in rm.erham_block(perox('peroxC1'))


def test_pair_differing_only_in_i_alpha_gets_the_direction_note():
    text = rm.erham_block(unequal_kinetics(1 + 2e-3))
    assert any(l.startswith('! tops 1 and 2 follow the C2(b) relation in direction') for l in text.split('\n'))


def test_ring_methyls_of_35dma_are_resolved_and_printed():
    res = dma()
    for tops in ((1, 2), (1, 3), (2, 3)):
        code, nc, rel = rm.erham_symmetry(res, tops)
        text = rm.erham_block(res, tops)
        assert parse(text)['iscd'] == code and f'ISCD = {code}, NC = {nc}' in text


def test_forced_values():
    tape = calc(TAPE5, [0, 1, 2, 3])
    text = rm.erham_block(tape, iscd=-1)
    p = parse(text)
    assert p['iscd'] == -1 and p['tops'][0][3] == 0.0 and p['tops'][0][4] == 0
    warn = [l for l in p['head'] if l.startswith('! warning: ISCD -1 forces ALPHA = 0')]
    assert len(warn) == 1 and 'rho is 2.3' in warn[0]
    #forcing the value auto would choose is silent
    assert 'warning' not in rm.erham_block(tape, iscd=1) and 'warning' not in rm.erham_block(acet(), iscd=-1)
    with pytest.raises(ValueError, match='iscd 2 needs two symmetry-equivalent tops'):
        rm.erham_block(ma(), iscd=2)
    with pytest.raises(ValueError, match='iscd 3 needs two symmetry-equivalent tops'):
        rm.erham_block(perox('peroxC2b'), iscd=3)
    with pytest.raises(ValueError, match='iscd 2 needs two tops'):
        rm.erham_block(acet(), iscd=2)
    assert rm.erham_block(perox('peroxC2b'), iscd=2) == rm.erham_block(perox('peroxC2b'))
    #a symmetry-equivalent pair can still be written as non-equivalent tops
    forced = parse(rm.erham_block(dmse(), iscd=-1))
    assert (forced['iscd'], forced['nc'], len(forced['tops'])) == (-1, -1, 2)
    #a nonplanar pair forced to ISCD -2 drops the out-of-plane part, with a warning
    nonplanar = rm.erham_block(perox('peroxC2b'), iscd=-2)
    assert parse(nonplanar)['iscd'] == -2 and any(l.startswith('! warning: ISCD -2 forces ALPHA = 0')
                                                 for l in nonplanar.split('\n'))


def test_forced_projection_of_rho_along_c_raises():
    rec = rm.to_record(perox('peroxC1'))
    for key in ('rho_a', 'rho_b'):
        rec.values['rotor1.' + key] = 0.0
    with pytest.raises(ValueError, match='iscd -1 keeps only the ab-plane part of rho, and rho of top 1 lies along c'):
        rm.erham_block(rec, iscd=-1)
    text = rm.erham_block(rec, iscd=1)
    assert 'nan' not in text and parse(text)['tops'][0][2] == pytest.approx(90.0)


def test_iscd_plus_minus_4_only_when_forced():
    res = perox('peroxC2h')
    assert rm.erham_symmetry(res)[0] == -1
    for code in (-4, 4):
        text = rm.erham_block(res, iscd=code)
        p = parse(text)
        assert (p['iscd'], p['nc'], len(p['tops'])) == (code, -1, 1)
        assert any(l.startswith('! warning: ISCD +-4') for l in p['head'])
        assert not any(l.startswith('! ERHAM derives') for l in p['head'])
    with pytest.raises(ValueError, match='iscd 4 needs two symmetry-equivalent tops'):
        rm.erham_block(perox('peroxC1'), iscd=4)


def test_iscd_4_needs_the_inversion_image_out_of_the_plane():
    #ERHAM builds top 2 as -rho_1 for ISCD 4; the C2(c) image differs from it in rho_c
    gauche = perox('peroxC2')
    assert rm.fitinput._erham_tilt(rho_of(gauche)) > 1.0
    with pytest.raises(ValueError, match='iscd 4 needs two symmetry-equivalent tops.*C2\\(c\\)'):
        rm.erham_block(gauche, iscd=4)
    res = perox('peroxCi')
    assert rm.fitinput._erham_tilt(rho_of(res)) > 1.0
    assert np.allclose(rho_of(res, 2), -rho_of(res, 1), rtol=0, atol=1e-12)
    assert rm.erham_symmetry(res) == (1, -1, None)
    p = parse(rm.erham_block(res, iscd=4))
    assert (p['iscd'], p['nc'], len(p['tops'])) == (4, -1, 1)
    assert top_rho(p['tops'][0]) == pytest.approx(rho_of(res), rel=1e-10)


@pytest.mark.parametrize('bad', [0, -3, -5, 5, 'x', 1.0, True, None])
def test_unknown_iscd(bad):
    with pytest.raises(ValueError, match='unknown iscd'):
        rm.erham_block(acet(), iscd=bad)


# ---- periodicity

def test_periodicity():
    phenol = calc(PHENOL, [6, 12])
    with pytest.raises(ValueError, match='rotor 1 is not a methyl-type top: give periodicity'):
        rm.erham_block(phenol)
    text = rm.erham_block(phenol, periodicity=2)
    p = parse(text)
    assert p['tops'][0][0] == 2
    assert any(l.startswith('! warning: rotor 1 rho model angle') for l in p['head'])
    assert parse(rm.erham_block(acet()))['tops'][0][0] == 3
    assert parse(rm.erham_block(acet(), periodicity=6))['tops'][0][0] == 6
    #a deuterated methyl is still methyl-type
    assert parse(rm.erham_block(acet(isotopes={4: 2})))['tops'][0][0] == 3
    for bad in (0, -3, 2.5, True):
        with pytest.raises(ValueError, match='periodicity must be a positive integer'):
            rm.erham_block(acet(), periodicity=bad)
    both = rm.erham_block(ma(), periodicity=2)
    assert [t[0] for t in parse(both)['tops']] == [2, 2]


def rho_model_warning(text):
    head = text.split('\n')
    i = next(i for i, l in enumerate(head) if l.startswith('! warning: rotor 1 rho model angle'))
    return head[i + 1]


def test_equivalent_minima_clause_only_for_unequal_top_masses():
    ch2d = rm.erham_block(acet(isotopes={4: 2}))
    assert rho_model_warning(ch2d).endswith('as if it were one, and assumes equivalent minima')
    cd3 = rm.erham_block(acet(isotopes={4: 2, 5: 2, 6: 2}))
    assert rho_model_warning(cd3) == '! but ERHAM derives I_alpha and F as if it were one'


# ---- grammar

def check_grammar(text):
    assert text.isascii() and text.endswith('\n') and not text.endswith('\n\n')
    lines = text.split('\n')[:-1]
    head = [l for l in lines if l.startswith('!')]
    assert lines[:len(head)] == head
    #a header that reaches the cap has been cut
    assert all(l.startswith('! ') and len(l) < rm.fitinput.HEADER_MAX for l in head)
    assert 'not ERHAM input' in head[1] and 'no comment syntax' in head[1]
    body = lines[len(head):]
    assert ABC_LINE.match(body[-1]) and len(body[-1].split()) == 3
    for l in body[:-1]:
        assert l == DUMMY_LINE or DATA_LINE.match(l)
    assert not any(l.startswith('!') for l in body)
    assert '-0.0000000000' not in text and '-0.000000000000' not in text and '-0.000000 ' not in text


def test_grammar():
    for res in (acet(), ma(), dmse(), perox('peroxC1'), calc(TAPE5, [0, 1, 2, 3]), perox('peroxC2a'), perox('peroxCs')):
        check_grammar(rm.erham_block(res))
    #with the rho-model-angle warning
    check_grammar(rm.erham_block(calc(PHENOL, [6, 12]), periodicity=2))
    check_grammar(rm.erham_block(acet(isotopes={5: 2})))
    check_grammar(rm.erham_block(calc(PHENOL, [6, 12]), periodicity=2))
    check_grammar(rm.erham_block(perox('peroxC2h'), iscd=-4))


def test_header_text_is_sanitized(tmp_path):
    syms, xyz = read_xyz(ACET)
    path = write_xyz(tmp_path / 'a.xyz', syms, xyz, name='a/b & c$d é')
    text = rm.erham_block(rm.compute(str(path), rotor_atoms=ROTOR))
    assert text.split('\n')[0] == f'! rotmoments {rm.__version__} ERHAM parameter lines: a/b & c$d ?, Parent'
    check_grammar(text)


def test_data_lines_exact_text_for_acetaldehyde():
    text = rm.erham_block(acet())
    lines = text.rstrip('\n').split('\n')
    assert lines[-3] == '3  0.331378528154  1  -175.6759820915  1  0.0000000000  0   top 1  N RHO IVRHO BETA IVBET ALPHA IVALP'
    assert lines[-2] == DUMMY_LINE and lines[-1] == '56847.187147  10126.320261  9076.514002'
    assert '! ERHAM derives: I_alpha 3.191302 amu A^2; F 230823.94 MHz' in lines
    assert '! rotmoments exact: I_alpha 3.191302 amu A^2; F 230823.94 MHz' in lines


def test_tolerances():
    assert rm.ERHAM_PLANE_TOL == 0.01 and rm.ERHAM_EQUIV_TOL == 0.01
    assert rm.ERHAM_ISCD == (-4, -2, -1, 1, 2, 3, 4)


# ---- input paths, batch, invariance

def test_all_input_paths_agree(tmp_path):
    for res, kw in ((acet(), {}), (ma(), {}), (perox('peroxC2b'), {}), (dmse(), {'iscd': -1}),
                    (calc(PHENOL, [6, 12]), {'periodicity': 2})):
        want = rm.erham_block(res, **kw)
        rec = rm.to_record(res)
        rm.write_csv(res, tmp_path / 'a.csv')
        rm.to_json(res, tmp_path / 'a.json')
        for obj in (rec, rm.to_table(res), rm.to_table(rec), rm.read_csv(tmp_path / 'a.csv'),
                    rm.from_json(tmp_path / 'a.json'), rm.from_json((tmp_path / 'a.json').read_text())):
            assert rm.erham_block(obj, **kw) == want


def test_all_batch_input_paths_agree(tmp_path):
    results = [dmse(), calc(DMSE, DMSE_TOPS, isotopes={1: 13}), calc(DMSE, DMSE_TOPS, isotopes={0: 77})]
    want = rm.erham_blocks(results)
    assert len(want.split('\n\n')) == 3
    recs = [rm.to_record(r) for r in results]
    rm.write_csv(results, tmp_path / 'b.csv')
    rm.to_json(results, tmp_path / 'b.json')
    for objs in (recs, [rm.to_table(r) for r in results], rm.batch_table(recs),
                 rm.read_csv(tmp_path / 'b.csv'), rm.from_json(tmp_path / 'b.json')):
        assert rm.erham_blocks(objs) == want


def test_batch_blocks_are_the_single_blocks():
    results = [acet(), acet(isotopes={0: 13}), acet(isotopes={4: 2})]
    assert rm.erham_blocks(results) == '\n'.join(rm.erham_block(r) for r in results)
    assert rm.erham_blocks(results[0]) == rm.erham_block(results[0])


def values_of(text):
    p = parse(text)
    return [x for t in p['tops'] for x in t[1:4]] + list(p['abc']), (p['iscd'], p['nc'])


def test_rotation_translation_invariance(tmp_path, rng):
    for path, rotor in ((ACET, ROTOR), (MA, MA_TOPS), (TAPE5, [0, 1, 2, 3])):
        syms, c = read_xyz(path)
        want, codes = values_of(rm.erham_block(calc(path, rotor)))
        for trial in range(2):
            moved = write_xyz(tmp_path / f'r{trial}.xyz', syms, c @ random_rotation(rng).T + rng.normal(size=3) * 5)
            got, got_codes = values_of(rm.erham_block(calc(moved, rotor)))
            assert got_codes == codes
            assert got == pytest.approx(want, abs=1e-7)


def test_atom_permutation_changes_only_the_axis_signs(tmp_path):
    #the frame atoms after the tops are reversed; the principal axes may change sign as a whole
    syms, c = read_xyz(MA)
    n = len(syms)
    perm = list(range(11)) + list(range(n - 1, 10, -1))
    path = write_xyz(tmp_path / 'p.xyz', [syms[i] for i in perm], c[perm])
    base, perm_res = ma(), calc(path, MA_TOPS)
    assert rm.erham_symmetry(perm_res) == rm.erham_symmetry(base)
    a, b = parse(rm.erham_block(base)), parse(rm.erham_block(perm_res))
    assert b['abc'] == pytest.approx(a['abc'], abs=1e-6)
    r_a = [rho_of(base, k) for k in (1, 2)]
    r_b = [rho_of(perm_res, k) for k in (1, 2)]
    for x, y in zip(r_a, r_b):
        assert np.linalg.norm(x) == pytest.approx(np.linalg.norm(y), rel=1e-10)
        assert np.abs(x) == pytest.approx(np.abs(y), abs=1e-9)
    assert r_a[0] @ r_a[1] == pytest.approx(r_b[0] @ r_b[1], rel=1e-9)


# ---- several rotors and errors

def test_three_rotors_need_a_selection():
    res = dma()
    with pytest.raises(ValueError, match='covers one or two tops; this calculation has 3'):
        rm.erham_block(res)
    with pytest.raises(ValueError, match='covers one or two tops; this calculation has 3'):
        rm.erham_blocks([res])


def test_selected_top_equals_the_one_rotor_run():
    res = dma()
    body = lambda t: [l for l in t.split('\n') if not l.startswith('! ')]
    for k, top in enumerate(DMA_TOPS, 1):
        one = rm.erham_block(calc(DMA, top))
        sel = rm.erham_block(res, tops=(k,))
        assert body(sel) == body(one)
        assert f'the 2 other rotors of this calculation are frozen in the frame' in sel
        assert rm.erham_block(res, tops=k) == sel
    two_rotors = dmse()
    one_of_two = rm.erham_block(two_rotors, tops=(2,))
    assert body(one_of_two) == body(rm.erham_block(calc(DMSE, DMSE_TOPS[1])))
    assert 'the 1 other rotor of this calculation is frozen' in one_of_two


def test_selected_pair_order_sets_line_3a():
    res = dma()
    body = lambda t: [l for l in t.split('\n') if not l.startswith('! ')]
    fwd, rev = body(rm.erham_block(res, tops=(2, 3))), body(rm.erham_block(res, tops=(3, 2)))
    assert fwd[0] != rev[0]
    assert fwd[0] == body(rm.erham_block(res, tops=(2,)))[0]
    assert rev[0] == body(rm.erham_block(res, tops=(3,)))[0]
    assert body(rm.erham_block(res, tops=(2, 1)))[0] == body(rm.erham_block(res, tops=(2,)))[0]
    #the same pair from the three-rotor run and from a calculation that lists only the pair
    pair = calc(DMA, [DMA_TOPS[1], DMA_TOPS[2]])
    assert body(rm.erham_block(res, tops=(2, 3))) == body(rm.erham_block(pair))


def test_errors(tmp_path):
    with pytest.raises(ValueError, match='needs a rotor'):
        rm.erham_block(rm.compute(str(ACET)))
    with pytest.raises(ValueError, match='needs a rotor'):
        rm.erham_symmetry(rm.compute(str(ACET)))
    with pytest.raises(ValueError, match='no calculations'):
        rm.erham_blocks([])
    for bad in ((3,), (0,), (1, 1), (1, 2, 3), (1.0,), (True,), ()):
        with pytest.raises(ValueError, match='tops'):
            rm.erham_block(acet(), tops=bad)
    for bad in ((0, 1), (1, 4)):
        with pytest.raises(ValueError, match='different rotor numbers from 1 to 3'):
            rm.erham_block(dma(), tops=bad)
    rec = rm.to_record(acet())
    linear = rm.Record(rec.metadata, {**rec.values, 'A': float('inf')})
    with pytest.raises(ValueError, match='ERHAM cannot model a linear molecule'):
        rm.erham_block(linear)
    zero = rm.Record(rec.metadata, {**rec.values, 'rotor1.rho_a': 0.0, 'rotor1.rho_b': 0.0, 'rotor1.rho_c': 0.0})
    with pytest.raises(ValueError, match='nonzero rho'):
        rm.erham_block(zero)


# ---- ERHAM itself (optional)

ERHAM_BIN = os.environ.get('ROTMOMENTS_ERHAM')
needs_erham = pytest.mark.skipif(not ERHAM_BIN or not os.access(ERHAM_BIN or '', os.X_OK),
                                 reason='ROTMOMENTS_ERHAM does not name an executable')
CM1 = 29979.2458
BLOCKS_ONE = [(0, 0), (1, 0)]
BLOCKS_TWO = [(0, 0), (0, 1), (1, 0), (1, 1), (1, 2)]
QS = [(1, 0), (0, 1), (1, 1), (1, -1)]


def run_erham(tmp_path, deck, tag):
    """ERHAM V16g-R3 reads the deck and output file names from standard input, one directory per run.
    PROSPE's source reuses the Fortran units 5 and 6 for the deck and output, which gfortran also uses
    for standard input and output: build it with the deck and output on other units (55 and 66), the
    two file names read before any OPEN, and a RANDOM(R4) shim, with
    gfortran -O2 -std=legacy -fno-automatic erham.for shims.f90 -o erham"""
    d = tmp_path / tag
    d.mkdir()
    (d / 'x.in').write_text(deck)
    subprocess.run([ERHAM_BIN], input='x.in\nx.out\n', capture_output=True, text=True, cwd=d, timeout=1800, check=False)
    return (d / 'x.out').read_text()


def data_and_abc(text):
    lines = [l for l in text.splitlines() if not l.startswith('!')]
    return lines[:-1], lines[-1]


def derived_section(out):
    s = out.split('DERIVED PARAMETERS', 1)[1].split('PREDICTIONS')[0]
    nums = [float(x) for x in re.findall(r'(-?\d+\.\d+)\s+-?\d+\.\d+', s)]
    keys = ['Ia1', 'Ia2', 'Ir1', 'Ir2', 'Ir12', 'A1', 'B1', 'C1', 'A2', 'B2', 'C2', 'alq1', 'alq2', 'omega',
            'F1', 'F2', 'F12']
    return dict(zip(keys, nums))


def derived_deck(text, p):
    l3, abc = data_and_abc(text)
    return '\n'.join([' derived parameters check', f'{p["iscd"]} {p["nc"]} 1 0 0 0 1. 0. 0. 10.', *l3,
                      '1 0 0. 0. 0.', abc, '0. 0. 0. 0. 0.', '0. 0. 0. 0. 0. 0. 0.', '0 ' * 14 + '0',
                      '1 0 1 0 0 0 -100. 0 1.', '0 0 0 0 0 0 0. 0 0.', '-1 0 0 0',
                      '-1 0 0 0 0 0 0. 0. 0.']) + '\n'


@needs_erham
@pytest.mark.parametrize('make', [acet, lambda: calc(TAPE5, [0, 1, 2, 3]), ma, dmse,
                                  lambda: perox('peroxC1'), lambda: perox('peroxC2b'), lambda: perox('peroxC2a'),
                                  lambda: perox('peroxCsE1'), lambda: perox('peroxCsE2'), lambda: perox('peroxC2v'),
                                  lambda: perox('peroxC2va')])
def test_erham_derived_parameters_match(tmp_path, make):
    res = make()
    text = rm.erham_block(res)
    p = parse(text)
    out = run_erham(tmp_path, derived_deck(text, p), 'derived')
    assert re.search(r'SYMMETRY PARAMETER \(ISCD\)\s+' + str(p['iscd']), out)
    d = derived_section(out)
    v = rm.to_record(res).values
    abc = np.array([v[k] for k in 'ABC'])
    ntop = len(res.rotors)
    rhos = [rho_of(res, i + 1) for i in range(ntop)]
    if p['iscd'] < 0:
        rhos = [np.linalg.norm(r) * np.array([r[0], r[1], 0.0]) / np.hypot(r[0], r[1]) for r in rhos]
    ia, ang, f = erham_derived(abc, rhos)
    assert d['Ia1'] == pytest.approx(ia[0], abs=2e-6)
    assert [d['A1'], d['B1'], d['C1']] == pytest.approx(list(ang[0]), abs=2e-6)
    assert d['F1'] == pytest.approx(f[0], abs=0.02)
    symmetric = all(v[f'rotor{i + 1}.rho_model_angle'] < rm.fitinput.SYMMETRIC_TOP_TOL for i in range(ntop))
    if symmetric:
        assert d['F1'] == pytest.approx(v['rotor1.F'] if ntop == 1 else v['coupling.F.1.1'], abs=0.02)
    if ntop == 2:
        assert d['Ia2'] == pytest.approx(ia[1], abs=2e-6)
        assert [d['A2'], d['B2'], d['C2']] == pytest.approx(list(ang[1]), abs=2e-6)
        assert [d['F2'], d['F12']] == pytest.approx(f[1:], abs=0.02)
        if symmetric:
            assert [d['F2'], d['F12']] == pytest.approx([v['coupling.F.2.2'], v['coupling.F.1.2']], abs=0.02)


def j_matrices(J):
    K = np.arange(-J, J + 1)
    Jp = np.zeros((2 * J + 1, 2 * J + 1), complex)
    for i, k in enumerate(K[:-1]):
        Jp[i + 1, i] = np.sqrt(J * (J + 1) - k * (k + 1))
    return np.diag(K).astype(complex), (Jp + Jp.conj().T) / 2, (Jp - Jp.conj().T) / 2j


def exact_one_top(J, s, abc, F, rho, V3, kmax=12):
    """A Pa^2 + B Pb^2 + C Pc^2 + F (p - rho.P)^2 + V3/2 (1 - cos 3 gamma) in the principal axes
    (z, x, y) = (a, b, c), basis exp(i (3k + s) gamma) |J K>."""
    Pa, Pb, Pc = j_matrices(J)
    P = [Pa, Pb, Pc]
    n = 2 * J + 1
    rot = sum(abc[g] * P[g] @ P[g] for g in range(3))
    rP = sum(rho[g] * P[g] for g in range(3))
    ks = np.arange(-kmax, kmax + 1)
    m = len(ks)
    H = np.zeros((m * n, m * n), complex)
    for i, k in enumerate(ks):
        Q = (3 * k + s) * np.eye(n) - rP
        H[i * n:(i + 1) * n, i * n:(i + 1) * n] = rot + F * Q @ Q + V3 / 2 * np.eye(n)
        if i + 1 < m:
            H[i * n:(i + 1) * n, (i + 1) * n:(i + 2) * n] = -V3 / 4 * np.eye(n)
            H[(i + 1) * n:(i + 2) * n, i * n:(i + 1) * n] = -V3 / 4 * np.eye(n)
    return np.linalg.eigvalsh(H)[:n]


def exact_two_tops(J, s1, s2, abc, Fm, rhos, V3s, kmax=6):
    """sum_g B_g P_g^2 + sum_ij F_ij (p_i - rho_i.P)(p_j - rho_j.P) + sum_i V3_i/2 (1 - cos 3 gamma_i)."""
    Pa, Pb, Pc = j_matrices(J)
    P = [Pa, Pb, Pc]
    n = 2 * J + 1
    ks = np.arange(-kmax, kmax + 1)
    m = len(ks)
    Im, In = np.eye(m), np.eye(n)
    rot = sum(abc[g] * P[g] @ P[g] for g in range(3))
    rP = [sum(rhos[i][g] * P[g] for g in range(3)) for i in range(2)]
    p1 = np.kron(np.kron(np.diag(3.0 * ks + s1), Im), In)
    p2 = np.kron(np.kron(Im, np.diag(3.0 * ks + s2)), In)
    Q = [p1 - np.kron(np.kron(Im, Im), rP[0]), p2 - np.kron(np.kron(Im, Im), rP[1])]
    H = np.kron(np.kron(Im, Im), rot).astype(complex)
    for i in range(2):
        for j in range(2):
            H += Fm[i][j] * Q[i] @ Q[j]
    off = np.diag(np.ones(m - 1), 1) + np.diag(np.ones(m - 1), -1)
    eye = np.eye(m * m * n)
    H += V3s[0] / 2 * (eye - np.kron(np.kron(off / 2, Im), In)) + V3s[1] / 2 * (eye - np.kron(np.kron(Im, off / 2), In))
    return np.linalg.eigvalsh(H)[:n]


def levels_deck(text, p, eps, blocks, jmax):
    l3, abc = data_and_abc(text)
    lines = [' levels check', f'{p["iscd"]} {p["nc"]} 1 0 0 0 1.0 1.0 1.0 10.', *l3, f'0 {jmax} 0.001 9999999. 0.0',
             abc, '0. 0. 0. 0. 0.', '0. 0. 0. 0. 0. 0. 0.', '0 ' * 14 + '0']
    lines += [f'{q1} {q2} 1 0 0 0 {e:.10e} 0 1.0' for (q1, q2), e in eps]
    lines.append('0 0 0 0 0 0 0. 0 0.')
    lines += [f'{s1} {s2} 1 1' for s1, s2 in blocks]
    lines += ['-1 0 0 0', '-1 0 0 0 0 0 0. 0. 0.']
    return '\n'.join(lines) + '\n'


def erham_levels(out):
    """{(IS1, IS2): {J: [E]}} in MHz from the PREDICTIONS section."""
    res, cur, J = {}, None, None
    for line in out.split(' PREDICTIONS', 1)[1].splitlines():
        m = re.match(r'\s*VIBRATIONAL STATE\s+\d+\s+IS1\s*(\d+)\s+IS2\s*(\d+)', line)
        if m:
            cur, J = res.setdefault((int(m[1]), int(m[2])), {}), None
            continue
        m = re.match(r'\s*J =\s*(\d+)\s*$', line)
        if m and cur is not None:
            J = int(m[1])
            cur[J] = []
            continue
        if cur is not None and J is not None:
            vals = re.findall(r'(-?\d+\.\d{3})-?', line)
            if vals and not re.search(r'[A-Za-z]', line):
                cur[J] += [float(x) for x in vals]
            else:
                J = None
    return res


@needs_erham
def test_erham_levels_one_top(tmp_path):
    res = acet()
    v = rm.to_record(res).values
    abc = np.array([v[k] for k in 'ABC'])
    rho, F = rho_of(res), v['rotor1.F']
    V3 = 800.0 * CM1
    jmax = 4
    ex = {s: {J: np.sort(exact_one_top(J, s, abc, F, rho, V3)) for J in range(jmax + 1)} for s in (0, 1)}
    eps = -(ex[1][0][0] - ex[0][0][0]) / 3
    text = rm.erham_block(res)
    out = run_erham(tmp_path, levels_deck(text, parse(text), [((1, 0), eps)], BLOCKS_ONE, jmax), 'one')
    lv = erham_levels(out)
    worst = max(np.max(np.abs((np.array(lv[(1, 0)][J]) - np.array(lv[(0, 0)][J])) - (ex[1][J] - ex[0][J])))
                for J in range(jmax + 1))
    #wrong rho (x 1.01) or beta from b gives errors of 1.8 MHz and more
    assert worst < 0.5


@needs_erham
def test_erham_levels_two_tops(tmp_path):
    res = ma()
    v = rm.to_record(res).values
    abc = np.array([v[k] for k in 'ABC'])
    rhos = [rho_of(res, 1), rho_of(res, 2)]
    Fm = np.array([[v['coupling.F.1.1'], v['coupling.F.1.2']], [v['coupling.F.1.2'], v['coupling.F.2.2']]])
    V3s = [500.0 * CM1, 600.0 * CM1]
    jmax = 3
    ex = {(b, J): np.sort(exact_two_tops(J, *b, abc, Fm, rhos, V3s)) for b in BLOCKS_TWO for J in range(jmax + 1)}
    ex0 = {b: ex[(b, 0)][0] for b in BLOCKS_TWO}
    mat = np.array([[2 * (np.cos(2 * np.pi * (s1 * q1 + s2 * q2) / 3) - 1) for q1, q2 in QS] for s1, s2 in BLOCKS_TWO[1:]])
    eps = np.linalg.solve(mat, np.array([ex0[b] - ex0[(0, 0)] for b in BLOCKS_TWO[1:]]))
    text = rm.erham_block(res)
    p = parse(text)
    out = run_erham(tmp_path, levels_deck(text, p, list(zip(QS, eps)), BLOCKS_TWO, jmax), 'two')
    lv = erham_levels(out)
    for blk in ((1, 1), (1, 2)):
        worst = max(np.max(np.abs((np.array(lv[blk][J]) - np.array(lv[(0, 0)][J])) - (ex[(blk, J)] - ex[((0, 0), J)])))
                    for J in range(jmax + 1))
        #swapped species labels would be off by 17 MHz
        assert worst < 0.1, (blk, worst)


BLOCKS_EQUIV = [(0, 0), (0, 1), (1, 1), (1, 2)]
QS_EQUIV = [(1, 0), (1, 1), (1, -1)]


def equivalent_eps(ex0):
    """eps_10, eps_11, eps_1-1 of equivalent tops from the J = 0 levels: ERHAM lets eps_10 also act as
    eps_01, and counts (1, 1) and (1, -1) once."""
    rows = []
    for s1, s2 in BLOCKS_EQUIV[1:]:
        row = []
        for q1, q2 in QS_EQUIV:
            x = 2 * (np.cos(2 * np.pi * (s1 * q1 + s2 * q2) / 3) - 1)
            if abs(q2) != q1:
                x += 2 * (np.cos(2 * np.pi * (s1 * q2 + s2 * q1) / 3) - 1)
            row.append(x)
        rows.append(row)
    return np.linalg.solve(np.array(rows), np.array([ex0[b] - ex0[(0, 0)] for b in BLOCKS_EQUIV[1:]]))


def equivalent_errors(tmp_path, text, abc, Fm, rhos, tag, jmax=3):
    """Max |ERHAM - exact| of the (0,1), (1,1), (1,2) splittings (MHz) for a block with line 3a only,
    the exact Hamiltonian taking both rho vectors, V3 = 300 cm-1 and eps from its J = 0 levels."""
    V3s = [300.0 * CM1] * 2
    ex = {(b, J): np.sort(exact_two_tops(J, *b, abc, Fm, rhos, V3s)) for b in BLOCKS_EQUIV for J in range(jmax + 1)}
    eps = equivalent_eps({b: ex[(b, 0)][0] for b in BLOCKS_EQUIV})
    p = parse(text)
    assert len(p['tops']) == 1
    lv = erham_levels(run_erham(tmp_path, levels_deck(text, p, list(zip(QS_EQUIV, eps)), BLOCKS_EQUIV, jmax), tag))
    return [max(np.max(np.abs((np.array(lv[b][J]) - np.array(lv[(0, 0)][J])) - (ex[(b, J)] - ex[((0, 0), J)])))
                for J in range(jmax + 1)) for b in BLOCKS_EQUIV[1:]]


@needs_erham
@pytest.mark.parametrize('name', ['peroxC2b', 'peroxC2va', 'peroxCsE1'])
def test_erham_levels_equivalent_tops(tmp_path, name):
    """ERHAM builds top 2 from line 3a alone: its levels must follow the exact Hamiltonian of both tops.
    A wrong NC is off by 100 MHz or more for these tops."""
    res = perox(name)
    v = rm.to_record(res).values
    abc = np.array([v[k] for k in 'ABC'])
    Fm = np.array([[v['coupling.F.1.1'], v['coupling.F.1.2']], [v['coupling.F.1.2'], v['coupling.F.2.2']]])
    worst = equivalent_errors(tmp_path, rm.erham_block(res), abc, Fm, [rho_of(res, 1), rho_of(res, 2)], 'equiv')
    assert max(worst) < 1.5, worst


@needs_erham
def test_erham_iscd_4_builds_the_inversion_image(tmp_path):
    """ISCD 4 (NC -1) with a nonplanar rho: ERHAM's top 2 is -rho_1, not the C2(c) image (synthetic
    constants with large rho_b and rho_c, where the two images differ by about 30 MHz)."""
    abc = np.array([10000.0, 4000.0, 3000.0])
    Fm = np.array([[160000.0, -8000.0], [-8000.0, 160000.0]])
    rho = np.array([0.05, 0.04, 0.05])
    r, b, a = rm.fitinput._erham_angles(rho, False)
    text = '\n'.join(['! input 2 (line 2 of the deck): ISCD = 4, NC = -1; synthetic',
                      rm.fitinput._erham_line(3, r, b, a, 1, 'top 1'), '10000.0  4000.0  3000.0']) + '\n'
    inversion = equivalent_errors(tmp_path, text, abc, Fm, [rho, -rho], 'i')
    c2c = equivalent_errors(tmp_path, text, abc, Fm, [rho, np.array([-1.0, -1.0, 1.0]) * rho], 'c2c')
    assert max(inversion) < 1.5 and min(c2c[1:]) > 10.0, (inversion, c2c)
