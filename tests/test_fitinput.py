"""XIAM parameter block: values, grammar, representation choice, input paths,
invariance, batch output, errors and (optionally) XIAM itself."""
import os
import re
import subprocess

import numpy as np
import pytest

import rotmoments as rm
from conftest import DATA, ROOT, random_rotation, read_xyz, write_xyz
from test_multirotor import three_tops  # noqa: F401  (fixture)

ACET = DATA / 'acetaldehyde.xyz'
ROTOR = [1, 4, 5, 6]

#acetaldehyde, rotor 1,4,5,6 (the block without its version line)
ACET_BLOCK = """\
\\ representation Ir (x=b y=c z=a)
\\ top 1: rotor atoms 1,4,5,6, axis principal, I_alpha 3.191302 amu A^2
\\ XIAM derives: F_1 230.823939501 GHz, rho_1 0.331378528, beta_1 3.066124304 rad, gamma_1 3.141592088 rad
\\ exact kinetics: F 230.823939501 GHz, rho model angle 0.0000 deg
\\ not set: V1n_1 (V3, GHz) and all distortion, coupling, quadrupole and dipole terms
BJ              9.601417131  ! GHz
BK             47.245770016  ! GHz
B-              0.524903130  ! GHz
F0_1          158.361375123  ! GHz
delta_1         2.740170366  ! rad
epsil_1         3.141592023  ! rad
"""

VALUE_LINE = re.compile(r'^(BJ|BK|B-|F0_\d|delta_\d|epsil_\d|F_\d|F12|rho_\d|beta_\d|gamma_\d) +(-?\d+\.\d{9})  ! (GHz|rad|dimensionless)$')


def acet(**kw):
    return rm.compute(str(ACET), rotor_atoms=ROTOR, **kw)


def value_lines(text):
    """{name: float} of the value lines of a block."""
    out = {}
    for line in text.splitlines():
        m = VALUE_LINE.match(line)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def methyl(c, u):
    """The three H atoms of a methyl group on carbon c, pointing along u."""
    u = np.asarray(u, float) / np.linalg.norm(u)
    p = np.cross(u, [0, 0, 1.0])
    if np.linalg.norm(p) < 0.1:
        p = np.cross(u, [1.0, 0, 0])
    p /= np.linalg.norm(p)
    q = np.cross(u, p)
    th = np.radians(70.5)
    return [c + 1.09 * (np.cos(th) * u + np.sin(th) * (np.cos(2 * np.pi * k / 3) * p + np.sin(2 * np.pi * k / 3) * q))
            for k in range(3)]


def top_molecule(tmp_path, name, frame, cpos, u):
    """An xyz file of a frame plus a methyl top (C, H, H, H last); returns its path and rotor atoms."""
    cpos = np.asarray(cpos, float)
    syms = [s for s, _ in frame] + ['C', 'H', 'H', 'H']
    coords = np.array([np.asarray(x, float) for _, x in frame] + [cpos] + methyl(cpos, u))
    n = len(syms)
    return write_xyz(tmp_path / f'{name}.xyz', syms, coords), list(range(n - 4, n))


@pytest.fixture
def b_top(tmp_path):
    """Methyl along the b axis (C2 axis of a CCl2 frame)."""
    return top_molecule(tmp_path, 'btop', [('C', [0, 0, 0]), ('Cl', [1.9, -0.6, 0]), ('Cl', [-1.9, -0.6, 0])],
                        [0, 1.5, 0], [0, 1, 0])


@pytest.fixture
def c_top(tmp_path):
    """Methyl along the c axis, normal to a planar CClClBr frame."""
    return top_molecule(tmp_path, 'ctop', [('C', [0, 0, 0]), ('Cl', [1.8, 0, 0]), ('Cl', [-0.9, 1.56, 0]),
                                           ('Br', [-0.9, -1.56, 0])], [0, 0, 1.5], [0, 0, 1])


# ---- values and grammar

def test_acetaldehyde_block():
    text = rm.xiam_block(acet())
    first, rest = text.split('\n', 1)
    assert first == f'\\ rotmoments {rm.__version__} XIAM parameter block: acetaldehyde, Parent'
    assert rest == ACET_BLOCK


def test_values_match_record():
    rec = rm.to_record(acet())
    v = rec.values
    got = value_lines(rm.xiam_block(rec))
    want = {'BJ': v['xiam.Ir.BJ'] / 1e3, 'BK': v['xiam.Ir.BK'] / 1e3, 'B-': v['xiam.Ir.B_minus'] / 1e3,
            'F0_1': v['rotor1.F0'] / 1e3, 'delta_1': np.radians(v['rotor1.xiam.Ir.delta']),
            'epsil_1': np.radians(v['rotor1.xiam.Ir.epsilon'])}
    assert got.keys() == want.keys()
    for k in want:
        assert got[k] == pytest.approx(want[k], abs=5e-10), k


def check_grammar(text, names):
    lines = text.split('\n')
    assert lines[-1] == '' and text.endswith('\n') and not text.endswith('\n\n')
    lines = lines[:-1]
    assert text.isascii()
    seen = []
    for i, line in enumerate(lines):
        assert line != ''
        if line.startswith('\\ '):
            assert not seen, 'a header line after a value line'
            assert len(line) <= 200
        else:
            assert VALUE_LINE.match(line), line
            seen.append(line.split()[0])
        assert not line.startswith(('!', '{', '\\\\')) and not re.match(r'^\s*[!{}]', line)
    assert seen == names
    assert VALUE_LINE.match(lines[-1]), 'the block must end with a value line'
    assert "'" not in text and '{' not in text and '}' not in text
    assert '-0.000000000' not in text


@pytest.mark.parametrize('rep', ['auto', 'Ir', 'IIr', 'IIIr', 'Il', 'IIl', 'IIIl'])
def test_grammar_model(rep):
    check_grammar(rm.xiam_block(acet(), rep), ['BJ', 'BK', 'B-', 'F0_1', 'delta_1', 'epsil_1'])


def test_grammar_exact_and_rigid():
    check_grammar(rm.xiam_block(acet(), kinetics='exact'), ['BJ', 'BK', 'B-', 'F_1', 'rho_1', 'beta_1', 'gamma_1'])
    rigid = rm.xiam_block(rm.compute(str(ACET)))
    check_grammar(rigid, ['BJ', 'BK', 'B-'])
    assert rigid.split('\n')[1] == '\\ representation Ir (x=b y=c z=a)'
    assert len([l for l in rigid.splitlines() if l.startswith('\\')]) == 2


def test_no_negative_zero():
    from rotmoments import fitinput
    assert fitinput._num(-1e-12) == '0.000000000'
    assert fitinput._line('BJ', -4e-10, 'GHz') == 'BJ              0.000000000  ! GHz'


def test_header_is_ascii_and_truncated(tmp_path):
    rec = rm.to_record(acet())
    rec.metadata['molecule'] = 'café\nx' + 'y' * 400
    text = rm.xiam_block(rec)
    assert text.isascii()
    head = text.split('\n')[0]
    assert head.startswith('\\ rotmoments') and 'caf??' in head and len(head) == 200


def test_derived_header_matches_record():
    rec = rm.to_record(acet())
    v = rec.values
    for rep in ('Ir', 'IIr', 'IIIl'):
        line = next(l for l in rm.xiam_block(rec, rep).splitlines() if l.startswith('\\ XIAM derives'))
        nums = [float(x) for x in re.findall(r'-?\d+\.\d{9}', line)]
        rho = np.linalg.norm(np.array([v['rotor1.lambda_a'], v['rotor1.lambda_b'], v['rotor1.lambda_c']])
                             * np.array([v['A'], v['B'], v['C']]) / v['rotor1.F0'])
        assert nums == pytest.approx([v['rotor1.F_xiam_model'] / 1e3, rho, np.radians(v[f'rotor1.xiam.{rep}.beta']),
                                      np.radians(v[f'rotor1.xiam.{rep}.gamma'])], abs=5e-10)


def test_exact_header_gives_geometry_values():
    text = rm.xiam_block(acet(), kinetics='exact')
    line = next(l for l in text.splitlines() if l.startswith('\\ geometry:'))
    v = rm.to_record(acet()).values
    nums = [float(n) for n in re.findall(r'-?\d+\.\d{9}', line)]
    assert nums == pytest.approx([v['rotor1.F0'] / 1e3, np.radians(v['rotor1.xiam.Ir.delta']),
                                  np.radians(v['rotor1.xiam.Ir.epsilon'])], abs=5e-10)
    assert 'rho model angle is nonzero' in line
    assert 'geometry:' not in rm.xiam_block(acet())


def test_exact_kinetics_block():
    #an OH-type 3-atom top is not needed: any rotor whose exact rho differs from the model shows the difference
    x = rm.compute(str(DATA / 'phenol_rs_larsen1979.xyz'), rotor_atoms=[6, 12])
    v = rm.to_record(x).values
    assert v['rotor1.rho_model_angle'] > 1e-3
    rep = rm.xiam_representation(x, 'exact')
    got = value_lines(rm.xiam_block(x, rep, kinetics='exact'))
    assert got['F_1'] == pytest.approx(v['rotor1.F'] / 1e3, abs=5e-10)
    assert got['rho_1'] == pytest.approx(v['rotor1.rho'], abs=5e-10)
    ax = rm.results.REPRESENTATIONS[rep]
    lam = np.array([v['rotor1.lambda_a'], v['rotor1.lambda_b'], v['rotor1.lambda_c']])[ax]
    rho = np.array([v['rotor1.rho_a'], v['rotor1.rho_b'], v['rotor1.rho_c']])[ax]
    _, _, beta, gamma = rm.xiam_angles(lam, rho)
    assert got['beta_1'] == pytest.approx(beta, abs=5e-10)
    assert got['gamma_1'] == pytest.approx(gamma, abs=5e-10)
    model = value_lines(rm.xiam_block(x, rep))
    assert model['F0_1'] == pytest.approx(v['rotor1.F0'] / 1e3, abs=5e-10)
    assert abs(got['F_1'] - v['rotor1.F_xiam_model'] / 1e3) > 1e-6


def test_derived_header_asymmetric_rotor():
    #CH2D: the exact rho differs from the symmetric-top model, and the header carries the model
    rec = rm.to_record(acet(isotopes={5: 2}))
    v = rec.values
    assert v['rotor1.rho_model_angle'] > 0.1
    model = np.linalg.norm(np.array([v['rotor1.lambda_a'], v['rotor1.lambda_b'], v['rotor1.lambda_c']])
                           * np.array([v['A'], v['B'], v['C']]) / v['rotor1.F0'])
    assert abs(model - v['rotor1.rho']) > 1e-5
    line = next(l for l in rm.xiam_block(rec).splitlines() if l.startswith('\\ XIAM derives'))
    nums = [float(x) for x in re.findall(r'-?\d+\.\d{9}', line)]
    assert nums[0] == pytest.approx(v['rotor1.F_xiam_model'] / 1e3, abs=5e-10)
    assert nums[1] == pytest.approx(model, abs=5e-10)


@pytest.mark.parametrize('rep', rm.tidy.REPRESENTATIONS)
def test_exact_block_rho_vector(rep):
    #the written beta and gamma rebuild the exact rho in the representation's axes
    rec = rm.to_record(acet(isotopes={5: 2}))
    v = rec.values
    assert v['rotor1.rho_model_angle'] > 0.1
    got = value_lines(rm.xiam_block(rec, rep, kinetics='exact'))
    b, g = got['beta_1'], got['gamma_1']
    rebuilt = got['rho_1'] * np.array([np.sin(b) * np.cos(g), np.sin(b) * np.sin(g), np.cos(b)])
    ax = rm.results.REPRESENTATIONS[rep]
    assert rebuilt == pytest.approx(np.array([v['rotor1.rho_a'], v['rotor1.rho_b'], v['rotor1.rho_c']])[ax], abs=5e-9)


# ---- representation

def test_auto_representation(b_top, c_top):
    assert rm.xiam_representation(acet()) == 'Ir'
    assert rm.xiam_representation(rm.compute(str(ACET))) == 'Ir'
    for (path, rotor), want in ((b_top, 'IIr'), (c_top, 'IIIr')):
        x = rm.compute(path, rotor_atoms=rotor)
        assert rm.xiam_representation(x) == want
        assert rm.xiam_representation(x, 'exact') == want
        text = rm.xiam_block(x)
        assert f'\\ representation {want} (' in text
        #z is the axis along the top
        z = {'IIr': 'b', 'IIIr': 'c'}[want]
        assert f'z={z})' in text
        lam = np.array([rm.to_record(x).values[f'rotor1.lambda_{k}'] for k in 'abc'])
        assert 'abc'[np.argmax(abs(lam))] == z
    assert rm.xiam_block(rm.compute(*b_top[:1], rotor_atoms=b_top[1]), 'Ir').split('\n')[1].startswith('\\ representation Ir')


def test_forced_representation():
    for rep, mapping in (('IIIl', 'x=b y=a z=c'), ('IIr', 'x=c y=a z=b')):
        assert f'\\ representation {rep} ({mapping})' in rm.xiam_block(acet(), rep)


def test_representation_ties_go_to_ir():
    rec = rm.to_record(acet())
    rec.values['rotor1.lambda_a'] = rec.values['rotor1.lambda_b'] = 0.0
    rec.values['rotor1.lambda_c'] = 1.0
    rec.values['A'] = rec.values['B'] = rec.values['C'] = 3000.0
    assert rm.xiam_representation(rec) == 'IIIr'
    rec.values['rotor1.lambda_a'] = rec.values['rotor1.lambda_b'] = rec.values['rotor1.lambda_c'] = 0.7
    assert rm.xiam_representation(rec) == 'Ir'


def test_blocks_resolve_auto_from_first(b_top):
    path, rotor = b_top
    parent = rm.compute(path, rotor_atoms=rotor)
    heavy = rm.compute(path, rotor_atoms=rotor, isotopes={3: 13})
    text = rm.xiam_blocks([parent, heavy])
    assert text.count('\\ representation IIr (') == 2
    other = rm.xiam_blocks([acet(), parent])
    assert other.count('\\ representation Ir (') == 2


def test_blocks_of_two_tables_is_not_a_batch_table():
    a, b = acet(), acet(isotopes={0: 13})
    text = rm.xiam_blocks((rm.to_table(a), rm.to_table(b)))
    assert text.count('XIAM parameter block') == 2 and text == rm.xiam_blocks([a, b])


# ---- input paths

def batch_results():
    return [acet(), acet(isotopes={0: 13}), acet(isotopes={4: 2})]


def test_all_input_paths_agree(tmp_path):
    res = acet()
    want = rm.xiam_block(res)
    rec = rm.to_record(res)
    rm.write_csv(res, tmp_path / 'a.csv')
    rm.to_json(res, tmp_path / 'a.json')
    for obj in (rec, rm.to_table(res), rm.to_table(rec), rm.read_csv(tmp_path / 'a.csv'),
                rm.from_json(tmp_path / 'a.json'), rm.from_json((tmp_path / 'a.json').read_text())):
        assert rm.xiam_block(obj) == want
        assert rm.xiam_block(obj, kinetics='exact') == rm.xiam_block(res, kinetics='exact')


def test_all_batch_input_paths_agree(tmp_path):
    results = batch_results()
    want = rm.xiam_blocks(results)
    recs = [rm.to_record(r) for r in results]
    rm.write_csv(results, tmp_path / 'b.csv')
    rm.to_json(results, tmp_path / 'b.json')
    for objs in (recs, [rm.to_table(r) for r in results], rm.batch_table(recs),
                 rm.read_csv(tmp_path / 'b.csv'), rm.from_json(tmp_path / 'b.json')):
        assert rm.xiam_blocks(objs) == want


# ---- invariance

def test_rotation_translation_invariance(tmp_path, rng):
    syms, c = read_xyz(ACET)
    base = rm.xiam_block(acet())
    want = value_lines(base)
    for trial in range(3):
        Q = random_rotation(rng)
        f = write_xyz(tmp_path / f'rot{trial}.xyz', syms, c @ Q.T + rng.normal(scale=5.0, size=3))
        text = rm.xiam_block(rm.compute(f, rotor_atoms=ROTOR))
        assert text.split('\n')[1:2] == base.split('\n')[1:2]
        got = value_lines(text)
        assert got.keys() == want.keys()
        for k in want:
            #epsil of a planar molecule is +-pi up to round-off
            diff = np.angle(np.exp(1j * (got[k] - want[k]))) if k.startswith('epsil') else got[k] - want[k]
            assert abs(diff) < (1e-5 if k.startswith('epsil') else 5e-9), k


# ---- two rotors

DMSE = ROOT / 'tests' / 'golden' / 'dmse' / 'dmse_rs.xyz'
DMSE_TOPS = [[1, 2, 3, 4], [5, 6, 7, 8]]
PAIR_MODEL = ['BJ', 'BK', 'B-', 'F0_1', 'delta_1', 'epsil_1', 'F0_2', 'delta_2', 'epsil_2']
PAIR_EXACT = ['BJ', 'BK', 'B-', 'F_1', 'rho_1', 'beta_1', 'gamma_1', 'F_2', 'rho_2', 'beta_2', 'gamma_2', 'F12']

#dimethyl selenide r_s, both methyls (the block without its version line)
DMSE_BLOCK = """\
\\ representation Ir (x=b y=c z=a)
\\ top 1: rotor atoms 1,2,3,4, axis principal, I_alpha 3.246782 amu A^2
\\ top 2: rotor atoms 5,6,7,8, axis principal, I_alpha 3.246782 amu A^2
\\ XIAM derives: F_1 166.082618771 GHz, F_2 166.082618771 GHz, F12 -4.987038103 GHz
\\ XIAM derives: rho_1 0.063390730, beta_1 0.447915104 rad, gamma_1 3.141592654 rad; rho_2 0.063390730, beta_2 2.693677550 rad, gamma_2 3.141592654 rad
\\ exact kinetics: F_1 166.082618771 GHz, F_2 166.082618771 GHz, F12 -4.987038103 GHz, rho model angles 0.0000, 0.0000 deg
\\ not set: V1n_1, V1n_2 (V3, GHz), Vss, Vcc and all distortion, quadrupole and dipole terms
BJ              5.749381578  ! GHz
BK              5.529960105  ! GHz
B-              1.198679519  ! GHz
F0_1          155.655361696  ! GHz
delta_1         0.662433544  ! rad
epsil_1         3.141592654  ! rad
F0_2          155.655361696  ! GHz
delta_2         2.479159109  ! rad
epsil_2         3.141592654  ! rad
"""


def dmse(**kw):
    return rm.compute(str(DMSE), rotor_atoms=DMSE_TOPS, **kw)


def header(text, start):
    return next(l for l in text.splitlines() if l.startswith('\\ ' + start))


def numbers(line):
    return [float(x) for x in re.findall(r'-?\d+\.\d{9}', line)]


def model_rho(v, n):
    """|rho_n| of XIAM's symmetric-top model: |lambda_g B_g| / F0 (MHz)."""
    return np.linalg.norm([v[f'rotor{n}.lambda_{c}'] * v[k] for c, k in zip('abc', 'ABC')]) / v[f'rotor{n}.F0']


def test_pair_block_text():
    text = rm.xiam_block(dmse())
    assert text.split('\n', 1)[1] == DMSE_BLOCK
    check_grammar(text, PAIR_MODEL)


def test_pair_model_values_and_header_match_record():
    rec = rm.to_record(dmse())
    v = rec.values
    text = rm.xiam_block(rec)
    got = value_lines(text)
    assert got['BJ'] == pytest.approx(v['xiam.Ir.BJ'] / 1e3, abs=5e-10)
    for n in (1, 2):
        assert got[f'F0_{n}'] == pytest.approx(v[f'rotor{n}.F0'] / 1e3, abs=5e-10)
        assert got[f'delta_{n}'] == pytest.approx(np.radians(v[f'rotor{n}.xiam.Ir.delta']), abs=5e-10)
        assert got[f'epsil_{n}'] == pytest.approx(np.radians(v[f'rotor{n}.xiam.Ir.epsilon']), abs=5e-10)
    assert 'F12' not in got
    derived = numbers(header(text, 'XIAM derives: F_1'))
    assert derived == pytest.approx([v[f'coupling.F_xiam_model.{k}'] / 1e3 for k in ('1.1', '2.2', '1.2')], abs=5e-10)
    rho_beta_gamma = numbers(header(text, 'XIAM derives: rho_1'))
    for n in (1, 2):
        rho, beta, gamma = rho_beta_gamma[3 * n - 3:3 * n]
        assert rho == pytest.approx(model_rho(v, n), abs=5e-10)
        assert beta == pytest.approx(np.radians(v[f'rotor{n}.xiam.Ir.beta']), abs=5e-10)
        assert gamma == pytest.approx(np.radians(v[f'rotor{n}.xiam.Ir.gamma']), abs=5e-10)
    exact = numbers(header(text, 'exact kinetics'))
    assert exact == pytest.approx([v[f'coupling.F.{k}'] / 1e3 for k in ('1.1', '2.2', '1.2')], abs=5e-10)


def test_pair_exact_values_and_header():
    rec = rm.to_record(dmse(isotopes={2: 2, 6: 2}))
    v = rec.values
    assert v['rotor1.rho_model_angle'] > 0.1
    text = rm.xiam_block(rec, 'Ir', 'exact')
    check_grammar(text, PAIR_EXACT)
    got = value_lines(text)
    for n in (1, 2):
        rho = np.array([v[f'rotor{n}.rho_{c}'] for c in 'abc'])
        assert got[f'F_{n}'] == pytest.approx(v[f'coupling.F.{n}.{n}'] / 1e3, abs=5e-10)
        assert got[f'rho_{n}'] == pytest.approx(np.linalg.norm(rho), abs=5e-10)
        #the written beta and gamma rebuild the exact rho in the representation's axes
        b, g = got[f'beta_{n}'], got[f'gamma_{n}']
        rebuilt = got[f'rho_{n}'] * np.array([np.sin(b) * np.cos(g), np.sin(b) * np.sin(g), np.cos(b)])
        assert rebuilt == pytest.approx(rho[rm.results.REPRESENTATIONS['Ir']], abs=5e-9)
    assert got['F12'] == pytest.approx(v['coupling.F.1.2'] / 1e3, abs=5e-10)
    assert numbers(header(text, 'exact kinetics: F12'))[0] == got['F12']
    #the exact F12 of this asymmetric top is not the model one
    model_f12 = numbers(header(rm.xiam_block(rec, 'Ir'), 'XIAM derives: F_1'))[2]
    assert abs(model_f12 - got['F12']) > 1e-6


@pytest.mark.parametrize('kinetics', ['model', 'exact'])
@pytest.mark.parametrize('rep', rm.tidy.REPRESENTATIONS)
def test_pair_grammar_all_representations(rep, kinetics):
    names = PAIR_MODEL if kinetics == 'model' else PAIR_EXACT
    check_grammar(rm.xiam_block(dmse(), rep, kinetics), names)


def test_pair_representation_rule():
    rec = rm.to_record(dmse())
    assert rm.xiam_representation(rec) == 'Ir'
    assert rm.xiam_block(rec).split('\n')[1].startswith('\\ representation Ir ')
    assert rm.xiam_block(rec, 'IIr').split('\n')[1].startswith('\\ representation IIr ')
    #Ir is the best of the three by a wide margin for both tops
    v = rec.values
    ax = rm.results.REPRESENTATIONS
    rho = lambda n: np.array([v[f'rotor{n}.lambda_{c}'] * v[k] for c, k in zip('abc', 'ABC')])
    score = {r: min(abs(rho(n)[ax[r][2]]) / np.linalg.norm(rho(n)) for n in (1, 2)) for r in ('Ir', 'IIr', 'IIIr')}
    assert score['Ir'] > 0.8 and score['Ir'] > max(score['IIr'], score['IIIr'])


def test_pair_representation_rule_three_tops(three_tops):
    #the worst top decides: the representation maximizes the smaller |rho_z| / |rho|
    path, rotors = three_tops
    x = rm.compute(path, rotor_atoms=rotors)
    v = rm.to_record(x).values
    ax = rm.results.REPRESENTATIONS
    for kinetics in ('model', 'exact'):
        for tops in ((1, 2), (1, 3), (2, 3), (3, 1)):
            def rho(n):
                if kinetics == 'exact':
                    return np.array([v[f'rotor{n}.rho_{c}'] for c in 'abc'])
                return np.array([v[f'rotor{n}.lambda_{c}'] * v[k] for c, k in zip('abc', 'ABC')])
            score = {r: min(abs(rho(n)[ax[r][2]]) / np.linalg.norm(rho(n)) for n in tops) for r in ('Ir', 'IIr', 'IIIr')}
            best = max(score.values())
            want = next(r for r in ('Ir', 'IIr', 'IIIr') if score[r] >= best - 1e-9)
            assert rm.xiam_representation(x, kinetics, tops) == want, (kinetics, tops)


def test_pair_representation_is_decided_by_the_worse_top():
    #top 1 alone favors IIr and top 2 alone IIIr; the pair favors Ir, the best worst case
    rec = rm.to_record(dmse())
    lams = [[-0.08, -0.99, -0.10], [0.18, 0.07, -0.98]]
    v = dict(rec.values)
    for n, lam in enumerate(lams, 1):
        for c, x in zip('abc', lam):
            v[f'rotor{n}.lambda_{c}'] = x
    ax = rm.results.REPRESENTATIONS
    rho = [np.array([v[f'rotor{n}.lambda_{c}'] * v[k] for c, k in zip('abc', 'ABC')]) for n in (1, 2)]
    frac = lambda r, n: abs(rho[n][ax[r][2]]) / np.linalg.norm(rho[n])
    best = lambda tops: max(('Ir', 'IIr', 'IIIr'), key=lambda r: (min(frac(r, n) for n in tops), -('Ir', 'IIr', 'IIIr').index(r)))
    assert (best([0]), best([1]), best([0, 1])) == ('IIr', 'IIIr', 'Ir')
    assert rm.xiam_representation(rm.tidy.Record(rec.metadata, v)) == 'Ir'


@pytest.fixture
def xylene(tmp_path):
    """A p-xylene-like geometry file: both methyls on the long (a) axis, top 1 at +a, so delta_1 = epsil_1 = 0
    in Ir."""
    syms, xyz = [], []
    for sgn in (1, -1):
        c = np.array([sgn * 2.9, 0, 0])
        syms += ['C', 'H', 'H', 'H']
        xyz += [c] + methyl(c, [sgn, 0, 0])
    for k, (x, y) in enumerate([(1.4, 0), (0.7, 1.212), (-0.7, 1.212), (-1.4, 0), (-0.7, -1.212), (0.7, -1.212)]):
        syms.append('C')
        xyz.append(np.array([x, y, 0.0]))
        if k not in (0, 3):
            syms.append('H')
            xyz.append(np.array([x, y, 0.0]) * (1 + 1.08 / np.hypot(x, y)))
    return write_xyz(tmp_path / 'xylene.xyz', syms, np.array(xyz))


def test_pair_top1_on_z_warns_adjf(xylene):
    f = xylene
    x = rm.compute(f, rotor_atoms=[[0, 1, 2, 3], [4, 5, 6, 7]])
    warn = '\\ warning: top 1 lies on z; add "adjf 16" to block 2, or XIAM discards delta_2 and epsil_2'
    text = rm.xiam_block(x)
    got = value_lines(text)
    assert got['delta_1'] == 0.0 and got['epsil_1'] == 0.0
    lines = text.splitlines()
    assert warn in lines
    assert lines.index(warn) < next(i for i, l in enumerate(lines) if l.startswith('BJ'))
    check_grammar(text, PAIR_MODEL)
    #not when top 1 is off z (another representation), in exact mode, for dmse, or with the tops swapped
    assert 'adjf' not in rm.xiam_block(x, 'IIr')
    assert 'adjf' not in rm.xiam_block(x, kinetics='exact')
    assert 'adjf' not in rm.xiam_block(dmse())
    swapped = rm.compute(f, rotor_atoms=[[4, 5, 6, 7], [0, 1, 2, 3]])
    assert value_lines(rm.xiam_block(swapped))['delta_1'] > 3.0 and 'adjf' not in rm.xiam_block(swapped)


def test_pair_ch2d_warning():
    for iso, top in (({2: 2}, 1), ({6: 2}, 2)):
        x = dmse(isotopes=iso)
        angle = rm.to_record(x).values[f'rotor{top}.rho_model_angle']
        assert angle > rm.fitinput.SYMMETRIC_TOP_TOL
        warns = [l for l in rm.xiam_block(x).splitlines() if l.startswith('\\ warning')]
        assert len(warns) == 1 and f'top {top} rho model angle {angle:.4f} deg' in warns[0]
    assert 'warning' not in rm.xiam_block(dmse())
    assert 'warning' not in rm.xiam_block(dmse(isotopes={0: 77}))


def test_pair_all_input_paths_agree(tmp_path):
    res = dmse(isotopes={2: 2})
    rm.write_csv(res, tmp_path / 'a.csv')
    rm.to_json(res, tmp_path / 'a.json')
    for kinetics in ('model', 'exact'):
        want = rm.xiam_block(res, kinetics=kinetics)
        for obj in (rm.to_record(res), rm.to_table(res), rm.read_csv(tmp_path / 'a.csv'),
                    rm.from_json(tmp_path / 'a.json'), rm.from_json((tmp_path / 'a.json').read_text())):
            assert rm.xiam_block(obj, kinetics=kinetics) == want


def test_pair_batch_input_paths_agree(tmp_path):
    results = [dmse(), dmse(isotopes={0: 77}), dmse(isotopes={2: 2})]
    want = rm.xiam_blocks(results)
    assert want.count('XIAM parameter block') == 3
    rm.write_csv(results, tmp_path / 'b.csv')
    rm.to_json(results, tmp_path / 'b.json')
    for objs in ([rm.to_record(r) for r in results], rm.batch_table([rm.to_record(r) for r in results]),
                 rm.read_csv(tmp_path / 'b.csv'), rm.from_json(tmp_path / 'b.json')):
        assert rm.xiam_blocks(objs) == want


def test_pair_rotation_translation_invariance(tmp_path, rng):
    syms, xyz = read_xyz(DMSE)
    f = write_xyz(tmp_path / 'rot.xyz', syms, xyz @ random_rotation(rng).T + rng.normal(size=3))
    for kinetics in ('model', 'exact'):
        want = value_lines(rm.xiam_block(dmse(), kinetics=kinetics))
        got = value_lines(rm.xiam_block(rm.compute(f, rotor_atoms=DMSE_TOPS), kinetics=kinetics))
        assert got.keys() == want.keys()
        for k in want:
            assert got[k] == pytest.approx(want[k], abs=5e-9), k


# ---- three or more rotors

def test_three_tops_need_a_selection(three_tops):
    path, rotors = three_tops
    x = rm.compute(path, rotor_atoms=rotors)
    with pytest.raises(ValueError, match='at most two rotors'):
        rm.xiam_block(x)
    with pytest.raises(ValueError, match='at most two rotors'):
        rm.xiam_representation(x)
    with pytest.raises(ValueError, match='at most two rotors'):
        rm.xiam_blocks([x])
    for tops in ((1,), (1, 2, 3), (1, 1), (0, 1), (1, 4), (1.0, 2), ('1', '2'), (True, 2)):
        with pytest.raises(ValueError, match='tops'):
            rm.xiam_block(x, tops=tops)


@pytest.mark.parametrize('kinetics', ['model', 'exact'])
@pytest.mark.parametrize('tops', [(1, 2), (1, 3), (3, 1), (2, 3)])
def test_tops_selection_equals_the_two_rotor_calculation(three_tops, tops, kinetics):
    #the unselected rotor is frozen in the frame, as in a calculation that lists only the pair
    path, rotors = three_tops
    x3 = rm.compute(path, rotor_atoms=rotors)
    x2 = rm.compute(path, rotor_atoms=[rotors[t - 1] for t in tops])
    got = rm.xiam_block(x3, 'Ir', kinetics, tops)
    want = rm.xiam_block(x2, 'Ir', kinetics)
    gl, wl = got.splitlines(), want.splitlines()
    assert [l for l in gl if l.startswith('\\ top')] == [l for l in wl if l.startswith('\\ top')]
    assert gl[2].startswith(f'\\ top 1: rotor atoms {",".join(map(str, rotors[tops[0] - 1]))}')
    gv, wv = value_lines(got), value_lines(want)
    assert gv.keys() == wv.keys() and len(gv) == len(PAIR_MODEL if kinetics == 'model' else PAIR_EXACT)
    for k in gv:
        assert gv[k] == pytest.approx(wv[k], abs=5e-9), k
    assert rm.xiam_representation(x3, kinetics, tops) == rm.xiam_representation(x2, kinetics)


def test_tops_order_swaps_top_labels(three_tops):
    path, rotors = three_tops
    x = rm.compute(path, rotor_atoms=rotors)
    a = value_lines(rm.xiam_block(x, 'Ir', 'exact', (1, 3)))
    b = value_lines(rm.xiam_block(x, 'Ir', 'exact', (3, 1)))
    for k in ('F', 'rho', 'beta', 'gamma'):
        assert a[f'{k}_1'] == b[f'{k}_2'] and a[f'{k}_2'] == b[f'{k}_1'], k
    assert a['F12'] == pytest.approx(b['F12'], abs=1e-12)


def test_tops_for_two_rotors():
    #(1, 2) is the default order of a two-rotor calculation; (2, 1) reverses it
    x = dmse(isotopes={2: 2})
    assert rm.xiam_block(x, tops=(1, 2)) == rm.xiam_block(x)
    rev = value_lines(rm.xiam_block(x, 'Ir', 'exact', (2, 1)))
    fwd = value_lines(rm.xiam_block(x, 'Ir', 'exact'))
    assert rev['F_1'] == fwd['F_2'] and rev['rho_2'] == fwd['rho_1'] and rev['F12'] == fwd['F12']
    with pytest.raises(ValueError, match='tops'):
        rm.xiam_block(acet(), tops=(1, 2))


def test_tops_in_batches(three_tops):
    path, rotors = three_tops
    results = [rm.compute(path, rotor_atoms=rotors), rm.compute(path, rotor_atoms=rotors, isotopes={0: 13})]
    text = rm.xiam_blocks(results, tops=(2, 3))
    assert text.count('XIAM parameter block') == 2
    assert text == rm.xiam_blocks([rm.to_record(r) for r in results], tops=(2, 3))
    with pytest.raises(ValueError, match='at most two'):
        rm.xiam_blocks(results)


# ---- batch and warnings

def test_batch_blocks_and_ch2d_warning():
    results = batch_results()
    text = rm.xiam_blocks(results)
    blocks = text.split('\n\n')
    assert len(blocks) == 3
    assert [b.split('\n')[0].rsplit(', ', 1)[1] for b in blocks] == ['Parent', 'C0-13', 'H4-2']
    warn = '\\ warning: rho model angle'
    assert [warn in b for b in blocks] == [False, False, True]
    #the warning is a header line: it precedes the first value line and states the measured angle
    lines = blocks[2].splitlines()
    w = next(i for i, l in enumerate(lines) if l.startswith(warn))
    assert w < next(i for i, l in enumerate(lines) if l.startswith('BJ'))
    angle = rm.to_record(results[2]).values['rotor1.rho_model_angle']
    assert f'{angle:.4f} deg' in lines[w] and angle > rm.fitinput.SYMMETRIC_TOP_TOL
    check_grammar(blocks[2] + ('' if blocks[2].endswith('\n') else '\n'),
                  ['BJ', 'BK', 'B-', 'F0_1', 'delta_1', 'epsil_1'])


def test_symmetric_top_warning(tmp_path):
    #tert-butanol-like C(CH3)3 top on an O-H frame: C3 symmetric, rho exactly along the axis
    cq = np.zeros(3)
    ax = np.array([0, 0, 1.0])
    syms, coords = ['O', 'H', 'C'], [[0, 0, -1.43], [0.9, 0.0, -1.75], cq]
    for k in range(3):
        ph = 2 * np.pi * k / 3
        cm = 1.53 * (np.cos(np.radians(70.5)) * ax + np.sin(np.radians(70.5)) * np.array([np.cos(ph), np.sin(ph), 0]))
        syms.append('C')
        coords.append(cm)
        syms += ['H'] * 3
        coords += methyl(cm, (cm - cq) / 1.53)
    f = write_xyz(tmp_path / 'tbuoh.xyz', syms, np.array(coords))
    x = rm.compute(f, rotor_atoms=[2] + list(range(3, 15)))
    assert rm.to_record(x).values['rotor1.rho_model_angle'] < rm.fitinput.SYMMETRIC_TOP_TOL
    assert 'warning' not in rm.xiam_block(x)
    assert 'warning' not in rm.xiam_block(acet())
    assert 'warning: rho model angle' in rm.xiam_block(acet(isotopes={5: 2}))


# ---- errors

def test_errors():
    ocs = rm.compute(str(DATA / 'ocs.xyz'))
    with pytest.raises(ValueError, match='linear'):
        rm.xiam_block(ocs)
    with pytest.raises(ValueError, match='linear'):
        rm.xiam_representation(ocs)
    with pytest.raises(ValueError, match='representation'):
        rm.xiam_block(acet(), 'IVr')
    with pytest.raises(ValueError, match='kinetics'):
        rm.xiam_block(acet(), kinetics='fast')
    with pytest.raises(ValueError, match='kinetics'):
        rm.xiam_blocks([acet()], kinetics='fast')
    with pytest.raises(ValueError):
        rm.xiam_blocks([])


# ---- XIAM itself (optional)

XIAM_BIN = os.environ.get('ROTMOMENTS_XIAM')
needs_xiam = pytest.mark.skipif(not XIAM_BIN or not os.access(XIAM_BIN or '', os.X_OK),
                                reason='ROTMOMENTS_XIAM does not name an executable')

DECK = """\
rotmoments xiam block test

ntop 1
ints 3
freq_l 0.5
freq_h 400
limit 0
maxm 12
{control}
{block}V1n_1 11991.69832
mu_x 1.0
mu_y 1.0
mu_z 1.0


/A S 0
/E S 1

V 0

J 3
"""

#two equivalent-barrier tops of dimethyl selenide (V3 150 cm-1), J up to 2
PAIR_DECK = """\
rotmoments xiam two-top block test

ntop 2
ints 3
freq_l 0.5
freq_h 400
limit 0
maxm 12
{control}
{block}V1n_1 4496.886870000
V1n_2 4496.886870000
mu_x 1.0
mu_y 1.0
mu_z 1.0


S 0 0
S 0 1
S 1 0
S 1 1
S 1 -1

V 0 0

J 2
"""

LINE = re.compile(r'^\s*((?:\d+\s+){6})(rigid|S \d+ V \d+ B \d+)\s+(-?\d+\.\d+)')
CONTINUATION = re.compile(r'^\s+(S \d+)\s+(-?\d+\.\d+)')
#an echoed parameter: its value, and for two tops the value of top 2 in a second column
ECHO = re.compile(r'^\s?(\\?)([\w-]+)\s+(-?\d+\.\d+)(?:\s+(-?\d+\.\d+))?\s*$')


@pytest.fixture(autouse=True)
def xiam_scratch_dir(tmp_path, monkeypatch):
    #XIAM writes scratch files (tori.b1) into its working directory
    monkeypatch.chdir(tmp_path)


def run_xiam(block, control='', deck=DECK):
    deck = deck.format(block=block, control=control + '\n' if control else '')
    out = subprocess.run([XIAM_BIN], input=deck, capture_output=True, text=True, timeout=300).stdout
    lines = {}
    qn = None
    for line in out.splitlines():
        m = LINE.match(line)
        if m:
            qn = tuple(m.group(1).split())
            lines[(qn, m.group(2))] = float(m.group(3))
            continue
        m = CONTINUATION.match(line)
        if m and qn:
            lines[(qn, m.group(1))] = float(m.group(2))
    echo = {}
    for line in out.splitlines():
        m = ECHO.match(line)
        if m:
            echo.setdefault(m.group(1) + m.group(2), float(m.group(3)))
            if m.group(4):
                echo.setdefault(m.group(1) + m.group(2) + '#2', float(m.group(4)))
    return out, echo, lines


@needs_xiam
def test_xiam_reads_block():
    v = rm.to_record(acet()).values
    out, echo, lines = run_xiam(rm.xiam_block(acet()))
    assert 'new adj :  25' in out
    assert 'ERROR' not in out and 'STOP' not in out
    assert lines
    ang = lambda k: np.radians(v[f'rotor1.xiam.Ir.{k}'])
    want = {'BJ': v['xiam.Ir.BJ'] / 1e3, 'BK': v['xiam.Ir.BK'] / 1e3, 'B-': v['xiam.Ir.B_minus'] / 1e3,
            '\\F': v['rotor1.F_xiam_model'] / 1e3, '\\rho': np.linalg.norm([v['rotor1.rho_a'], v['rotor1.rho_b'], v['rotor1.rho_c']]),
            '\\beta': ang('beta'), '\\gamma': ang('gamma'), 'F0': v['rotor1.F0'] / 1e3,
            'delta': ang('delta'), 'epsil': ang('epsilon')}
    for k, x in want.items():
        assert echo[k] == pytest.approx(x, abs=1e-8), k


@needs_xiam
def test_xiam_exact_kinetics_values_kept():
    x = acet()
    v = rm.to_record(x).values
    out, echo, _ = run_xiam(rm.xiam_block(x, kinetics='exact'))
    assert re.search(r'new adj :\s+0\n', out) and 'ERROR' not in out and 'STOP' not in out
    for k, want in (('F', v['rotor1.F'] / 1e3), ('rho', v['rotor1.rho'])):
        assert echo[k] == pytest.approx(want, abs=1e-8), k
    rec = rm.to_record(x)
    ax = rm.results.REPRESENTATIONS['Ir']
    _, _, beta, gamma = rm.xiam_angles(np.array([v['rotor1.lambda_a'], v['rotor1.lambda_b'], v['rotor1.lambda_c']])[ax],
                                       np.array([v['rotor1.rho_a'], v['rotor1.rho_b'], v['rotor1.rho_c']])[ax])
    assert echo['beta'] == pytest.approx(beta, abs=1e-8)
    assert echo['gamma'] == pytest.approx(gamma, abs=1e-8)
    assert rec.values['rotor1.rho_model_angle'] < 1e-6 and echo['\\F0'] == pytest.approx(v['rotor1.F0'] / 1e3, abs=1e-7)


@needs_xiam
def test_xiam_representations_agree_with_woods_0():
    x = acet()
    ref = None
    for rep in rm.tidy.REPRESENTATIONS:
        out, _, lines = run_xiam(rm.xiam_block(x, rep), 'woods 0')
        assert 'ERROR' not in out and lines
        if ref is None:
            ref = lines
        assert lines.keys() == ref.keys(), rep
        assert max(abs(lines[k] - ref[k]) for k in ref) < 1e-3, rep
    assert any(k[1] == 'rigid' for k in ref) and any(k[1] != 'rigid' for k in ref)


@needs_xiam
def test_xiam_rigid_lines_agree_across_representations():
    ref = None
    for rep in rm.tidy.REPRESENTATIONS:
        out, _, lines = run_xiam(rm.xiam_block(acet(), rep))
        rigid = {k: x for k, x in lines.items() if k[1] == 'rigid'}
        ref = ref or rigid
        assert rigid.keys() == ref.keys()
        assert max(abs(rigid[k] - ref[k]) for k in ref) < 1e-3, rep


@needs_xiam
def test_xiam_exact_representations_agree_with_woods_0():
    x = acet(isotopes={5: 2})
    ref = None
    for rep in rm.tidy.REPRESENTATIONS:
        out, _, lines = run_xiam(rm.xiam_block(x, rep, kinetics='exact'), 'woods 0')
        assert 'ERROR' not in out and lines
        ref = ref or lines
        assert lines.keys() == ref.keys(), rep
        assert max(abs(lines[k] - ref[k]) for k in ref) < 1e-3, rep


def echoed(echo, name, top):
    """XIAM's echo of a parameter for top 1 or 2 (derived values are echoed with a leading backslash)."""
    key = name + ('' if top == 1 else '#2')
    return echo[key] if key in echo else echo['\\' + key]


def same_angle(a, b):
    """Angles equal modulo 2 pi (XIAM echoes +pi as -pi)."""
    return np.cos(a) == pytest.approx(np.cos(b), abs=1e-8) and np.sin(a) == pytest.approx(np.sin(b), abs=1e-8)


@needs_xiam
def test_xiam_pair_model_block_echo():
    text = rm.xiam_block(dmse())
    out, echo, lines = run_xiam(text, deck=PAIR_DECK)
    assert 'ERROR' not in out and 'STOP' not in out and lines
    #XIAM derives everything the header promises
    f1, f2, f12 = numbers(header(text, 'XIAM derives: F_1'))
    assert (echoed(echo, 'F', 1), echoed(echo, 'F', 2), echoed(echo, 'F12', 1)) == pytest.approx((f1, f2, f12), abs=1e-8)
    rbg = numbers(header(text, 'XIAM derives: rho_1'))
    got = value_lines(text)
    for n in (1, 2):
        rho, beta, gamma = rbg[3 * n - 3:3 * n]
        assert echoed(echo, 'rho', n) == pytest.approx(rho, abs=1e-8)
        assert same_angle(echoed(echo, 'beta', n), beta) and same_angle(echoed(echo, 'gamma', n), gamma)
        assert echoed(echo, 'F0', n) == pytest.approx(got[f'F0_{n}'], abs=1e-8)
        assert same_angle(echoed(echo, 'delta', n), got[f'delta_{n}'])
        assert same_angle(echoed(echo, 'epsil', n), got[f'epsil_{n}'])


@needs_xiam
def test_xiam_pair_exact_block_values_kept():
    text = rm.xiam_block(dmse(isotopes={2: 2}), 'Ir', 'exact')
    out, echo, _ = run_xiam(text, deck=PAIR_DECK)
    assert re.search(r'new adj :\s+0\n', out) and 'ERROR' not in out and 'STOP' not in out
    got = value_lines(text)
    assert (echoed(echo, 'F', 1), echoed(echo, 'F', 2), echoed(echo, 'F12', 1)) == pytest.approx(
        (got['F_1'], got['F_2'], got['F12']), abs=1e-8)
    for n in (1, 2):
        assert echoed(echo, 'rho', n) == pytest.approx(got[f'rho_{n}'], abs=1e-8)
        assert same_angle(echoed(echo, 'beta', n), got[f'beta_{n}'])
        assert same_angle(echoed(echo, 'gamma', n), got[f'gamma_{n}'])


@needs_xiam
@pytest.mark.parametrize('kinetics', ['model', 'exact'])
def test_xiam_pair_representations_agree_with_woods_0(kinetics):
    x = dmse()
    ref = None
    for rep in rm.tidy.REPRESENTATIONS:
        out, _, lines = run_xiam(rm.xiam_block(x, rep, kinetics), 'woods 0', PAIR_DECK)
        assert 'ERROR' not in out and lines
        ref = ref or lines
        assert lines.keys() == ref.keys(), rep
        assert max(abs(lines[k] - ref[k]) for k in ref) < 1e-3, rep
    assert any(k[1] == 'rigid' for k in ref) and any(k[1] != 'rigid' for k in ref)


@needs_xiam
def test_xiam_pair_top1_on_z_needs_adjf_16(xylene):
    #delta_1 = epsil_1 = 0: without adjf 16 XIAM discards delta_2 and epsil_2 and its F12 is wrong
    text = rm.xiam_block(rm.compute(xylene, rotor_atoms=[[0, 1, 2, 3], [4, 5, 6, 7]]))
    assert 'adjf 16' in text
    want = numbers(header(text, 'XIAM derives: F_1'))
    _, wrong, _ = run_xiam(text, deck=PAIR_DECK)
    out, fixed, _ = run_xiam(text, 'adjf 16', PAIR_DECK)
    assert 'ERROR' not in out
    assert echoed(fixed, 'F12', 1) == pytest.approx(want[2], abs=1e-8)
    assert (echoed(fixed, 'F', 1), echoed(fixed, 'F', 2)) == pytest.approx(want[:2], abs=1e-8)
    assert abs(echoed(wrong, 'F12', 1) - want[2]) > 1.0
