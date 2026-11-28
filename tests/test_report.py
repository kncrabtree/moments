"""The printed report: header, input summary and (below) its numbers against the record."""
import platform
import re
import shlex

import numpy as np
import pytest

import moments
from conftest import DATA, ROOT
from rotmoments import compute, to_record
from rotmoments.cli import main
from rotmoments.report import CITATION

ACET = DATA / 'acetaldehyde.xyz'


@pytest.fixture
def acet(tmp_path):
    p = tmp_path / 'acetaldehyde.xyz'
    p.write_text(ACET.read_text())
    return p


def cli(capsys, *args):
    main([str(a) for a in args])
    return capsys.readouterr().out


def two_frames(tmp_path):
    lines = ACET.read_text().splitlines()
    frame2 = [lines[0], lines[1]] + [l.replace('H', 'D', 1) if l.startswith('H') else l for l in lines[2:]]
    p = tmp_path / 'two.xyz'
    p.write_text('\n'.join(lines + frame2) + '\n')
    return p


def test_header_single(acet, capsys):
    out = cli(capsys, acet, '-r', '1,4,5,6', '-s', '-d').splitlines()
    assert out[0].startswith('rotmoments ')
    assert out[1] == 'Author:  Kyle N. Crabtree'
    assert out[2] == 'Cite:    https://zenodo.org/badge/latestdoi/674807150' and CITATION in out[2]
    assert out[3] == f'Python {platform.python_version()}, numpy {np.__version__}'
    assert out[4] == f'Command: {shlex.join(["moments", str(acet), "-r", "1,4,5,6", "-s", "-d"])}'
    assert out[5] == (f'Input:   {acet} (xyz); coordinates in A; '
                      'molecule acetaldehyde; isotopologue Parent; natural abundance 0.975887')
    assert out[6] == '' and out[7].startswith('Atom labels count from 0')


def test_header_command_quotes_arguments(tmp_path, capsys):
    p = tmp_path / 'my file.xyz'
    p.write_text(ACET.read_text())
    out = cli(capsys, p, '-s', '-d', '-n', 'two words')
    assert f'Command: moments {shlex.quote(str(p))} -s -d -n \'two words\'' in out
    assert 'molecule two words;' in out


def test_header_isotopologue(acet, capsys):
    out = cli(capsys, acet, '-r', '1,4,5,6', '-s', '-d', '-i', '3-2')
    line = next(l for l in out.splitlines() if l.startswith('Input:'))
    assert 'isotopologue H3-2' in line and 'natural abundance 0.000112' in line


def test_header_frame_numbering(tmp_path, capsys):
    p = two_frames(tmp_path)
    zero = next(l for l in cli(capsys, p, '-s', '-d', '--frame', '1').splitlines() if l.startswith('Input:'))
    assert 'frame 1 of 0\u20131;' in zero and 'isotopologue H3-2,H4-2,H5-2,H6-2;' in zero
    one = next(l for l in cli(capsys, p, '-s', '-d', '--one-based', '--frame', '2').splitlines()
               if l.startswith('Input:'))
    assert 'frame 2 of 1\u20132;' in one


def test_header_names_no_frame_for_a_single_frame_file(acet, capsys):
    line = next(l for l in cli(capsys, acet, '-s', '-d', '--one-based').splitlines() if l.startswith('Input:'))
    assert 'frame' not in line.replace(str(acet), '')


def test_header_batch_once(acet, capsys):
    out = cli(capsys, acet, '-r', '1,4,5,6', '-s', '-d', '-a', 'H').splitlines()
    assert sum(l.startswith('rotmoments ') for l in out) == 1
    assert sum(l.startswith('Input:') for l in out) == 1
    assert out[4].startswith('Command: moments ') and ' -a H' in out[4]
    assert out[5].endswith('coordinates in A; molecule acetaldehyde; 5 isotopologues')
    assert out[7] == '1:  Parent'


def test_quiet_prints_no_header(acet, capsys):
    assert cli(capsys, acet, '-r', '1,4,5,6', '-s', '-d', '-q') == ''
    assert cli(capsys, acet, '-r', '1,4,5,6', '-s', '-d', '-q', '-a', 'H') == ''


def test_moments_calc_header_has_no_command(acet, capsys):
    moments.moments_calc(str(acet), rotor_atoms=[1, 4, 5, 6], noplots=True, nooutfile=True)
    out = capsys.readouterr().out
    assert out.startswith('rotmoments ') and 'Command:' not in out and 'Input:   ' in out


# ---- every printed number against the record

CM1 = 29979.2458
DMSE = ROOT / 'tests' / 'golden' / 'dmse' / 'dmse_rs.xyz'
NUM = re.compile(r'-?\d+\.\d+|\binf\b|\bnan\b')


def nums(text):
    return [float(x) for x in NUM.findall(text)]


def agree(printed, value, decimals):
    """printed is value rounded to the given number of decimals."""
    if not np.isfinite(value):
        return printed == value or (printed != printed and value != value)
    return abs(printed - value) <= 0.5 * 10.0 ** -decimals * (1 + 1e-9) + 1e-12


def blocks(text):
    """The blank-line separated blocks of a report, as lists of lines."""
    return [b.strip('\n').splitlines() for b in re.split(r'\n\s*\n', text) if b.strip()]


def block(bs, title):
    found = [b for b in bs if b[0].startswith(title)]
    assert len(found) == 1, f'{title}: {len(found)} blocks'
    return found[0]


def row(lines, label):
    """The numbers of the first line starting with the label followed by a space."""
    found = [l for l in lines if l.startswith(label + ' ')]
    assert found, f'no row {label!r}'
    return nums(found[0][len(label):])


def rotor_blocks(bs, first, last):
    """The blocks from the one titled `first` up to (not including) the one titled `last`."""
    i = next(k for k, b in enumerate(bs) if b[0].startswith(first))
    j = next((k for k, b in enumerate(bs) if k > i and b[0].startswith(last)), len(bs))
    return bs[i:j]


def check_structure(res, rec, bs):
    inp = block(bs, 'Input coordinates')[2:]
    pas = block(bs, 'Principal axis coordinates')[2:]
    names = [l.split()[0] for l in inp]
    assert names == [f'{a.symbol}{i}' for i, a in enumerate(res.atoms)]
    for i, (a, li, lp) in enumerate(zip(res.atoms, inp, pas)):
        mass = rec[f'atom.{a.symbol}{i}.mass']
        x = nums(li)
        assert agree(x[0], mass, 6)
        for k in range(3):
            assert agree(x[1 + k], res.coords[i][k], 8), f'input coordinate {i} {k}'
        p = nums(lp)
        assert agree(p[0], mass, 6)
        for k, c in enumerate('abc'):
            assert agree(p[1 + k], rec[f'atom.{a.symbol}{i}.{c}'], 8), f'atom {i} {c}'
    pos = np.array([[rec[f'atom.{a.symbol}{i}.{c}'] for c in 'abc'] for i, a in enumerate(res.atoms)])
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    pairs = re.findall(r'(\S+)-(\S+)\s+(\d\.\d+)', ' '.join(block(bs, 'Bonds')[1:]))
    assert pairs
    for x, y, dist in pairs:
        assert agree(float(dist), d[names.index(x), names.index(y)], 4)
    return names, d


def check_matrix(names, d, bs):
    lines = block(bs, 'Interatomic distance matrix')[2:]
    assert len(lines) == len(names)
    for i, l in enumerate(lines):
        assert l.split()[0] == names[i]
        for j, v in enumerate(nums(l[7:])):
            assert agree(v, d[i, j], 3)


def check_constants(rec, bs):
    lines = block(bs, 'Principal axis rotational constants')
    for k, g, p in zip('ABC', 'abc', ('Paa', 'Pbb', 'Pcc')):
        mhz, cm, i, pp = row(lines, k)
        assert agree(mhz, rec[k], 4) and agree(cm, rec[k] / CM1, 9)
        assert agree(i, rec[f'I_{g}'], 9) and agree(pp, rec[p], 9)
    assert agree(row(lines, 'Delta')[0], rec['Delta'], 9)
    assert agree(row(lines, 'kappa')[0], rec['kappa'], 9)


def check_rotor(rec, bs, n, molecular):
    """bs: the blocks of rotor n's section; molecular: BJ, BK and B- rows are printed."""
    p = f'rotor{n}.'
    lam = block(bs, 'Rotor axis lambda')
    for k in 'abc':
        assert agree(row(lam, f'lambda_{k}')[0], rec[p + f'lambda_{k}'], 7)
    assert agree(row(lam, 'angle (axis, a)')[0], rec[p + 'axis_angle_a'], 4)
    shown = {}
    for l in block(bs, 'Rotor axis definition')[1:]:
        m = re.match(r'\s*angle to (\S+) axis\s+(\S+) deg', l)
        shown[m.group(1)] = float(m.group(2))
    assert len(shown) == 4
    for k, v in shown.items():
        assert agree(v, rec[f'{p}axis_angle.{k}'], 4)
    kin = block(bs, 'Torsional kinetics')
    for name in ('I_alpha', 'I_red', 'r'):
        assert agree(row(kin, name)[0], rec[p + name], 9)
    for name in ('F0', 'F'):
        mhz, cm = row(kin, name)
        assert agree(mhz, rec[p + name], 4) and agree(cm, rec[p + name] / CM1, 9)
    rho = block(bs, 'rho vector')
    for k in 'abc':
        assert agree(row(rho, f'rho_{k}')[0], rec[p + f'rho_{k}'], 7)
    assert agree(row(rho, '|rho|')[0], rec[p + 'rho'], 7)
    ang, fm = nums([l for l in rho if l.startswith('angle to XIAM-model rho')][0])
    assert agree(ang, rec[p + 'rho_model_angle'], 4) and agree(fm, rec[p + 'F_xiam_model'], 4)
    ram = next(b for b in bs if b[0].startswith('RAM frame'))
    assert agree(row(ram, 'theta_RAM')[0], rec[p + 'theta_ram'], 5)
    par = block(bs, 'Rho axis system parameters')
    assert agree(row(par, 'rho')[0], rec[p + 'rho'], 9)
    for name in ('F', 'A_ram', 'B_ram', 'C_ram', 'D_ab', 'D_bc', 'D_ac'):
        mhz, cm = row(par, name)
        assert agree(mhz, rec[p + name], 4) and agree(cm, rec[p + name] / CM1, 9)
    xiam = block(bs, 'Combined axis system parameters')
    for name in ('F', 'F0'):
        assert agree(row(xiam, name)[0], rec[p + name] / 1000, 7)
        assert agree(nums([l for l in xiam if l.startswith(name + ' ') and l.endswith('cm-1')][0])[0],
                     rec[p + name] / CM1, 9)
    tables = []
    for b in bs[bs.index(xiam):]:
        for line in b:
            if line.rstrip().endswith(' unit'):
                tables.append([line])
            elif tables:
                tables[-1].append(line)
    assert len(tables) == 2
    seen = set()
    for t in tables:
        reps = t[0].split()[:-1]
        for line in t[1:]:
            if line.startswith('-'):
                continue
            tok = line.split()
            label, unit, vals = tok[0], tok[-1], [float(x) for x in tok[1:-1]]
            assert len(vals) == 3
            for rep, v in zip(reps, vals):
                if label in ('BJ', 'BK', 'B-'):
                    key = {'BJ': 'BJ', 'BK': 'BK', 'B-': 'B_minus'}[label]
                    scale, dec = {'GHz': (1000, 7), 'cm-1': (CM1, 9)}[unit]
                    assert agree(v, rec[f'xiam.{rep}.{key}'] / scale, dec), (rep, label, unit)
                else:
                    deg = rec[f'{p}xiam.{rep}.{label}']
                    if unit == 'rad':
                        assert agree(v, np.radians(deg), 7), (rep, label)
                    else:
                        assert unit == 'deg' and agree(v, deg, 5), (rep, label)
                seen.add((rep, label, unit))
    assert len({(r, l) for r, l, u in seen if l not in ('BJ', 'BK', 'B-')}) == 6 * 4
    assert {r for r, l, u in seen if l == 'BJ'} == ({'Ir', 'IIr', 'IIIr', 'Il', 'IIl', 'IIIl'} if molecular else set())


def test_printed_values_acetaldehyde(acet, capsys):
    out = cli(capsys, acet, '-r', '1,4,5,6', '-s', '-d')
    res = compute(str(acet), rotor_atoms=[1, 4, 5, 6])
    rec = to_record(res).values
    bs = blocks(out)
    names, d = check_structure(res, rec, bs)
    check_matrix(names, d, bs)
    check_constants(rec, bs)
    check_rotor(rec, bs, 1, True)
    assert 'Torsional coupling' not in out


def test_printed_values_two_rotors(tmp_path, capsys):
    xyz = tmp_path / 'dmse.xyz'
    xyz.write_text(DMSE.read_text())
    out = cli(capsys, xyz, '-r', '1,2,3,4', '-r', '5,6,7,8', '-s', '-d')
    res = compute(str(xyz), rotor_atoms=[[1, 2, 3, 4], [5, 6, 7, 8]])
    rec = to_record(res).values
    bs = blocks(out)
    names, d = check_structure(res, rec, bs)
    check_constants(rec, bs)
    check_rotor(rec, rotor_blocks(bs, 'Rotor 1:', 'Rotor 2:'), 1, True)
    check_rotor(rec, rotor_blocks(bs, 'Rotor 2:', 'Torsional coupling'), 2, False)
    coupling = block(bs, 'Torsional coupling')
    text = '\n'.join(coupling)

    def matrix(title):
        lines = text[text.index(title):].splitlines()[1:3]
        return [nums(l) for l in lines]

    def key(name, i, j):
        i, j = min(i, j) + 1, max(i, j) + 1
        return f'rotor{i}.I_alpha' if name == 'I_alpha' and i == j else f'coupling.{name}.{i}.{j}'

    for title, name, scale, dec in (('I_alpha matrix', 'I_alpha', 1, 6), ('I_red matrix', 'I_red', 1, 6),
                                    ('F matrix (MHz)', 'F', 1, 4), ('F matrix (cm-1)', 'F', CM1, 9),
                                    ('XIAM-model F matrix (MHz)', 'F_xiam_model', 1, 4),
                                    ('XIAM-model F matrix (cm-1)', 'F_xiam_model', CM1, 9)):
        for i, r in enumerate(matrix(title)):
            assert len(r) == 2
            for j, v in enumerate(r):
                assert agree(v, rec[key(name, i, j)] / scale, dec), (title, i, j)


def test_bond_list_and_matrix_rule(capsys):
    ac = DATA / 'ac-ala-ome.xyz'
    out = cli(capsys, ac, '-s', '-d')
    assert 'Bonds (' in out and 'Interatomic distance matrix' not in out
    assert 'The distance matrix of 21 atoms is not printed; add --distances for it.' in out
    full = cli(capsys, ac, '-s', '-d', '--distances')
    assert 'Interatomic distance matrix' in full and 'not printed' not in full
    # a matrix of more than ten atoms continues in blocks of ten columns
    assert full.count('\nC0 ') >= 3
    # 15 atoms or fewer: the matrix needs no option
    assert 'Interatomic distance matrix' in cli(capsys, ACET, '-s', '-d')


def test_isotope_labels_and_files_written(acet, tmp_path, capsys):
    out = cli(capsys, acet, '-r', '1,4,5,6', '-s', '-i', '3-2,0-13', '-o', tmp_path / 'x.csv')
    names = [l.split()[0] for l in block(blocks(out), 'Input coordinates')[2:]]
    assert names == ['13C0', 'C1', 'O2', 'D3', 'H4', 'H5', 'H6']
    assert f'Files written:\n  {tmp_path / "x.csv"}\n  {tmp_path / "x.json"}' in out
    assert 'Files written' not in cli(capsys, acet, '-r', '1,4,5,6', '-s', '-d')
