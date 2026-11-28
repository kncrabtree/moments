"""Batch modes (-t, -a, -m, -e, -c) produce the expected isotopologue sets."""
import csv
import itertools
import shutil
import subprocess
import sys

import numpy as np
import pytest

import moments
from conftest import DATA, ROOT


def run_batch(tmp_path, fname, *args):
    shutil.copy(DATA / fname, tmp_path / fname)
    cmd = [sys.executable, str(ROOT / 'moments.py'), fname, '-q', '-bo', 'all.csv', *args]
    subprocess.run(cmd, cwd=tmp_path, check=True, capture_output=True, text=True)
    with open(tmp_path / 'all.csv') as f:
        header = next(csv.reader(l for l in f if not l.startswith('#')))
    assert header[:3] == ['key', 'unit', 'Parent']
    labels = header[3:]
    sets = [frozenset((int(s.split('-')[0].lstrip('ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz')),
                       int(s.split('-')[1])) for s in lab.split(',')) for lab in labels]
    assert len(sets) == len(set(sets)), 'duplicate isotopologues'
    return set(sets)


def subs(*pairs):
    return frozenset(pairs)


def test_auto_single_subs(tmp_path):
    got = run_batch(tmp_path, 'ocs.xyz', '-a', 'C,O,S')
    assert got == {subs((0, 13)), subs((1, 18)), subs((2, 34))}


def test_auto_single_subs_selected_elements(tmp_path):
    got = run_batch(tmp_path, 'acetaldehyde.xyz', '-a', 'H')
    assert got == {subs((i, 2)) for i in (3, 4, 5, 6)}


def test_manual_single_subs(tmp_path):
    got = run_batch(tmp_path, 'ocs.xyz', '-m', '2-33,2-34,0-13')
    assert got == {subs((2, 33)), subs((2, 34)), subs((0, 13))}


def test_explicit_subs(tmp_path):
    got = run_batch(tmp_path, 'ocs.xyz', '-e', '0-13;0-13,2-34;1-18')
    assert got == {subs((0, 13)), subs((0, 13), (2, 34)), subs((1, 18))}


def test_combo_subs(tmp_path):
    """Every combination of the listed substitutions, at most one per atom."""
    spec = [(0, 13), (1, 18), (2, 33), (2, 34)]
    got = run_batch(tmp_path, 'ocs.xyz', '-c', ','.join(f'{i}-{m}' for i, m in spec))
    per_atom = {}
    for i, m in spec:
        per_atom.setdefault(i, [None]).append(m)
    expected = set()
    for choice in itertools.product(*per_atom.values()):
        s = frozenset((i, m) for i, m in zip(per_atom, choice) if m is not None)
        if s:
            expected.add(s)
    assert len(expected) == 2 * 2 * 3 - 1
    assert got == expected


def natural_isotopologues(fname, threshold):
    """All isotopologues with whole-molecule natural abundance > threshold."""
    _, atoms, _, _ = moments.readjmol(str(DATA / fname))
    choices = []
    for a in atoms:
        iso = a.element_dict['isotopes']
        choices.append([(mn, v['abundance'] / 100) for mn, v in iso.items()
                        if v['abundance'] is not None and v['abundance'] > 0])
    parent = [a.mass_number for a in atoms]
    out = set()
    for combo in itertools.product(*choices):
        if np.prod([ab for _, ab in combo]) > threshold:
            s = frozenset((i, mn) for i, (mn, _) in enumerate(combo) if mn != parent[i])
            if s:
                out.add(s)
    return out


@pytest.mark.parametrize('fname,threshold', [('ocs.xyz', 1e-8), ('ocs.xyz', 1e-4),
                                             ('acetaldehyde.xyz', 1e-5)])
def test_threshold_subs(tmp_path, fname, threshold):
    got = run_batch(tmp_path, fname, '-t', f'{threshold:g}')
    assert got == natural_isotopologues(fname, threshold)


def test_batch_matches_single(tmp_path):
    """A batch column equals the single calculation with the same isotopes."""
    shutil.copy(DATA / 'acetaldehyde.xyz', tmp_path / 'acetaldehyde.xyz')
    cmd = [sys.executable, str(ROOT / 'moments.py'), 'acetaldehyde.xyz', '-q',
           '-bo', 'all.csv', '-r', '1,4,5,6', '-m', '4-2']
    subprocess.run(cmd, cwd=tmp_path, check=True, capture_output=True)
    with open(tmp_path / 'all.csv') as f:
        rows = list(csv.DictReader(l for l in f if not l.startswith('#')))
    from conftest import calc
    df = calc(DATA / 'acetaldehyde.xyz', rotor_atoms=[1, 4, 5, 6], isotopes={4: 2})
    assert len(rows) == len(df)
    for r in rows:
        assert r['unit'] == df['unit'][r['key']]
        assert np.isclose(float(r['H4-2']), df['value'][r['key']], rtol=1e-12), r['key']


def test_auto_subs_exact_symbols(tmp_path):
    """-a Cl must not also substitute C (symbols are matched exactly)."""
    got = run_batch(tmp_path, 'cl-succinimide.xyz', '-a', 'Cl')
    assert got == {subs((1, 37))}


def test_batch_folder_plot_names(tmp_path):
    shutil.copy(DATA / 'ocs.xyz', tmp_path / 'ocs.xyz')
    cmd = [sys.executable, str(ROOT / 'moments.py'), 'ocs.xyz', '-q', '-m', '2-34', '-bf', 'out']
    subprocess.run(cmd, cwd=tmp_path, check=True, capture_output=True)
    names = sorted(p.name for p in (tmp_path / 'out').iterdir())
    assert names == ['ocs1-planes.png', 'ocs1.csv', 'ocs1.json', 'ocs2-planes.png', 'ocs2.csv', 'ocs2.json']


def test_batch_outfile_and_plotfile_without_folder(tmp_path):
    """-o and -p name per-calculation files, which only -bf writes: without it the batch
    runs and writes just the batch table."""
    shutil.copy(DATA / 'ocs.xyz', tmp_path / 'ocs.xyz')
    cmd = [sys.executable, str(ROOT / 'moments.py'), 'ocs.xyz', '-q', '-m', '2-34', '-o', 'one.csv', '-p', 'fig']
    subprocess.run(cmd, cwd=tmp_path, check=True, capture_output=True)
    assert sorted(p.name for p in tmp_path.iterdir()) == ['ocs-all.csv', 'ocs-all.json', 'ocs.xyz']
    with_folder = cmd + ['-bf', 'out']
    subprocess.run(with_folder, cwd=tmp_path, check=True, capture_output=True)
    assert sorted(p.name for p in (tmp_path / 'out').iterdir()) == [
        'fig1-planes.png', 'fig2-planes.png', 'one1.csv', 'one1.json', 'one2.csv', 'one2.json']


def test_default_output_name_from_dotted_folder(tmp_path):
    """Default outputs follow the input path minus its extension, even when a folder name has a dot."""
    sub = tmp_path / 'a.b' / 'sub'
    sub.mkdir(parents=True)
    shutil.copy(DATA / 'ocs.xyz', sub / 'ocs.xyz')
    cmd = [sys.executable, str(ROOT / 'moments.py'), './a.b/sub/ocs.xyz', '-q', '-s']
    subprocess.run(cmd, cwd=tmp_path, check=True, capture_output=True)
    assert (sub / 'ocs-moments.csv').exists()
    assert not [p.name for p in tmp_path.iterdir() if p.name.startswith('-')]


def batch_columns(path, *args):
    """({isotopologue label: abundance} of the batch CSV, stderr) of a -t run."""
    from rotmoments import read_csv
    cmd = [sys.executable, str(ROOT / 'moments.py'), path.name, '-q', '-bo', 'all.csv', *args]
    proc = subprocess.run(cmd, cwd=path.parent, check=True, capture_output=True, text=True)
    df, _ = read_csv(path.parent / 'all.csv')
    return {c: df.loc['abundance', c] for c in df.columns[1:]}, proc.stderr


def test_threshold_ignores_file_isotopes(tmp_path):
    """-t refers to the most abundant isotope of every atom: a labeled input
    file gives the list and abundances of the unlabeled one."""
    (tmp_path / 'plain').mkdir()
    (tmp_path / 'labeled').mkdir()
    lines = (DATA / 'acetaldehyde.xyz').read_text().splitlines()
    (tmp_path / 'plain' / 'a.xyz').write_text('\n'.join(lines) + '\n')
    lines[2] += '\t13'
    lines[4] += '\t18'
    (tmp_path / 'labeled' / 'a.xyz').write_text('\n'.join(lines) + '\n')
    want, err0 = batch_columns(tmp_path / 'plain' / 'a.xyz', '-t', '1e-5')
    got, err = batch_columns(tmp_path / 'labeled' / 'a.xyz', '-t', '1e-5')
    assert 'warning' not in err0
    assert list(got) == list(want) and len(got) > 5
    assert all(got[k] == want[k] for k in want)
    assert min(want.values()) > 1e-5
    assert err.count('ignoring the isotopes in the input file') == 1
    assert 'C0-13' in err and 'O2-18' in err


def test_threshold_accepts_explicit_most_abundant_label(tmp_path):
    """A label naming the most abundant isotope is not a deviation."""
    lines = (DATA / 'acetaldehyde.xyz').read_text().splitlines()
    lines[2] += '\t12'
    (tmp_path / 'a.xyz').write_text('\n'.join(lines) + '\n')
    _, err = batch_columns(tmp_path / 'a.xyz', '-t', '1e-5')
    assert 'warning' not in err
