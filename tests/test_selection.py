"""Atom selection: grammar, errors, one-based numbering and CLI equivalence."""
import subprocess
import sys

import pytest

from conftest import DATA, ROOT
from rotmoments.elements import Atom
from rotmoments.isotopologues import batch_isotopes
from rotmoments.selection import (SelectionError, resolve_atoms, resolve_isotope_sets, resolve_isotopes,
                                  uses_labels)
from rotmoments.tidy import from_json

#acetaldehyde atom symbols, 0-based
SYM = ['C', 'C', 'O', 'H', 'H', 'H', 'H']
ACE = DATA / 'acetaldehyde.xyz'
PHENOL = DATA / 'phenol_rs_larsen1979.xyz'
DMSE = ROOT / 'tests' / 'golden' / 'dmse' / 'dmse_rs.xyz'


def cli(tmp_path, *args):
    cmd = [sys.executable, str(ROOT / 'moments.py'), *args]
    return subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True)


def record(tmp_path, xyz, *args):
    out = tmp_path / 'out.json'
    r = cli(tmp_path, str(xyz), '-q', '-s', '-f', 'json', '-o', str(out), *args)
    assert r.returncode == 0, r.stderr
    rec = from_json(out)
    return rec.values, {k: v for k, v in rec.metadata.items() if k != 'input_file'}


@pytest.mark.parametrize('spec,base,expect', [
    ('1,4,5,6', False, [1, 4, 5, 6]),
    ('C1,H4-H6', False, [1, 4, 5, 6]),
    ('c1, h4-h6', False, [1, 4, 5, 6]),
    ('2,5-7', True, [1, 4, 5, 6]),
    ('C2,H5-H7', True, [1, 4, 5, 6]),
    ('C1,4-6', False, [1, 4, 5, 6]),
])
def test_resolve_atoms(spec, base, expect):
    assert resolve_atoms(spec, SYM, base) == expect


@pytest.mark.parametrize('spec,base,match', [
    ('C2', False, r'atom 2 is O, not C \(atoms are numbered from 0; add --one-based'),
    ('H3-H6', True, r'atom 3 is O, not H'),
    ('H2-H6', False, r'atom 2 is O, not H'),
    ('6-4', False, 'must ascend'),
    ('C1-5', False, 'not a mix'),
    ('C1-H4', False, 'same element'),
    ('0,1', True, 'atom 0 is out of range; valid atoms are 1-7'),
    ('7', False, 'atom 7 is out of range; valid atoms are 0-6'),
    ('D3', False, 'use H'),
    ('Xx3', False, 'not an element symbol'),
    ('H', False, 'cannot read'),
    ('1-2-3', False, 'two endpoints'),
    ('1,,2', False, 'empty'),
    ('1,2-4,3', False, 'more than once'),
])
def test_resolve_atoms_errors(spec, base, match):
    with pytest.raises(SelectionError, match=match):
        resolve_atoms(spec, SYM, base)


def test_isotope_splits_at_last_dash():
    assert resolve_isotopes('0-13', SYM) == [(0, 13)]
    assert resolve_isotopes('H3-H5-2', SYM) == [(3, 2), (4, 2), (5, 2)]
    assert resolve_isotopes('3-5-2,C1-13', SYM) == [(3, 2), (4, 2), (5, 2), (1, 13)]
    assert resolve_isotopes('H4-2', SYM, one_based=True) == [(3, 2)]


@pytest.mark.parametrize('spec,match', [
    ('3', 'expected atoms-massnumber'),
    ('3-H', 'not a mass number'),
    ('3-99', 'H has no isotope with mass number 99 .valid: 1, 2, 3'),
    ('C3-13', 'atom 3 is H, not C'),
    ('99-2', 'out of range'),
])
def test_resolve_isotopes_errors(spec, match):
    with pytest.raises(SelectionError, match=match):
        resolve_isotopes(spec, SYM)


def test_isotope_sets_last_entry_wins():
    assert resolve_isotope_sets('1-13;3-2,3-3;H4-2', SYM) == [{1: 13}, {3: 3}, {4: 2}]


def test_uses_labels():
    assert uses_labels('C1,4') and not uses_labels('1,4-6') and not uses_labels('0-13')


def test_batch_isotopes_resolves_labels():
    atoms = [Atom(s) for s in SYM]
    assert batch_isotopes(atoms, manualsubs='H4-H5-2', one_based=True) == [{3: 2}, {4: 2}]
    assert batch_isotopes(atoms, combosubs='C0-13,C1-13') == [{0: 13}, {1: 13}, {0: 13, 1: 13}]
    assert batch_isotopes(atoms, explicitsubs='C0-13;H3-H4-2') == [{0: 13}, {3: 2, 4: 2}]
    assert batch_isotopes(atoms, autosubs='c,o') == batch_isotopes(atoms, autosubs='C,O')
    with pytest.raises(SelectionError, match='not an element symbol'):
        batch_isotopes(atoms, autosubs='C,Qq')


def test_cli_rotor_forms_equivalent(tmp_path):
    ref = record(tmp_path, ACE, '-r', '1,4,5,6')
    for args in (['-r', 'C1,H4-H6'], ['--one-based', '-r', '2,5-7'], ['--one-based', '-r', 'C2,H5-H7']):
        assert record(tmp_path, ACE, *args) == ref, args


def test_cli_isotope_forms_equivalent(tmp_path):
    ref = record(tmp_path, PHENOL, '-r', '6,12', '-i', '12-2')
    assert record(tmp_path, PHENOL, '-r', '6,12', '-i', 'H12-2') == ref
    assert record(tmp_path, PHENOL, '--one-based', '-r', '7,13', '-i', 'H13-2') == ref
    #a range puts the isotope on every atom of it
    assert record(tmp_path, ACE, '-i', 'H3-H5-2') == record(tmp_path, ACE, '-i', '3-2,4-2,5-2')


@pytest.mark.parametrize('flag,zero,one', [('-m', 'H3-H4-2', 'H4-H5-2'), ('-e', 'H3-2;H3-H4-2', 'H4-2;H4-H5-2'),
                                           ('-c', 'H3-H4-2', 'H4-H5-2')])
def test_cli_batch_label_forms_equivalent(tmp_path, flag, zero, one):
    plain = {'-m': '3-2,4-2', '-e': '3-2;3-2,4-2', '-c': '3-2,4-2'}[flag]

    def batch(*args):
        out = tmp_path / 'all.json'
        r = cli(tmp_path, str(ACE), '-q', '-f', 'json', '-bo', str(out), *args)
        assert r.returncode == 0, r.stderr
        return [r.values for r in from_json(out)]
    ref = batch(flag, plain)
    assert batch(flag, zero) == ref
    assert batch('--one-based', flag, one) == ref


def test_cli_one_based_frame(tmp_path):
    lines = ACE.read_text().splitlines()
    frame2 = [lines[0], lines[1]] + [l.replace('H', 'D', 1) if l.startswith('H') else l for l in lines[2:]]
    xyz = tmp_path / 'two.xyz'
    xyz.write_text('\n'.join(lines + frame2) + '\n')

    def values(*args):
        return record(tmp_path, xyz, *args)[0]
    assert values('--frame', '0') == values('--one-based', '--frame', '1')
    assert values('--frame', '1') == values('--one-based', '--frame', '2')
    assert values('--frame', '1') == values('--one-based', '--frame', '-1')
    bad = cli(tmp_path, str(xyz), '-q', '-s', '-d', '--one-based', '--frame', '0')
    assert bad.returncode == 2 and 'frames count from 1' in bad.stderr
    over = cli(tmp_path, str(xyz), '-q', '-s', '-d', '--one-based', '--frame', '3')
    assert over.returncode == 2 and 'frame 3 requested but the file has 2 frames (1-2)' in over.stderr


def echo(r):
    """The line under the header's Input line, which must be the echo of the resolved atoms."""
    lines = r.stdout.splitlines()
    k = next(i for i, l in enumerate(lines) if l.startswith('Input:'))
    assert lines[k + 2] == ''
    return lines[k + 1]


def test_cli_echo_line(tmp_path):
    r = cli(tmp_path, str(ACE), '-s', '-d', '--one-based', '-r', 'C2,H5-H7', '-i', 'H6-2')
    assert echo(r) == 'Atoms (0-based, as in the output keys): rotor 1 = C1,H4,H5,H6; isotopes H5-2'
    #bare integers in the default base: no echo
    r = cli(tmp_path, str(ACE), '-s', '-d', '-r', '1,4,5,6')
    assert 'Atoms (0-based' not in r.stdout
    r = cli(tmp_path, str(ACE), '-s', '-d', '-r', 'C1,H4-H6')
    assert echo(r) == 'Atoms (0-based, as in the output keys): rotor 1 = C1,H4,H5,H6'
    r = cli(tmp_path, str(ACE), '-s', '-d', '-q', '--one-based', '-r', '2,5-7')
    assert r.stdout == ''


@pytest.mark.parametrize('args,msg', [
    (['-r', 'C2,H4-H6'], "-r: 'C2': atom 2 is O, not C"),
    (['-r', '1,4,9'], 'atom 9 is out of range'),
    (['-i', '99-2'], '-i: \'99\': atom 99 is out of range'),
    (['-i', '3-99'], 'H has no isotope with mass number 99'),
    (['-i', '3'], 'expected atoms-massnumber'),
    (['-m', 'C9-13'], "'C9': atom 9 is out of range"),
    (['-a', 'Qq'], "'Qq' is not an element symbol"),
])
def test_cli_selection_errors_are_clean(tmp_path, args, msg):
    r = cli(tmp_path, str(ACE), '-q', '-s', '-d', *args)
    assert r.returncode == 2 and 'Traceback' not in r.stderr
    assert msg in r.stderr


def test_cli_one_based_rotor_validation_error_note(tmp_path):
    r = cli(tmp_path, str(ACE), '-q', '-s', '-d', '--one-based', '-r', '2,5')
    assert r.returncode == 2 and 'atom labels are 0-based' in r.stderr


def test_xiam_tops_unaffected_by_one_based(tmp_path):
    zero = ['-r', '1,2,3,4', '-r', '5,6,7,8']
    one = ['--one-based', '-r', '2,3,4,5', '-r', '6,7,8,9']
    base = ['-q', '-s', '-d', '--xiam-out', '-']
    plain = cli(tmp_path, str(DMSE), *base, *zero)
    shifted = cli(tmp_path, str(DMSE), *base, *one)
    assert plain.returncode == 0 and shifted.returncode == 0, shifted.stderr
    assert plain.stdout == shifted.stdout
    bad = cli(tmp_path, str(DMSE), *base, *one, '--xiam-tops', '0,1')
    assert bad.returncode == 2 and 'rotors from 1 to 2' in bad.stderr
