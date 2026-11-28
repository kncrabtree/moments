"""Golden regression: the CLI output agrees with the frozen legacy CSVs (the
old param/unit/comment format) within tolerance.

legacy_expected maps every legacy row onto the new keys and canonical units
(cm-1 and GHz rows scaled to MHz, rad rows to deg, atom comments parsed into
coordinates). The comparison fails on an unmapped legacy row, a new key that
no legacy row accounts for, a value outside tolerance, and a metadata
mismatch. Several legacy rows (MHz, GHz, cm-1) can map to one new key; each is
checked."""
import csv
import math
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

import rotmoments
from conftest import ROOT

sys.path.insert(0, str(ROOT / 'tests' / 'golden'))
from cases import EXAMPLES, LITERATURE, literature_args  # noqa: E402

GOLDEN = ROOT / 'tests' / 'golden'
EX = ROOT / 'examples'

CM1 = 29979.2458
RTOL = 1e-10
# absolute floors, in the legacy unit, for values that are round-off limited near zero
ATOL = {'deg': 1e-8, 'rad': 1e-8, 'MHz': 1e-6, 'GHz': 1e-9, 'cm-1': 1e-10,
        'amu A^2': 1e-9, '': 1e-10, 'amu': 1e-10}
# atom coordinates in the legacy comment carry 8 decimals
COORD_ATOL = 5e-9 + 1e-12

# legacy unit -> (scale to the canonical unit, canonical unit)
CONVERT = {'MHz': (1.0, 'MHz'), 'GHz': (1000.0, 'MHz'), 'cm-1': (CM1, 'MHz'),
           'deg': (1.0, 'deg'), 'rad': (180.0 / math.pi, 'deg'),
           'amu A^2': (1.0, 'amu A^2'), '': (1.0, '')}

# legacy param -> new key, with the legacy units each can appear in
RENAMED = {'f_a': 'abundance', 'F (XIAM model)': 'F_xiam_model', 'rho model angle': 'rho_model_angle'}
LEGACY_UNITS = {}
for p in ('A', 'B', 'C', 'F', 'A_ram', 'B_ram', 'C_ram', 'D_ab', 'D_bc', 'D_ac'):
    LEGACY_UNITS[p] = ('MHz', 'cm-1')
LEGACY_UNITS['F0'] = ('MHz', 'GHz', 'cm-1')
for p in ('Paa', 'Pbb', 'Pcc', 'Delta', 'I_alpha'):
    LEGACY_UNITS[p] = ('amu A^2',)
for p in ('lambda_a', 'lambda_b', 'lambda_c', 'rho_a', 'rho_b', 'rho_c', 'rho', 'r', 'f_a'):
    LEGACY_UNITS[p] = ('',)
LEGACY_UNITS['F (XIAM model)'] = ('MHz',)
LEGACY_UNITS['rho model angle'] = ('deg',)

XIAM = re.compile(r'^(BJ|BK|B-|d|e|b|g)(IIIr|IIr|Ir|IIIl|IIl|Il)$')
XIAM_KEYS = {'BJ': 'BJ', 'BK': 'BK', 'B-': 'B_minus', 'd': 'delta', 'e': 'epsilon', 'b': 'beta', 'g': 'gamma'}
ANGLE = re.compile(r'^angle\((.+)\)$')


def map_row(param, unit):
    """(new key, legacy unit) for a legacy row, or None if it maps to nothing.
    Atom rows (unit amu) are handled by the caller, never by name: the param C
    collides with atom names such as C0."""
    m = XIAM.match(param)
    if m:
        group = m.group(1)
        units = ('GHz', 'cm-1') if group in ('BJ', 'BK', 'B-') else ('rad', 'deg')
        return (f'xiam.{m.group(2)}.{XIAM_KEYS[group]}', unit) if unit in units else None
    m = ANGLE.match(param)
    if m:
        return (f'axis_angle.{m.group(1)}', unit) if unit == 'deg' else None
    if param in LEGACY_UNITS and unit in LEGACY_UNITS[param]:
        return RENAMED.get(param, param), unit
    return None


def parse_rotor_atoms(s):
    return [int(x) for x in s.strip('[]').split()]


def legacy_expected(path):
    """Parse a legacy CSV (single or batch) into
    ({(new key, column): [(expected canonical value, atol), ...]}, expected metadata).
    Columns are 'value' for a single calculation and the isotopologue labels for
    a batch; the metadata of a batch has an 'isotopologues' list instead of a
    molecule."""
    with open(path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        fields = reader.fieldnames
    batch = 'value' not in fields
    columns = [c for c in fields if c not in ('param', 'unit')] if batch else ['value']
    expected = {}
    meta = {'rotor': None}

    def add(key, col, value, atol):
        expected.setdefault((key, col), []).append((value, atol))

    for row in rows:
        param, unit = row['param'], row['unit']
        if not batch and param == '' and unit == '':
            meta['molecule'] = row['value']
        elif unit == 'amu':
            for col in columns:
                add(f'atom.{param}.mass', col, float(row[col]), ATOL['amu'])
            if not batch:
                for k, x in zip('abc', row['comment'].split(',')):
                    add(f'atom.{param}.{k}', 'value', float(x), COORD_ATOL)
        elif param == 'Rotor' and unit == 'index':
            atoms = {tuple(parse_rotor_atoms(row[c])) for c in columns}
            assert len(atoms) == 1, f'{path.name}: rotor atoms differ between columns'
            meta['rotor'] = {'atoms': list(atoms.pop())}
        elif param == 'Rotor axis' and unit == '':
            axes = {row[c] for c in columns}
            assert len(axes) == 1, f'{path.name}: rotor axis differs between columns'
            meta['rotor']['axis_definition'] = axes.pop()
        else:
            mapped = map_row(param, unit)
            assert mapped is not None, f'{path.name}: legacy row {(param, unit)} maps to no new key'
            key, lunit = mapped
            scale, canonical = CONVERT[lunit]
            assert rotmoments.tidy.param_info(key)[0] == canonical, (key, canonical)
            for col in columns:
                add(key, col, float(row[col]) * scale, ATOL[lunit] * scale)
    if batch:
        meta['isotopologues'] = columns
    return expected, meta


def new_values(path):
    """({(key, column): float}, metadata) of a new-format CSV (single or batch)."""
    out = rotmoments.read_csv(path)
    if isinstance(out, tuple):
        df, meta = out
        return {(k, c): float(df.loc[k, c]) for k in df.index for c in df.columns[1:]}, meta
    return {(k, 'value'): v for k, v in out.values.items()}, out.metadata


def close(got, exp, atol):
    return got == exp or abs(got - exp) <= atol + RTOL * abs(exp)


def assert_matches_legacy(got_path, legacy_path, xyz):
    expected, meta = legacy_expected(legacy_path)
    got, got_meta = new_values(got_path)
    name = got_path.name

    # every new key is accounted for by a legacy row; a legacy batch table has no
    # atom coordinates, so those keys are exempt there
    batch = 'isotopologues' in meta
    orphans = {k for k in got.keys() - expected.keys()
               if not (batch and re.fullmatch(r'atom\.[A-Za-z]+\d+\.[abc]', k[0]))}
    assert not orphans, f'{name}: new keys with no legacy source: {sorted(orphans)[:5]}'
    missing = expected.keys() - got.keys()
    assert not missing, f'{name}: missing {sorted(missing)[:5]}'
    for k, checks in expected.items():
        for exp, atol in checks:
            assert close(got[k], exp, atol), f'{name} {k}: {got[k]!r} vs {exp!r} (atol {atol})'

    # metadata
    assert got_meta['input_file'] == xyz and got_meta['input_units'] == 'angstrom'
    if batch:
        assert got_meta['isotopologues'] == meta['isotopologues']
    else:
        assert got_meta['molecule'] == meta['molecule']
    rotor = got_meta['rotor']
    if meta['rotor'] is None:
        assert rotor is None, f'{name}: unexpected rotor {rotor}'
    else:
        assert rotor is not None
        assert rotor['atoms'] == meta['rotor']['atoms']
        assert rotor['axis_definition'] == meta['rotor']['axis_definition']
    return got


def assert_json_matches_csv(csv_path):
    """The JSON written beside a CSV holds the same Records, exactly."""
    out = rotmoments.read_csv(csv_path)
    recs = rotmoments.from_json(csv_path.with_suffix('.json'))
    if isinstance(out, tuple):
        df, meta = out
        assert [r.metadata['isotopologue'] for r in recs] == meta['isotopologues'] == list(df.columns[1:])
        for r in recs:
            assert r.values == df[r.metadata['isotopologue']].to_dict()
    else:
        assert recs.values == out.values and list(recs.values) == list(out.values)
        assert recs.metadata == out.metadata


def run(cwd, args):
    cmd = [sys.executable, str(ROOT / 'moments.py'), *args]
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True).stdout


@pytest.mark.parametrize('d,xyz,args,stem', EXAMPLES, ids=[e[3] + ('-batch' if any(a in e[2] for a in ('-t', '-a')) else '') for e in EXAMPLES])
def test_example(tmp_path, d, xyz, args, stem):
    shutil.copy(EX / d / xyz, tmp_path / xyz)
    run(tmp_path, [xyz, *args, '-s'])
    batch = any(a in args for a in ('-t', '-a', '-m', '-e', '-c'))
    refs = [EX / d / (f'{stem}-all.csv' if batch else f'{stem}-moments.csv')]
    if '-bf' in args:
        refs += sorted((EX / d / args[args.index('-bf') + 1]).glob('*.csv'))
    for ref in refs:
        got = tmp_path / ref.relative_to(EX / d)
        assert_matches_legacy(got, ref, xyz)
        assert_json_matches_csv(got)


@pytest.mark.parametrize('d,xyz,args,stem', LITERATURE, ids=[c[3] for c in LITERATURE])
def test_literature(tmp_path, d, xyz, args, stem):
    shutil.copy(GOLDEN / d / xyz, tmp_path / xyz)
    run(tmp_path, literature_args(xyz, args, stem))
    csvname = literature_args(xyz, args, stem)[-1]
    assert_matches_legacy(tmp_path / csvname, GOLDEN / d / csvname, xyz)
    assert_json_matches_csv(tmp_path / csvname)


def test_cli_prints_without_error(tmp_path):
    """The printed report runs to completion for single and batch modes."""
    shutil.copy(EX / 'acetaldehyde' / 'acetaldehyde.xyz', tmp_path)
    out = run(tmp_path, ['acetaldehyde.xyz', '-r', '1,4,5,6', '-s', '-d'])
    assert 'Rho Axis System Parameters' in out and 'IIIl' in out
    out = run(tmp_path, ['acetaldehyde.xyz', '-r', '1,4,5,6', '-s', '-d', '-a', 'H'])
    assert 'rho_model_angle' in out and out.rstrip().splitlines()[-1].startswith('atom.H6.c')


def test_adapter_rejects_unmapped_and_orphans(tmp_path):
    """The comparison fails on an unmapped legacy row, an orphan new key, a
    value out of tolerance and a metadata mismatch."""
    shutil.copy(EX / 'acetaldehyde' / 'acetaldehyde.xyz', tmp_path / 'a.xyz')
    run(tmp_path, ['a.xyz', '-r', '1,4,5,6', '-s', '-n', 'acetaldehyde', '-o', 'new.csv'])
    ref = (EX / 'acetaldehyde' / 'acetaldehyde-moments.csv').read_text().splitlines()
    new = tmp_path / 'new.csv'

    def legacy(name, lines):
        p = tmp_path / name
        p.write_text('\n'.join(lines) + '\n')
        return p

    assert_matches_legacy(new, legacy('ok.csv', ref), 'a.xyz')
    with pytest.raises(AssertionError, match='maps to no new key'):
        assert_matches_legacy(new, legacy('unmapped.csv', ref + ['mystery,1.0,MHz,x']), 'a.xyz')
    with pytest.raises(AssertionError, match='no legacy source'):
        assert_matches_legacy(new, legacy('orphan.csv', [l for l in ref if not l.startswith('Delta,')]), 'a.xyz')
    with pytest.raises(AssertionError, match='vs'):
        assert_matches_legacy(new, legacy('value.csv', [l.replace('A,56847.1', 'A,56847.2', 1) for l in ref]), 'a.xyz')
    with pytest.raises(AssertionError, match='principal'):
        assert_matches_legacy(new, legacy('meta.csv', [l.replace('Rotor axis,principal', 'Rotor axis,bond') for l in ref]), 'a.xyz')
    with pytest.raises(AssertionError):
        assert_matches_legacy(new, legacy('mol.csv', [l.replace(',acetaldehyde,', ',other,', 1) for l in ref]), 'a.xyz')
