"""Golden regression: every number in the output CSVs agrees with the frozen
values within tolerance. Rows are matched by key, (param, unit) for single
calculations and (param, unit, isotopologue column) for batch tables, so
row order and formatting may change freely; added keys are allowed, missing
or changed values are not."""
import csv
import shutil
import subprocess
import sys

import numpy as np
import pytest

from conftest import ROOT

sys.path.insert(0, str(ROOT / 'tests' / 'golden'))
from cases import EXAMPLES, LITERATURE, literature_args  # noqa: E402

GOLDEN = ROOT / 'tests' / 'golden'
EX = ROOT / 'examples'

RTOL = 1e-10
# absolute floors for values that are round-off limited near zero
ATOL = {'deg': 1e-5, 'rad': 1e-8, 'MHz': 1e-6, 'GHz': 1e-9, 'cm-1': 1e-10,
        'amu A^2': 1e-9, '': 1e-10, 'amu': 1e-10}


def run(cwd, args):
    cmd = [sys.executable, str(ROOT / 'moments.py'), *args]
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True).stdout


def keyed(path):
    """{key: value string} for a moments CSV (single or batch)."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        unit = r.get('unit', '')
        if 'value' in r:                       # single calculation
            items = [('value', r['value'])]
            if unit == 'amu':                  # atom rows: PAS coordinates in the comment
                items.append(('coords', r['comment']))
        else:                                  # batch table: one column per isotopologue
            items = [(k, v) for k, v in r.items() if k not in ('param', 'unit')]
        for col, v in items:
            key = (r['param'], unit, col)
            assert key not in out, f'{path.name}: duplicate key {key}'
            out[key] = v
    return out


def assert_csv_close(got, ref):
    g, r = keyed(got), keyed(ref)
    missing = r.keys() - g.keys()
    assert not missing, f'{got.name}: missing {sorted(missing)[:5]}'
    for k, rv in r.items():
        gv = g[k]
        if gv == rv:
            continue
        try:
            a = np.array(gv.split(','), float)
            b = np.array(rv.split(','), float)
        except ValueError:
            pytest.fail(f'{got.name} {k}: {gv!r} vs {rv!r}')
        atol = ATOL.get(k[1], 1e-10)
        assert a.shape == b.shape and np.allclose(a, b, rtol=RTOL, atol=atol), f'{got.name} {k}: {gv} vs {rv}'


@pytest.mark.parametrize('d,xyz,args,stem', EXAMPLES, ids=[e[3] + ('-batch' if any(a in e[2] for a in ('-t', '-a')) else '') for e in EXAMPLES])
def test_example(tmp_path, d, xyz, args, stem):
    shutil.copy(EX / d / xyz, tmp_path / xyz)
    run(tmp_path, [xyz, *args, '-s'])
    batch = any(a in args for a in ('-t', '-a', '-m', '-e', '-c'))
    refs = [EX / d / (f'{stem}-all.csv' if batch else f'{stem}-moments.csv')]
    if '-bf' in args:
        refs += sorted((EX / d / args[args.index('-bf') + 1]).glob('*.csv'))
    for ref in refs:
        assert_csv_close(tmp_path / ref.relative_to(EX / d), ref)


@pytest.mark.parametrize('d,xyz,args,stem', LITERATURE, ids=[c[3] for c in LITERATURE])
def test_literature(tmp_path, d, xyz, args, stem):
    shutil.copy(GOLDEN / d / xyz, tmp_path / xyz)
    run(tmp_path, literature_args(xyz, args, stem))
    csvname = literature_args(xyz, args, stem)[-1]
    assert_csv_close(tmp_path / csvname, GOLDEN / d / csvname)


def test_cli_prints_without_error(tmp_path):
    """The printed report runs to completion for single and batch modes."""
    shutil.copy(EX / 'acetaldehyde' / 'acetaldehyde.xyz', tmp_path)
    out = run(tmp_path, ['acetaldehyde.xyz', '-r', '1,4,5,6', '-s', '-d'])
    assert 'Rho Axis System Parameters' in out and 'IIIl' in out
    out = run(tmp_path, ['acetaldehyde.xyz', '-r', '1,4,5,6', '-s', '-d', '-a', 'H'])
    assert 'rho model angle' in out and out.rstrip().splitlines()[-1].startswith('f_a')
