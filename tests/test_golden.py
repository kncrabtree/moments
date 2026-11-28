"""Golden regression: printed output byte-identical, CSVs equal to rtol 1e-12."""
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


def run(cwd, args):
    cmd = [sys.executable, str(ROOT / 'moments.py'), *args]
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True).stdout


def assert_csv_equal(got, ref):
    with open(got) as f:
        g = list(csv.reader(f))
    with open(ref) as f:
        r = list(csv.reader(f))
    assert len(g) == len(r), f'{got.name}: {len(g)} rows vs {len(r)}'
    for i, (gr, rr) in enumerate(zip(g, r)):
        assert len(gr) == len(rr), f'{got.name} row {i}'
        for a, b in zip(gr, rr):
            if a == b:
                continue
            try:
                fa, fb = float(a), float(b)
            except ValueError:
                # comma-separated coordinates in the comment column
                fa = np.array(a.split(','), float)
                fb = np.array(b.split(','), float)
            assert np.allclose(fa, fb, rtol=1e-12, atol=1e-12), f'{got.name} row {i}: {a} vs {b}'


def strip_command_header(text):
    lines = text.splitlines(keepends=True)
    assert lines[0].startswith('Command:') and lines[1] == '\n'
    return ''.join(lines[2:])


@pytest.mark.parametrize('d,xyz,args,stem', EXAMPLES, ids=[e[3] + ('-subs' if '-a' in e[2] else '') for e in EXAMPLES])
def test_example(tmp_path, d, xyz, args, stem):
    shutil.copy(EX / d / xyz, tmp_path / xyz)
    out = run(tmp_path, [xyz, *args, '-s'])
    assert out == strip_command_header((EX / d / f'{stem}-output.txt').read_text())
    batch = any(a in args for a in ('-t', '-a', '-m', '-e', '-c'))
    refs = [EX / d / (f'{stem}-all.csv' if batch else f'{stem}-moments.csv')]
    if '-bf' in args:
        refs += sorted((EX / d / args[args.index('-bf') + 1]).glob('*.csv'))
    for ref in refs:
        assert_csv_equal(tmp_path / ref.relative_to(EX / d), ref)


@pytest.mark.parametrize('d,xyz,args,stem', LITERATURE, ids=[c[3] for c in LITERATURE])
def test_literature(tmp_path, d, xyz, args, stem):
    shutil.copy(GOLDEN / d / xyz, tmp_path / xyz)
    out = run(tmp_path, literature_args(xyz, args, stem))
    assert out == (GOLDEN / d / f'{stem}-output.txt').read_text()
    csvname = literature_args(xyz, args, stem)[-1]
    assert_csv_equal(tmp_path / csvname, GOLDEN / d / csvname)
