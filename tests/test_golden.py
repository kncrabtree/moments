"""Golden regression: the CLI output agrees with the committed CSV and JSON
files, read through rotmoments.read_csv and from_json.

Each file is compared by key (and, for a batch, by isotopologue column) at
rtol 1e-10 with an absolute floor per unit for values that are round-off
limited near zero. The key sets, the units and the metadata (except the
version) must be identical; the CSV and JSON written by one run must agree."""
import csv
import json
import shutil
import subprocess
import sys

import pytest

import rotmoments
from conftest import ROOT

sys.path.insert(0, str(ROOT / 'tests' / 'golden'))
from cases import EXAMPLES, LITERATURE, literature_args  # noqa: E402

GOLDEN = ROOT / 'tests' / 'golden'
EX = ROOT / 'examples'

RTOL = 1e-10
# absolute floors by canonical unit, for values that are round-off limited near zero
ATOL = {'deg': 1e-8, 'MHz': 1e-6, 'amu A^2': 1e-9, '': 1e-10, 'amu': 1e-10, 'A': 1e-9}


def load_csv(path):
    """(metadata, {column: {key: float}}, {key: unit}) of a new-format CSV; the
    column is 'value' for a single calculation and the isotopologue label for a
    batch, where a key a column lacks is NaN."""
    out = rotmoments.read_csv(path)
    if isinstance(out, tuple):
        df, meta = out
        cols = {c: df[c].to_dict() for c in df.columns[1:]}
        return meta, cols, df['unit'].to_dict()
    # the unit column is read raw, so a unit change is seen rather than masked
    rows = [r for r in csv.reader(l for l in path.read_text().splitlines() if not l.startswith('#'))][1:]
    return out.metadata, {'value': out.values}, {r[0]: r[2] for r in rows}


def load_json(path):
    """The same triple from the JSON file; a batch column holds only the keys of
    its own record."""
    doc = json.loads(path.read_text())
    recs = rotmoments.from_json(path)
    if isinstance(recs, list):
        docs = {d['metadata']['isotopologue']: d for d in doc['isotopologues']}
        cols = {r.metadata['isotopologue']: r.values for r in recs}
        meta = {k: recs[0].metadata[k] for k in ('version', 'molecule', 'input_file', 'input_format', 'input_frame',
                                                   'input_units', 'rotors')}
        meta['isotopologues'] = list(cols)
        units = {k: e['unit'] for d in docs.values() for k, e in d['parameters'].items()}
        return meta, cols, units
    return recs.metadata, {'value': recs.values}, {k: e['unit'] for k, e in doc['parameters'].items()}


def close(got, exp, unit):
    return got == exp or (got != got and exp != exp) or abs(got - exp) <= ATOL[unit] + RTOL * abs(exp)


def assert_same(got, ref, name):
    """got and ref are (metadata, columns, units) triples."""
    gmeta, gcols, gunits = got
    rmeta, rcols, runits = ref
    assert gunits == runits, f'{name}: units differ: {sorted(set(gunits.items()) ^ set(runits.items()))[:5]}'
    assert list(gcols) == list(rcols), f'{name}: columns differ'
    drop = lambda m: {k: v for k, v in m.items() if k != 'version'}
    assert drop(gmeta) == drop(rmeta), f'{name}: metadata differ'
    for col, rvals in rcols.items():
        gvals = gcols[col]
        assert gvals.keys() == rvals.keys(), \
            f'{name} {col}: keys differ: {sorted(gvals.keys() ^ rvals.keys())[:5]}'
        for k, exp in rvals.items():
            assert close(gvals[k], exp, runits[k]), f'{name} {col} {k}: {gvals[k]!r} vs {exp!r}'


def assert_csv_json_agree(csv_path):
    """The JSON written beside a CSV holds the same values exactly."""
    meta, cols, units = load_csv(csv_path)
    jmeta, jcols, junits = load_json(csv_path.with_suffix('.json'))
    assert jmeta == meta
    assert list(jcols) == list(cols)
    for col, jvals in jcols.items():
        for k, v in cols[col].items():
            if k in jvals:
                assert v == jvals[k] or (v != v and jvals[k] != jvals[k]), f'{csv_path.name} {col} {k}'
            else:
                assert v != v, f'{csv_path.name} {col} {k} is absent from the JSON'
        assert junits.items() <= units.items()


def compare_files(got_csv, ref_csv):
    """Compare a new CSV and its JSON sibling with the committed pair, which
    are schema-2 files read without any upgrade."""
    assert ref_csv.read_text().startswith(('# schema: "rotmoments-result/2"', '# schema: "rotmoments-batch/2"'))
    assert '"rotmoments-result/2"' in ref_csv.with_suffix('.json').read_text()[:80] or \
        '"rotmoments-batch/2"' in ref_csv.with_suffix('.json').read_text()[:80]
    assert_same(load_csv(got_csv), load_csv(ref_csv), ref_csv.name)
    assert_same(load_json(got_csv.with_suffix('.json')), load_json(ref_csv.with_suffix('.json')),
                ref_csv.with_suffix('.json').name)
    assert_csv_json_agree(got_csv)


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
        compare_files(got, ref)


@pytest.mark.parametrize('d,xyz,args,stem', LITERATURE, ids=[c[3] for c in LITERATURE])
def test_literature(tmp_path, d, xyz, args, stem):
    shutil.copy(GOLDEN / d / xyz, tmp_path / xyz)
    run(tmp_path, literature_args(xyz, args, stem))
    csvname = literature_args(xyz, args, stem)[-1]
    compare_files(tmp_path / csvname, GOLDEN / d / csvname)


def test_cli_prints_without_error(tmp_path):
    """The printed report runs to completion for single and batch modes."""
    shutil.copy(EX / 'acetaldehyde' / 'acetaldehyde.xyz', tmp_path)
    out = run(tmp_path, ['acetaldehyde.xyz', '-r', '1,4,5,6', '-s', '-d'])
    assert 'Rho axis system parameters' in out and 'IIIl' in out
    out = run(tmp_path, ['acetaldehyde.xyz', '-r', '1,4,5,6', '-s', '-d', '-a', 'H'])
    assert 'rho_model_angle' in out and out.rstrip().splitlines()[-1].startswith('atom.H6.c')


def test_comparison_detects_differences(tmp_path):
    """The comparison fails on a changed value, a missing key, a unit change
    and a metadata change."""
    shutil.copy(EX / 'acetaldehyde' / 'acetaldehyde.xyz', tmp_path / 'a.xyz')
    run(tmp_path, ['a.xyz', '-r', '1,4,5,6', '-s', '-n', 'acetaldehyde', '-o', 'new.csv'])
    new = tmp_path / 'new.csv'
    lines = new.read_text().splitlines(keepends=True)

    def variant(name, edit):
        p = tmp_path / name
        p.write_text(''.join(edit(lines)))
        return p

    good = variant('ok.csv', lambda ls: ls)
    assert_same(load_csv(new), load_csv(good), 'ok')
    value = variant('value.csv', lambda ls: [l.replace('A,56847.1', 'A,56847.2', 1) for l in ls])
    with pytest.raises(AssertionError, match=r'vs'):
        assert_same(load_csv(new), load_csv(value), 'value')
    missing = variant('missing.csv', lambda ls: [l for l in ls if not l.startswith('Delta,')])
    with pytest.raises(AssertionError, match='Delta'):
        assert_same(load_csv(new), load_csv(missing), 'missing')
    unit = variant('unit.csv', lambda ls: [l.replace('A,56847.187147049255,MHz', 'A,56847.187147049255,GHz', 1) for l in ls])
    with pytest.raises(ValueError, match='unit of'):
        load_csv(unit)
    ref = load_csv(good)
    ref[2]['A'] = 'GHz'
    with pytest.raises(AssertionError, match='units differ'):
        assert_same(load_csv(new), ref, 'unit')
    meta = variant('meta.csv', lambda ls: [l.replace('"principal"', '"bond"') for l in ls])
    with pytest.raises(AssertionError, match='metadata differ'):
        assert_same(load_csv(new), load_csv(meta), 'meta')
