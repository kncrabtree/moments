"""Warnings as data: the optional warnings list of a Record, in JSON, CSV and the CLI."""
import json
import subprocess
import sys

import pytest

from conftest import DATA, ROOT
from rotmoments import compute, from_json, moments_calc, read_csv, to_json, to_record, to_table, write_csv

XYZ = DATA / 'acetaldehyde.xyz'
DISTORTED = DATA / 'rotors' / 'toluene-h-off20.xyz'
MESSAGES = ['first warning', 'second "quoted" warning\nover two lines']


def with_warnings(rec, warnings):
    rec.warnings = list(warnings)
    return rec


def cli(tmp_path, *args):
    return subprocess.run([sys.executable, str(ROOT / 'moments.py'), *args], cwd=tmp_path,
                          capture_output=True, text=True)


def test_record_without_warnings_writes_no_key_or_line(tmp_path):
    rec = to_record(compute(XYZ, rotor_atoms=[1, 4, 5, 6]))
    assert rec.warnings == []
    assert 'warnings' not in json.loads(to_json(rec))
    write_csv(rec, tmp_path / 'a.csv')
    assert '# warnings' not in (tmp_path / 'a.csv').read_text()


def test_warnings_round_trip_through_json_and_csv(tmp_path):
    rec = with_warnings(to_record(compute(XYZ, rotor_atoms=[1, 4, 5, 6])), MESSAGES)
    doc = json.loads(to_json(rec))
    assert doc['warnings'] == MESSAGES and list(doc)[-1] == 'warnings'
    assert from_json(to_json(rec)) == rec
    write_csv(rec, tmp_path / 'a.csv')
    assert read_csv(tmp_path / 'a.csv') == rec
    assert 'warnings' not in read_csv(tmp_path / 'a.csv').metadata


def test_equality_includes_warnings():
    rec = to_record(compute(XYZ))
    assert rec != with_warnings(to_record(compute(XYZ)), ['x'])


def test_table_carries_warnings():
    rec = with_warnings(to_record(compute(XYZ)), MESSAGES)
    df = to_table(rec)
    assert df.attrs['warnings'] == MESSAGES
    assert to_json(df) == to_json(rec)
    assert 'warnings' not in to_table(to_record(compute(XYZ))).attrs


@pytest.mark.parametrize('bad', ['text', [1], {'a': 'b'}])
def test_from_json_rejects_malformed_warnings(bad):
    doc = json.loads(to_json(compute(XYZ)))
    doc['warnings'] = bad
    with pytest.raises(ValueError, match='warnings must be a list of strings'):
        from_json(json.dumps(doc))


def test_batch_json_keeps_each_records_warnings_and_csv_the_union(tmp_path):
    recs = [with_warnings(to_record(compute(XYZ)), ['a', 'b']),
            with_warnings(to_record(compute(XYZ, isotopes={0: 13})), ['b', 'c']),
            to_record(compute(XYZ, isotopes={1: 13}))]
    back = from_json(to_json(recs))
    assert [r.warnings for r in back] == [['a', 'b'], ['b', 'c'], []]
    write_csv(recs, tmp_path / 'b.csv')
    df, meta = read_csv(tmp_path / 'b.csv')
    assert meta['warnings'] == ['a', 'b', 'c']
    assert list(df.columns[1:]) == [r.metadata['isotopologue'] for r in recs]


def test_moments_calc_records_compute_and_run_warnings(tmp_path):
    out = tmp_path / 'x.csv'
    with pytest.warns(Warning) as seen:
        moments_calc(DISTORTED, rotor_atoms=[11, 12, 13, 14], quiet=True, noplots=True, outfile=str(out),
                     run_warnings=['read note'])
    assert sum('deviates' in str(w.message) for w in seen) == 1
    rec = from_json(tmp_path / 'x.json')
    assert rec.warnings[0] == 'read note' and len(rec.warnings) == 2
    assert 'methyl deviates 20.' in rec.warnings[1]
    assert read_csv(out) == rec


def test_moments_calc_without_warnings_leaves_the_record_unchanged(tmp_path):
    out = tmp_path / 'x.csv'
    moments_calc(XYZ, rotor_atoms=[1, 4, 5, 6], quiet=True, noplots=True, outfile=str(out))
    assert from_json(tmp_path / 'x.json') == to_record(compute(XYZ, rotor_atoms=[1, 4, 5, 6]))


def multiframe(tmp_path):
    text = XYZ.read_text().splitlines()
    frame = text[:int(text[0]) + 2]
    path = tmp_path / 'traj.xyz'
    path.write_text('\n'.join(frame + frame) + '\n')
    return path


def test_cli_files_hold_the_stderr_warnings_and_unchanged_numbers(tmp_path):
    path = multiframe(tmp_path)
    proc = cli(tmp_path, str(path), '-r', '1,4,5,6', '-s', '-q')
    assert proc.returncode == 0
    stderr = [l.removeprefix('warning: ') for l in proc.stderr.splitlines() if l.startswith('warning: ')]
    assert len(stderr) == 1
    rec = from_json(tmp_path / 'traj-moments.json')
    assert rec.warnings == stderr
    assert read_csv(tmp_path / 'traj-moments.csv') == rec
    assert rec.values == to_record(compute(XYZ, rotor_atoms=[1, 4, 5, 6])).values


def test_cli_batch_files_hold_isotope_and_run_warnings(tmp_path):
    path = multiframe(tmp_path)
    proc = cli(tmp_path, str(path), '-c', '3-6,0-13', '-s', '-q')
    assert proc.returncode == 0
    recs = from_json(tmp_path / 'traj-all.json')
    run = [l.removeprefix('warning: ') for l in proc.stderr.splitlines() if 'natural abundance' not in l and l.startswith('warning:')]
    assert len(run) == 1 and all(r.warnings[0] == run[0] for r in recs)
    assert [any('no natural abundance' in w for w in r.warnings) for r in recs] == [False, True, False, True]
    assert proc.stderr.count('no natural abundance') == 1
    df, meta = read_csv(tmp_path / 'traj-all.csv')
    assert len(meta['warnings']) == 2
