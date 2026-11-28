"""compute() returns a Result without side effects, and the Result agrees with
the table, report and plots built from it."""
import json
import shutil
import struct
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import rotmoments
from conftest import DATA, ROOT, calc, get, read_xyz, write_xyz
from rotmoments import (PARAMS, ROTOR_PARAMS, Record, atoms_table, batch_table, compute, from_json, read_csv,
                        to_json, to_record, to_table, write_csv)
from rotmoments.results import REPRESENTATIONS
from rotmoments.tidy import AXIS_DEFINITIONS, json_path, param_info
from rotmoments.tidy import REPRESENTATIONS as TIDY_REPRESENTATIONS

ACET = DATA / 'acetaldehyde.xyz'
ROTOR = [1, 4, 5, 6]


def test_compute_has_no_side_effects(tmp_path, monkeypatch, capsys):
    xyz = tmp_path / 'acetaldehyde.xyz'
    xyz.write_text(ACET.read_text())
    monkeypatch.chdir(tmp_path)
    before = sorted(p.name for p in tmp_path.iterdir())
    compute(str(xyz), rotor_atoms=ROTOR)
    assert capsys.readouterr().out == ''
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_compute_does_not_import_matplotlib():
    code = (f'import sys; sys.path.insert(0, {str(ROOT / "src")!r})\n'
            'import rotmoments\n'
            f'rotmoments.compute({str(ACET)!r}, rotor_atoms=[1,4,5,6])\n'
            "assert 'matplotlib' not in sys.modules\n")
    subprocess.run([sys.executable, '-c', code], check=True)


def test_rotmoments_is_this_tree():
    assert str(ROOT) in rotmoments.__file__


@pytest.fixture(scope='module')
def result():
    return compute(str(ACET), rotor_atoms=ROTOR)


@pytest.fixture(scope='module')
def df(result):
    return to_table(result)


def test_result_matches_dataframe(result, df):
    r = result.rotor
    assert get(df, 'A', 'MHz') == result.rotational_constants[0]
    assert get(df, 'C', 'MHz') == result.rotational_constants[2]
    assert get(df, 'Delta', 'amu A^2') == result.inertial_defect
    assert get(df, 'Paa', 'amu A^2') == result.second_moments[0]
    assert get(df, 'rotor1.F', 'MHz') == r.F
    assert get(df, 'rotor1.F0', 'MHz') == r.F0
    assert get(df, 'rotor1.I_alpha', 'amu A^2') == r.i_alpha
    assert get(df, 'rotor1.rho_a', '') == r.rho[0]
    assert get(df, 'rotor1.rho', '') == r.rho_magnitude
    assert get(df, 'rotor1.lambda_c', '') == r.axis[2]
    assert get(df, 'rotor1.D_ab', 'MHz') == r.D_ab
    assert get(df, 'rotor1.D_ac', 'MHz') == r.D_ac
    assert get(df, 'rotor1.A_ram', 'MHz') == r.A_ram
    assert get(df, 'rotor1.rho_model_angle', 'deg') == r.rho_model_angle
    assert get(df, 'rotor1.F_xiam_model', 'MHz') == r.F_xiam_model
    assert get(df, 'abundance', '') == result.abundance
    assert df.attrs['metadata']['rotors'][0]['axis_definition'] == r.axis_definition == 'principal'
    for rep, x in r.xiam.items():
        assert get(df, f'xiam.{rep}.BJ', 'MHz') == x.BJ
        assert get(df, f'rotor1.xiam.{rep}.delta', 'deg') == np.degrees(x.delta)
        assert get(df, f'rotor1.xiam.{rep}.gamma', 'deg') == np.degrees(x.gamma)
    assert list(r.xiam) == ['Ir', 'IIr', 'IIIr', 'Il', 'IIl', 'IIIl']


def test_result_geometry(result):
    n = len(result.atoms)
    assert result.pas_coords.shape == (n, 3)
    assert len(result.masses) == n
    # PAS coordinates reproduce the principal moments
    p = result.pas_coords
    m = result.masses
    ia = np.sum(m * (p[:, 1]**2 + p[:, 2]**2))
    assert ia == pytest.approx(result.principal_moments[0], rel=1e-10)
    assert result.distance_matrix.shape == (n, n)
    assert result.rotor.axis_definition == 'principal'
    assert result.rotor.rotor_atoms == tuple(ROTOR)
    assert all(type(i) is int for i in result.rotor.rotor_atoms)


def test_auto_axis_is_resolved():
    r = compute(str(DATA / 'phenol_rs_larsen1979.xyz'), rotor_atoms=[6, 12])
    assert r.rotor.axis_definition == 'com-frame'


def test_moments_calc_equals_to_table():
    for kw in ({}, {'rotor_atoms': ROTOR}, {'rotor_atoms': ROTOR, 'isotopes': {4: 2}}):
        df = calc(ACET, **kw)
        ref = to_table(compute(str(ACET), **kw))
        pd.testing.assert_frame_equal(df, ref)


def test_no_rotor_gives_none():
    r = compute(str(ACET))
    assert r.rotor is None
    assert 'rotor1.F' not in to_table(r).index


def test_coords_are_the_input_geometry():
    result = compute(str(ACET), rotor_atoms=ROTOR)
    lines = ACET.read_text().splitlines()[2:]
    file_coords = np.asarray([l.split()[1:4] for l in lines if l.strip()], float)
    assert np.array_equal(result.coords, file_coords)
    # the center of mass of acetaldehyde is not at the file's origin
    assert np.linalg.norm(rotmoments.com(result.coords, result.masses)) > 1e-3


def test_calc_I_does_not_modify_its_input():
    c = np.array([[0., 0., 0.], [1., 0.2, 0.], [-0.5, 1., 0.3]]) + 5.
    m = np.array([12., 1., 16.])
    before = c.copy()
    I = rotmoments.calc_I(c, m)
    assert np.array_equal(c, before)
    shifted = c - rotmoments.com(c, m)
    assert np.allclose(I, rotmoments.calc_I(shifted, m), rtol=1e-12, atol=1e-12)


# --- tidy records, files and batch tables ---------------------------------------

def bits(values):
    return [struct.pack('>d', x) for x in values.values()]


def cli(cwd, *args, check=True):
    cmd = [sys.executable, str(ROOT / 'moments.py'), *args]
    return subprocess.run(cmd, cwd=cwd, check=check, capture_output=True, text=True)


def test_registry_is_consistent(result):
    assert tuple(REPRESENTATIONS) == TIDY_REPRESENTATIONS
    assert set(AXIS_DEFINITIONS) >= set(result.rotor.axis_angles)
    for key in [*PARAMS, *(f'rotor1.{k}' for k in ROTOR_PARAMS)]:
        unit, desc = param_info(key)
        assert '#' not in desc and '\n' not in desc and desc
    rec = to_record(result)
    for key in rec.values:
        param_info(key)
    # a rotor result emits every registered key except the chosen axis's own angle
    registered = set(PARAMS) | {f'rotor1.{k}' for k in ROTOR_PARAMS}
    missing = registered - set(rec.values)
    assert missing == {f'rotor1.axis_angle.{result.rotor.axis_definition}'}
    with pytest.raises(KeyError):
        param_info('A_mhz')


def test_record_metadata(result):
    m = to_record(result).metadata
    assert m['molecule'] == result.name
    assert m['input_file'] == 'acetaldehyde.xyz' and m['input_units'] == 'angstrom'
    assert m['input_format'] == 'xyz' and m['input_frame'] == 0
    assert m['isotopologue'] == 'Parent'
    assert m['atoms'][2] == {'symbol': 'O', 'mass_number': 16}
    assert m['rotors'] == [{'atoms': ROTOR, 'frame_atom': 0, 'axis_definition': 'principal',
                            'axis_definition_requested': 'auto', 'type': 'methyl'}]
    d = to_record(compute(str(ACET), rotor_atoms=ROTOR, rotor_axis_def='bond', isotopes={4: 2, 1: 13})).metadata
    assert d['isotopologue'] == 'C1-13,H4-2'
    assert d['rotors'][0]['axis_definition'] == d['rotors'][0]['axis_definition_requested'] == 'bond'
    assert d['rotors'][0]['type'] == 'methyl'
    assert to_record(compute(str(ACET))).metadata['rotors'] == []


def test_atoms_table(result):
    t = atoms_table(result)
    assert list(t.columns) == ['symbol', 'mass_number', 'mass', 'a', 'b', 'c']
    assert np.array_equal(t[['a', 'b', 'c']].to_numpy(), result.pas_coords)
    assert list(t.symbol) == [a.symbol for a in result.atoms]


def test_json_round_trip_is_exact(result):
    rec = to_record(result)
    text = to_json(rec)
    back = from_json(text)
    assert back == rec and list(back.values) == list(rec.values)
    assert bits(back.values) == bits(rec.values)
    assert to_json(back) == text
    doc = json.loads(text)
    assert doc['parameters']['rotor1.xiam.Ir.delta'] == {'value': rec.values['rotor1.xiam.Ir.delta'], 'unit': 'deg'}
    assert set(doc['parameters']['A']) == {'value', 'unit'}


def test_json_round_trip_infinite_constant(tmp_path):
    rec = to_record(compute(str(DATA / 'ocs.xyz')))
    assert rec.values['A'] == np.inf
    text = to_json(rec, tmp_path / 'ocs.json')
    # strict JSON: no Infinity token
    doc = json.loads(text, parse_constant=lambda c: pytest.fail(f'non-strict constant {c}'))
    assert doc['parameters']['A'] == {'value': 'inf', 'unit': 'MHz'}
    for src in (text, tmp_path / 'ocs.json'):
        back = from_json(src)
        assert back == rec and back.values['A'] == np.inf
        assert bits(back.values) == bits(rec.values)


def test_json_batch_round_trip():
    recs = [to_record(compute(str(ACET), rotor_atoms=ROTOR, isotopes=i)) for i in (None, {4: 2})]
    text = to_json(recs)
    back = from_json(text)
    assert back == recs and to_json(back) == text
    assert json.loads(text)['schema'] == 'rotmoments-batch/2'


def test_from_json_checks_units(result):
    doc = json.loads(to_json(result))
    doc['parameters']['A']['unit'] = 'GHz'
    with pytest.raises(ValueError, match="unit of 'A'"):
        from_json(json.dumps(doc))
    doc['parameters']['A']['unit'] = 'MHz'
    doc['parameters']['bogus'] = {'value': 1.0, 'unit': ''}
    with pytest.raises(ValueError, match='unknown key'):
        from_json(json.dumps(doc))


def test_csv_header_and_read_back(tmp_path, result):
    rec = to_record(result)
    path = tmp_path / 'a-moments.csv'
    write_csv(rec, path)
    lines = path.read_text().splitlines()
    assert lines[0] == '# schema: "rotmoments-result/2"'
    assert [l.split(':')[0] for l in lines[1:10]] == [f'# {k}' for k in
        ('version', 'molecule', 'input_file', 'input_format', 'input_frame', 'input_units',
         'isotopologue', 'atoms', 'rotors')]
    assert lines[3] == '# input_file: "acetaldehyde.xyz"'
    assert lines[4] == '# input_format: "xyz"' and lines[5] == '# input_frame: 0'
    assert lines[9] == ('# rotors: [{"atoms": [1, 4, 5, 6], "frame_atom": 0, "axis_definition": '
                        '"principal", "axis_definition_requested": "auto", "type": "methyl"}]')
    assert lines[10] == 'key,value,unit,description'
    assert lines[11].startswith('A,56847.187147049255,MHz,')
    back = read_csv(path)
    assert back == rec and bits(back.values) == bits(rec.values)
    # pandas reads the data with comment='#'
    t = pd.read_csv(path, comment='#', keep_default_na=False, float_precision='round_trip')
    assert list(t.columns) == ['key', 'value', 'unit', 'description']
    assert t.value.tolist() == list(rec.values.values())


def test_csv_round_trip_infinite_constant(tmp_path):
    rec = to_record(compute(str(DATA / 'ocs.xyz')))
    path = tmp_path / 'ocs.csv'
    write_csv(rec, path)
    assert ',inf,' in path.read_text()
    back = read_csv(path)
    assert back == rec and back.metadata['rotors'] == []


def test_batch_table_joins_on_key(tmp_path):
    full = to_record(compute(str(ACET), rotor_atoms=ROTOR))
    # same metadata, but a (rotor-free) key subset in one record and the full
    # key set in the opposite order in the other
    plain = {k: v for k, v in full.values.items() if k in to_record(compute(str(ACET))).values}
    a = Record(full.metadata, plain)
    b = Record({**full.metadata, 'isotopologue': 'H4-2'}, dict(reversed(full.values.items())))
    t = batch_table([a, b])
    assert list(t.columns) == ['unit', 'Parent', 'H4-2']
    assert list(t.index) == list(plain) + [k for k in reversed(full.values) if k not in plain]
    assert t.loc['A', 'Parent'] == a.values['A'] and t.loc['A', 'H4-2'] == b.values['A']
    assert np.isnan(t.loc['rotor1.F', 'Parent']) and t.loc['rotor1.F', 'H4-2'] == b.values['rotor1.F']
    assert t.loc['rotor1.F', 'unit'] == 'MHz'
    # the CSV leaves the missing cell empty and reads back aligned on key
    path = tmp_path / 'all.csv'
    write_csv([a, b], path)
    assert 'rotor1.F,MHz,,' in path.read_text()
    df, meta = read_csv(path)
    assert meta['isotopologues'] == ['Parent', 'H4-2'] and meta['rotors'] == full.metadata['rotors']
    assert np.isnan(df.loc['rotor1.F', 'Parent']) and df.loc['rotor1.F', 'H4-2'] == b.values['rotor1.F']
    assert df['H4-2'].to_dict() == b.values


def test_batch_table_rejects_inconsistent_records():
    a = to_record(compute(str(ACET), rotor_atoms=ROTOR))
    plain = to_record(compute(str(ACET), isotopes={4: 2}))
    with pytest.raises(ValueError, match='rotor'):
        batch_table([a, plain])
    other = to_record(compute(str(DATA / 'ocs.xyz')))
    with pytest.raises(ValueError, match='molecule'):
        batch_table([plain, other])


def test_batch_table_duplicate_label_raises():
    a = to_record(compute(str(ACET), rotor_atoms=ROTOR))
    with pytest.raises(ValueError, match='duplicate isotopologue labels'):
        batch_table([a, a])
    b = to_record(compute(str(ACET), rotor_atoms=ROTOR, isotopes={4: 2}))
    with pytest.raises(ValueError, match="'x'"):
        batch_table([a, b, b], labels=['Parent', 'x', 'x'])
    assert list(batch_table([a, b], labels=['p', 'q']).columns) == ['unit', 'p', 'q']


def batch_labels(path):
    return read_csv(path)[1]['isotopologues']


def test_cli_skips_isotopologue_identical_to_parent(tmp_path):
    shutil.copy(DATA / 'ocs.xyz', tmp_path / 'ocs.xyz')
    p = cli(tmp_path, 'ocs.xyz', '-q', '-s', '-m', '0-12', '-bo', 'all.csv')
    assert 'warning: skipping 0-12: identical to the parent' in p.stderr
    assert batch_labels(tmp_path / 'all.csv') == ['Parent']


def test_cli_skips_repeated_isotopologue(tmp_path):
    shutil.copy(DATA / 'ocs.xyz', tmp_path / 'ocs.xyz')
    p = cli(tmp_path, 'ocs.xyz', '-q', '-s', '-m', '0-13,0-13', '-bf', 'd', '-bo', 'all.csv')
    assert 'warning: skipping 0-13: identical to entry 0-13' in p.stderr
    assert batch_labels(tmp_path / 'all.csv') == ['Parent', 'C0-13']
    assert sorted(x.name for x in (tmp_path / 'd').iterdir()) == ['ocs1.csv', 'ocs1.json', 'ocs2.csv', 'ocs2.json']
    p = cli(tmp_path, 'ocs.xyz', '-q', '-s', '-c', '1-17,1-18', '-bo', 'c.csv')
    assert p.stderr == '' and batch_labels(tmp_path / 'c.csv') == ['Parent', 'O1-17', 'O1-18']


def test_cli_skips_input_file_isotopologue(tmp_path):
    syms, c = read_xyz(DATA / 'ocs.xyz')
    write_xyz(tmp_path / 'c13.xyz', syms, c, mass_numbers=[13, None, None])
    p = cli(tmp_path, 'c13.xyz', '-q', '-s', '-a', 'C,S', '-bo', 'all.csv')
    assert 'warning: skipping 0-13: identical to the parent' in p.stderr
    assert batch_labels(tmp_path / 'all.csv') == ['C0-13', 'C0-13,S2-34']


def data_files(path):
    return sorted(p.name for p in path.iterdir() if p.suffix in ('.csv', '.json'))


def test_cli_formats(tmp_path):
    for name, fmt, expected in [('both', None, ['both-moments.csv', 'both-moments.json']),
                                ('j', 'json', ['j-moments.json']),
                                ('c', 'csv', ['c-moments.csv']),
                                ('cj', 'json,csv', ['cj-moments.csv', 'cj-moments.json'])]:
        d = tmp_path / name
        d.mkdir()
        shutil.copy(DATA / 'ocs.xyz', d / f'{name}.xyz')
        cli(d, f'{name}.xyz', '-q', '-s', *(['-f', fmt] if fmt else []))
        assert [p for p in data_files(d) if not p.endswith('.xyz')] == expected
    bad = cli(tmp_path / 'c', 'c.xyz', '-q', '-s', '-f', 'xml', check=False)
    assert bad.returncode != 0 and '--format' in bad.stderr


def test_cli_no_data_files(tmp_path):
    shutil.copy(DATA / 'ocs.xyz', tmp_path / 'ocs.xyz')
    cli(tmp_path, 'ocs.xyz', '-q', '-s', '-d')
    cli(tmp_path, 'ocs.xyz', '-q', '-s', '-d', '-f', 'json')
    cli(tmp_path, 'ocs.xyz', '-q', '-s', '-d', '-a', 'C', '-bo', 'x.csv')
    assert data_files(tmp_path) == []


def test_cli_output_name_json_beside_csv(tmp_path):
    shutil.copy(DATA / 'ocs.xyz', tmp_path / 'ocs.xyz')
    cli(tmp_path, 'ocs.xyz', '-q', '-s', '-o', 'one.csv')
    cli(tmp_path, 'ocs.xyz', '-q', '-s', '-o', 'two')
    cli(tmp_path, 'ocs.xyz', '-q', '-s', '-m', '0-13', '-bf', 'out', '-bo', 'all.csv', '-f', 'json')
    assert sorted(p.name for p in tmp_path.iterdir() if p.name != 'ocs.xyz') == ['all.json', 'one.csv', 'one.json', 'out', 'two', 'two.json']
    assert (tmp_path / 'two').read_text().startswith('# schema:')
    assert sorted(p.name for p in (tmp_path / 'out').iterdir()) == ['ocs1.json', 'ocs2.json']


def test_from_json_rejects_invalid_values(result):
    doc = json.loads(to_json(result))
    good = doc['parameters']['A']['value']
    for bad in (True, None, 'abc', 'Infinity', '1.5', [1.0]):
        doc['parameters']['A']['value'] = bad
        with pytest.raises(ValueError, match='invalid value'):
            from_json(json.dumps(doc))
    doc['parameters']['A']['value'] = good
    doc['parameters']['B'] = {'value': 1.0}
    with pytest.raises(ValueError, match='value and a unit'):
        from_json(json.dumps(doc))
    doc['parameters']['B'] = {'unit': 'MHz'}
    with pytest.raises(ValueError, match='value and a unit'):
        from_json(json.dumps(doc))
    doc['parameters']['B'] = {'value': 3, 'unit': 'MHz'}
    assert from_json(json.dumps(doc)).values['B'] == 3.0
    doc['parameters']['B'] = {'value': '-inf', 'unit': 'MHz'}
    assert from_json(json.dumps(doc)).values['B'] == -np.inf


def test_record_equality_treats_nan_as_equal(tmp_path):
    rec = Record({'molecule': 'x'}, {'A': np.nan, 'B': 1.0})
    assert rec == Record({'molecule': 'x'}, {'A': np.nan, 'B': 1.0})
    assert rec != Record({'molecule': 'x'}, {'A': 0.0, 'B': 1.0})
    assert rec != Record({'molecule': 'y'}, {'A': np.nan, 'B': 1.0})
    assert rec != Record({'molecule': 'x'}, {'A': np.nan})
    full = to_record(compute(str(ACET), rotor_atoms=ROTOR))
    full.values['rotor1.rho_model_angle'] = np.nan
    assert from_json(to_json(full)) == full
    write_csv(full, tmp_path / 'n.csv')
    assert read_csv(tmp_path / 'n.csv') == full


def test_cli_json_output_names(tmp_path):
    shutil.copy(DATA / 'ocs.xyz', tmp_path / 'ocs.xyz')
    cli(tmp_path, 'ocs.xyz', '-q', '-s', '-f', 'json', '-o', 'res.json')
    cli(tmp_path, 'ocs.xyz', '-q', '-s', '-f', 'json', '-a', 'C', '-bo', 'b.json')
    assert sorted(p.name for p in tmp_path.iterdir() if p.name != 'ocs.xyz') == ['b.json', 'res.json']
    assert from_json(tmp_path / 'res.json').metadata['molecule'] == 'ocs'
    assert len(from_json(tmp_path / 'b.json')) == 2
    # both formats cannot share one .json name
    p = cli(tmp_path, 'ocs.xyz', '-q', '-s', '-o', 'x.json', check=False)
    assert p.returncode != 0 and 'both' in p.stderr
    assert json_path('r.csv') == 'r.json' and json_path('r') == 'r.json' and json_path('r.json') == 'r.json'


def test_dotted_paths_and_names(tmp_path):
    sub = tmp_path / 'a.b' / 'sub'
    sub.mkdir(parents=True)
    syms, c = read_xyz(DATA / 'ocs.xyz')
    write_xyz(sub / 'o.c.s.xyz', syms, c, name='')
    cli(tmp_path, './a.b/sub/o.c.s.xyz', '-q', '-s', '-a', 'C', '-bf', 'bfo')
    assert sorted(p.name for p in sub.iterdir()) == ['o.c.s-all.csv', 'o.c.s-all.json', 'o.c.s.xyz']
    assert sorted(p.name for p in (tmp_path / 'bfo').iterdir()) == ['o.c.s1.csv', 'o.c.s1.json', 'o.c.s2.csv', 'o.c.s2.json']
    assert from_json(sub / 'o.c.s-all.json')[0].metadata['molecule'] == 'o.c.s'
    assert read_csv(sub / 'o.c.s-all.csv')[1]['molecule'] == 'o.c.s'
    # -n names the molecule only; file names follow the input
    cli(tmp_path, './a.b/sub/o.c.s.xyz', '-q', '-s', '-n', 'carbonyl sulfide')
    assert read_csv(sub / 'o.c.s-moments.csv').metadata['molecule'] == 'carbonyl sulfide'
