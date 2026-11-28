"""Schema 2 (rotorN.-prefixed keys, the metadata list 'rotors') and the reading
of schema 1 files, which are upgraded on read. The files in data/schema1 are
schema-1 outputs kept unchanged."""
import dataclasses
import json
import re
import struct

import numpy as np
import pytest

from conftest import DATA, ROOT
from rotmoments import (ROTOR_PARAMS, Record, compute, from_json, read_csv, to_json, to_record, upgrade_v1,
                        write_csv)
from rotmoments.tidy import BATCH_SCHEMA, SCHEMA, param_info

V1 = DATA / 'schema1'
DMSE = ROOT / 'tests' / 'golden' / 'dmse' / 'dmse_rs.xyz'
ACET = DATA / 'acetaldehyde.xyz'


def bits(values):
    return [struct.pack('>d', x) for x in values.values()]


def v1_record(rec):
    """The schema-1 form of a one-rotor schema-2 Record (the inverse rename)."""
    values = {re.sub(r'^rotor1\.', '', k): x for k, x in rec.values.items()}
    meta = {('rotor' if k == 'rotors' else k): (x[0] if x else None) if k == 'rotors' else x
            for k, x in rec.metadata.items()}
    return Record(meta, values)


def test_schema_names():
    assert SCHEMA == 'rotmoments-result/2' and BATCH_SCHEMA == 'rotmoments-batch/2'


def test_rotor_keys_are_prefixed_and_molecule_keys_are_not():
    v = to_record(compute(str(DMSE), rotor_atoms=[1, 2, 3, 4])).values
    assert not set(ROTOR_PARAMS) & set(v)
    assert all(f'rotor1.{k}' in v for k in ROTOR_PARAMS if not k.startswith('axis_angle.'))
    assert {'A', 'abundance', 'xiam.Ir.BJ', 'xiam.IIIl.B_minus'} <= set(v)
    assert 'xiam.Ir.delta' not in v and 'rotor1.xiam.Ir.delta' in v and 'rotor1.xiam.Ir.BJ' not in v
    assert param_info('rotor1.F')[0] == 'MHz' and param_info('rotor12.xiam.Il.beta')[0] == 'deg'
    for bad in ('rotor0.F', 'rotor1.', 'rotor1.xiam.Ir.BJ', 'rotor1.nonsense', 'rotorX.F', 'F'):
        with pytest.raises(KeyError):
            param_info(bad)


def test_no_rotor_record_has_empty_rotors_and_no_rotor_keys():
    rec = to_record(compute(str(ACET)))
    assert rec.metadata['rotors'] == [] and 'rotor' not in rec.metadata
    assert not [k for k in rec.values if k.startswith('rotor') or k.startswith('xiam.')]


def test_upgrade_v1_renames_only():
    rec = to_record(compute(str(DMSE), rotor_atoms=[1, 2, 3, 4], isotopes={2: 2}))
    old = v1_record(rec)
    assert 'F0' in old.values and 'rotor' in old.metadata and 'xiam.Ir.delta' in old.values
    up = upgrade_v1(old)
    assert up == rec
    assert list(up.values) == list(rec.values) and bits(up.values) == bits(rec.values)
    assert list(up.metadata) == list(rec.metadata)


def test_upgrade_v1_without_rotor():
    rec = to_record(compute(str(ACET)))
    old = v1_record(rec)
    assert old.metadata['rotor'] is None
    assert upgrade_v1(old) == rec


def test_upgrade_v1_does_not_touch_its_input():
    old = v1_record(to_record(compute(str(DMSE), rotor_atoms=[1, 2, 3, 4])))
    keys, meta = list(old.values), dict(old.metadata)
    upgrade_v1(old)
    assert list(old.values) == keys and old.metadata == meta


@pytest.mark.parametrize('suffix', ['csv', 'json'])
def test_schema1_single_files_read_upgraded(suffix):
    path = V1 / f'dmse-top1-moments.{suffix}'
    assert '"rotmoments-result/1"' in path.read_text()
    rec = read_csv(path) if suffix == 'csv' else from_json(path)
    assert rec.metadata['rotors'] == [{'atoms': [1, 2, 3, 4], 'frame_atom': 0, 'axis_definition': 'principal',
                                       'axis_definition_requested': 'auto'}]
    assert 'rotor' not in rec.metadata and list(rec.metadata)[-1] == 'rotors'
    assert 'rotor1.F0' in rec.values and 'F0' not in rec.values and 'rotor1.xiam.IIl.gamma' in rec.values
    assert 'xiam.IIl.BK' in rec.values
    new = to_record(compute(str(DMSE), rotor_atoms=[1, 2, 3, 4]))
    #the schema-1 file predates later keys: its keys are the same keys in the same order, without those
    assert list(rec.values) == [k for k in new.values if k in rec.values]
    assert all(np.isclose(rec.values[k], new.values[k], rtol=1e-10, atol=1e-8) for k in rec.values)


def test_schema1_csv_and_json_agree_bitwise():
    assert read_csv(V1 / 'dmse-top1-moments.csv') == from_json(V1 / 'dmse-top1-moments.json')


def test_schema1_without_rotor_read_upgraded():
    csv_rec = read_csv(V1 / 'ocs-moments.csv')
    assert csv_rec.metadata['rotors'] == [] and csv_rec == from_json(V1 / 'ocs-moments.json')
    assert csv_rec.values['A'] == np.inf


def test_schema1_batch_files_read_upgraded():
    df, meta = read_csv(V1 / 'acetaldehyde-all.csv')
    assert meta['rotors'] == [{'atoms': [1, 4, 5, 6], 'frame_atom': 0, 'axis_definition': 'principal',
                               'axis_definition_requested': 'auto'}] and 'rotor' not in meta
    assert df.attrs['metadata'] == meta
    assert 'rotor1.F' in df.index and 'F' not in df.index and df.loc['rotor1.F', 'unit'] == 'MHz'
    recs = from_json(V1 / 'acetaldehyde-all.json')
    assert [r.metadata['isotopologue'] for r in recs] == meta['isotopologues']
    for r in recs:
        assert r.metadata['rotors'] == meta['rotors']
        assert df[r.metadata['isotopologue']].dropna().to_dict() == r.values


def test_schema1_unit_is_still_checked(tmp_path):
    text = (V1 / 'dmse-top1-moments.csv').read_text()
    bad = re.sub(r'^(F0,[^,]*),MHz', r'\1,GHz', text, flags=re.M)
    assert bad != text
    (tmp_path / 'bad.csv').write_text(bad)
    with pytest.raises(ValueError, match='unit of'):
        read_csv(tmp_path / 'bad.csv')


def test_schema2_files_round_trip_with_rotors(tmp_path):
    rec = to_record(compute(str(DMSE), rotor_atoms=[1, 2, 3, 4]))
    write_csv(rec, tmp_path / 'a.csv')
    assert read_csv(tmp_path / 'a.csv') == rec
    doc = json.loads(to_json(rec))
    assert doc['schema'] == SCHEMA and doc['metadata']['rotors'][0]['atoms'] == [1, 2, 3, 4]
    assert 'rotor1.F' in doc['parameters'] and 'F' not in doc['parameters']
    assert from_json(to_json(rec)) == rec


def test_unknown_schema_is_rejected():
    text = to_json(to_record(compute(str(ACET)))).replace('rotmoments-result/2', 'rotmoments-result/3')
    with pytest.raises(ValueError, match='unsupported schema'):
        from_json(text)


def two_rotor_result():
    """A Result carrying the rotors of the two dmse top calculations."""
    top1 = compute(str(DMSE), rotor_atoms=[1, 2, 3, 4])
    top2 = compute(str(DMSE), rotor_atoms=[5, 6, 7, 8])
    return top1, top2, dataclasses.replace(top1, rotors=(top1.rotor, top2.rotor))


def test_result_rotors_and_rotor_property():
    top1, top2, both = two_rotor_result()
    assert top1.rotors == (top1.rotor,) and isinstance(top1.rotors, tuple)
    assert compute(str(ACET)).rotors == () and compute(str(ACET)).rotor is None
    assert both.rotors == (top1.rotor, top2.rotor)
    with pytest.raises(ValueError, match='2 rotors.*Result.rotors'):
        both.rotor
    with pytest.raises(TypeError):
        dataclasses.replace(top1, rotor=top1.rotor)


def test_two_rotor_result_gives_both_namespaces():
    top1, top2, both = two_rotor_result()
    v1, v2, v = (to_record(r).values for r in (top1, top2, both))
    assert [m['atoms'] for m in to_record(both).metadata['rotors']] == [[1, 2, 3, 4], [5, 6, 7, 8]]
    for k, x in v1.items():
        assert v[k] == x
    for k, x in v2.items():
        if k.startswith('rotor1.'):
            assert v['rotor2.' + k[len('rotor1.'):]] == x
    # the molecule-level keys are written once
    assert len(v) == len(v1) + len([k for k in v2 if k.startswith('rotor1.')])
    assert not [k for k in v if k.startswith('rotor3.')]
    assert param_info('rotor2.xiam.Il.gamma')[0] == 'deg'


def test_printed_batch_table_fits_long_keys(capsys):
    from rotmoments.report import print_batch_table
    from rotmoments import batch_table
    rec = to_record(compute(str(DMSE), rotor_atoms=[1, 2, 3, 4]))
    print_batch_table(batch_table([rec]))
    rows = [l for l in capsys.readouterr().out.splitlines() if l.startswith('rotor1.')]
    longest = max(len(k) for k in rec.values)
    assert longest > 20 and len(rows) == len([k for k in rec.values if k.startswith('rotor1.')])
    # the key column is as wide as the longest key, so no key runs into its values
    assert all(l[longest] == ' ' and l[longest - 1] != ' ' or len(l.split()[0]) < longest for l in rows)
    assert all(l.split()[1].replace('.', '', 1).replace('-', '', 1).isdigit() for l in rows)


def test_input_format_and_frame_metadata(tmp_path):
    rec = to_record(compute(str(DATA / 'inputs' / 'orca-scan.out'), frame=1))
    assert rec.metadata['input_format'] == 'orca' and rec.metadata['input_frame'] == 1
    write_csv(rec, tmp_path / 'a.csv')
    to_json(rec, tmp_path / 'a.json')
    assert read_csv(tmp_path / 'a.csv') == rec and from_json(tmp_path / 'a.json') == rec
    assert read_csv(tmp_path / 'a.csv').metadata['input_frame'] == 1


def test_files_without_input_format_read_and_round_trip(tmp_path):
    rec = read_csv(V1 / 'ocs-moments.csv')
    assert 'input_format' not in rec.metadata and 'input_frame' not in rec.metadata
    write_csv(rec, tmp_path / 'a.csv')
    assert 'input_format' not in (tmp_path / 'a.csv').read_text()
    assert read_csv(tmp_path / 'a.csv') == rec
    to_json(rec, tmp_path / 'a.json')
    assert from_json(tmp_path / 'a.json') == rec
