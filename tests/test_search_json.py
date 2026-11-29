"""search_to_json: the rotmoments-rotor-search/1 document."""
import json

import pytest

import rotmoments
from conftest import DATA
from rotmoments import find_rotors, read_geometry, search_to_json
from rotmoments.detect import RotorCandidate

ROT = DATA / 'rotors'


def doc(name, folds=(3,), isotopes=None, **kw):
    g = read_geometry(ROT / name)
    s = find_rotors(g, folds, isotopes)
    return json.loads(search_to_json(s, g, isotopes=isotopes, **kw)), s


def test_toluene_document():
    d, s = doc('toluene.xyz')
    assert d['schema'] == 'rotmoments-rotor-search/1'
    m = d['metadata']
    assert (m['molecule'], m['input_file'], m['input_format'], m['input_frame'], m['input_units'],
            m['isotopologue'], m['folds'], m['spec_base']) == ('toluene idealized', 'toluene.xyz', 'xyz', 0, 'angstrom',
                                                               'Parent', [3], 0)
    assert d['symbols'] == list(s.symbols)
    [c] = d['candidates']
    assert c['atoms'] == [6, 7, 8, 9] and c['frame_atom'] == 0 and c['type'] == 'methyl'
    assert c['spec'] == 'C6,H7-H9' and d['combined'] == [0] and d['combined_command'] == '-r C6,H7-H9'
    assert d['units']['F'] == 'MHz' and c['F'] == s.candidates[0].F
    assert d['other_folds'] == [] and d['rejected'] == []
    assert 'warnings' not in d


def test_candidate_fields_rebuild_the_candidate():
    d, s = doc('toluene.xyz')
    c = {k: v for k, v in d['candidates'][0].items() if k != 'spec'}
    c['atoms'] = tuple(c['atoms'])
    c['contains'], c['within'], c['notes'] = (), (), ()
    c['equivalent'] = tuple((e['candidate'], e['operation']) for e in c['equivalent'])
    assert RotorCandidate(**c) == s.candidates[0]


def test_one_based_changes_only_the_spec_text():
    d0, _ = doc('toluene.xyz')
    d1, _ = doc('toluene.xyz', one_based=True)
    assert d1['metadata']['spec_base'] == 1
    assert d1['candidates'][0]['spec'] == 'C7,H8-H10' and d1['combined_command'] == '-r C7,H8-H10'
    assert d1['candidates'][0]['atoms'] == d0['candidates'][0]['atoms'] == [6, 7, 8, 9]
    assert d1['combined'] == d0['combined']


def test_folds_and_other_folds():
    d, _ = doc('sf5-benzene.xyz')
    assert d['candidates'] == [] and [c['type'] for c in d['other_folds']] == ['pentafluorosulfanyl']
    d, _ = doc('sf5-benzene.xyz', folds=None)
    assert d['metadata']['folds'] is None and [c['atoms'] for c in d['candidates']] == [[6, 7, 8, 9, 10, 11]]


def test_equivalent_and_rejected_entries():
    d, _ = doc('tert-butylbenzene.xyz')
    assert all(isinstance(e['candidate'], int) and isinstance(e['operation'], str)
               for c in d['candidates'] for e in c['equivalent'])
    assert any(c['equivalent'] for c in d['candidates'])
    d, s = doc('aniline.xyz', folds=None)
    assert d['rejected'], 'aniline has an NH2 top'
    r = d['rejected'][0]
    assert set(r) == {'atoms', 'reason', 'spec'} and r['reason'] == s.rejected[0][1]


def test_isotopologue_and_molecule_name():
    d, _ = doc('toluene.xyz', isotopes={7: 2}, molname='tol')
    assert d['metadata']['isotopologue'] == 'H7-2' and d['metadata']['molecule'] == 'tol'


def test_warnings_are_written_only_when_given():
    d, _ = doc('toluene.xyz', warnings=['a', 'b'])
    assert d['warnings'] == ['a', 'b'] and list(d)[-1] == 'warnings'


def test_without_a_geometry_the_input_fields_are_absent():
    s = find_rotors(read_geometry(ROT / 'toluene.xyz'))
    d = json.loads(search_to_json(s))
    assert 'input_file' not in d['metadata'] and d['candidates'][0]['atoms'] == [6, 7, 8, 9]


def test_text_is_strict_json_with_one_trailing_newline():
    g = read_geometry(ROT / 'ethanol.xyz')
    text = search_to_json(find_rotors(g, None), g)
    assert text.endswith('}\n') and not text.endswith('\n\n')
    json.loads(text, parse_constant=lambda c: pytest.fail(c))


def test_exported_and_from_json_still_rejects_the_schema():
    assert rotmoments.search_to_json is search_to_json
    g = read_geometry(ROT / 'toluene.xyz')
    with pytest.raises(ValueError, match='unsupported schema'):
        rotmoments.from_json(search_to_json(find_rotors(g), g))
