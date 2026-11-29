"""--json: one JSON document on stdout and nothing else."""
import json
import shutil
import subprocess
import sys

import pytest

from conftest import DATA, ROOT
from rotmoments import compute, find_rotors, from_json, read_geometry, search_to_json, to_record
from rotmoments.cli import main

XYZ = DATA / 'acetaldehyde.xyz'
ROT = DATA / 'rotors'
ROTOR = ['-r', '1,4,5,6']
MATPLOTLIB = pytest.importorskip('matplotlib')


@pytest.fixture
def ac(tmp_path, monkeypatch):
    shutil.copy(XYZ, tmp_path / 'ac.xyz')
    monkeypatch.chdir(tmp_path)
    return tmp_path


def run(capsys, *args):
    main(list(args))
    return capsys.readouterr()


def fails(capsys, *args):
    with pytest.raises(SystemExit) as e:
        main(list(args))
    assert e.value.code == 2
    cap = capsys.readouterr()
    assert cap.out == '' and 'Traceback' not in cap.err
    return cap.err


def cli(tmp_path, *args):
    return subprocess.run([sys.executable, str(ROOT / 'moments.py'), *args], cwd=tmp_path,
                          capture_output=True, text=True)


def test_single_stdout_equals_the_json_file_byte_for_byte(ac, capsys):
    out = run(capsys, 'ac.xyz', *ROTOR, '--json', '-f', 'json', '-o', 'x.csv').out
    assert out == (ac / 'x.json').read_text()
    assert from_json(out) == to_record(compute(ac / 'ac.xyz', rotor_atoms=[1, 4, 5, 6]))
    assert json.loads(out)['schema'] == 'rotmoments-result/2'


def test_nothing_else_on_stdout(ac, capsys):
    out = run(capsys, 'ac.xyz', *ROTOR, '--json').out
    json.loads(out)
    assert out.endswith('}\n') and not out.endswith('\n\n')
    assert 'rotmoments ' not in out.splitlines()[0] and 'Files written' not in out


@pytest.mark.parametrize('extra', [[], ['-a', 'H'], ['-t', '0.01']])
def test_no_files_by_default(ac, capsys, extra):
    run(capsys, 'ac.xyz', *ROTOR, '--json', *extra)
    assert sorted(p.name for p in ac.iterdir()) == ['ac.xyz']


def test_matplotlib_is_not_imported():
    code = ("import sys; from rotmoments.cli import main; "
            f"main([{str(XYZ)!r}, '-r', '1,4,5,6', '--json']); "
            "sys.stderr.write(str('matplotlib' in sys.modules))")
    proc = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env={'PYTHONPATH': str(ROOT / 'src'), 'PATH': ''})
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == 'False'
    json.loads(proc.stdout)


def test_named_outputs_turn_files_back_on(ac, capsys):
    run(capsys, 'ac.xyz', *ROTOR, '--json', '-f', 'csv')
    assert sorted(p.name for p in ac.iterdir()) == ['ac-moments.csv', 'ac.xyz']
    run(capsys, 'ac.xyz', *ROTOR, '--json', '-o', 'y.csv')
    assert {'y.csv', 'y.json'} <= {p.name for p in ac.iterdir()}
    for p in ac.glob('y.*'):
        p.unlink()
    run(capsys, 'ac.xyz', *ROTOR, '--json', '-o', 'y.csv', '-d')
    assert not list(ac.glob('y.*'))


def test_plot_options_turn_plots_back_on(ac, capsys):
    run(capsys, 'ac.xyz', *ROTOR, '--json', '-p', 'pic')
    assert (ac / 'pic-planes.png').exists() and not list(ac.glob('*.csv'))
    run(capsys, 'ac.xyz', *ROTOR, '--json', '--plot-preset', 'single')
    assert (ac / 'ac-planes.png').exists()
    (ac / 'ac-planes.png').unlink()


def test_s_and_q_are_accepted_and_change_nothing(ac, capsys):
    base = run(capsys, 'ac.xyz', *ROTOR, '--json').out
    assert run(capsys, 'ac.xyz', *ROTOR, '--json', '-s').out == base
    assert run(capsys, 'ac.xyz', *ROTOR, '--json', '-q').out == base


def test_multi_rotor_document(tmp_path, monkeypatch, capsys):
    xyz = tmp_path / 'tbu.xyz'
    shutil.copy(ROT / 'tert-butylbenzene.xyz', xyz)
    monkeypatch.chdir(tmp_path)
    args = ['tbu.xyz', '-r', '7,10,11,12', '-r', '8,13,14,15']
    out = run(capsys, *args, '--json', '-f', 'json', '-o', 'z.csv').out
    d = json.loads(out)
    assert 'coupling.F.1.2' in d['parameters'] and len(d['metadata']['rotors']) == 2
    assert out == (tmp_path / 'z.json').read_text()


def test_batch_document_equals_the_batch_file(ac, capsys):
    out = run(capsys, 'ac.xyz', *ROTOR, '-a', 'H,C', '--json', '-bo', 'z.csv').out
    assert json.loads(out)['schema'] == 'rotmoments-batch/2'
    assert out == (ac / 'z.json').read_text()
    assert [r.metadata['isotopologue'] for r in from_json(out)] == \
        ['Parent', 'C0-13', 'C1-13', 'H3-2', 'H4-2', 'H5-2', 'H6-2']
    assert sorted(p.name for p in ac.iterdir()) == ['ac.xyz', 'z.csv', 'z.json']


@pytest.mark.parametrize('mode', [['-t', '0.01'], ['-m', '1-13,0-13'], ['-e', '0-13;1-13'], ['-c', '0-13,1-13']])
def test_batch_modes_give_one_document(ac, capsys, mode):
    d = json.loads(run(capsys, 'ac.xyz', '--json', *mode).out)
    assert d['schema'] == 'rotmoments-batch/2' and len(d['isotopologues']) >= 3


def test_batch_with_bf_writes_only_the_per_calculation_files(ac, capsys):
    run(capsys, 'ac.xyz', *ROTOR, '-a', 'H', '--json', '-bf', 'out', '-s')
    assert sorted(p.name for p in (ac / 'out').iterdir()) == [f'ac{n}.{e}' for n in range(1, 6) for e in ('csv', 'json')]
    assert not list(ac.glob('*.csv'))


def test_batch_with_bf_writes_the_per_calculation_fit_blocks(ac, capsys):
    d = json.loads(run(capsys, 'ac.xyz', *ROTOR, '-a', 'H', '--json', '--xiam', '-bf', 'out', '-s').out)
    for n, label in enumerate(['Parent', 'H3-2', 'H4-2', 'H5-2', 'H6-2'], 1):
        assert (ac / 'out' / f'ac{n}-xiam.txt').read_text() == d['fit_blocks']['xiam'][label]
    assert not list(ac.glob('ac-*-xiam.txt')) and not (ac / 'ac-all-xiam.txt').exists()


def test_find_rotors_document(capsys):
    out = run(capsys, str(ROT / 'toluene.xyz'), '--find-rotors', '--json').out
    d = json.loads(out)
    assert d['schema'] == 'rotmoments-rotor-search/1'
    assert d['candidates'][0]['atoms'] == [6, 7, 8, 9] and d['combined_command'] == '-r C6,H7-H9'
    g = read_geometry(ROT / 'toluene.xyz')
    assert out == search_to_json(find_rotors(g), g)


def test_find_rotors_one_based_and_folds_and_quiet(capsys):
    d = json.loads(run(capsys, str(ROT / 'toluene.xyz'), '--find-rotors', '--json', '--one-based').out)
    assert d['metadata']['spec_base'] == 1 and d['candidates'][0]['atoms'] == [6, 7, 8, 9]
    assert d['combined_command'] == '-r C7,H8-H10'
    d = json.loads(run(capsys, str(ROT / 'sf5-benzene.xyz'), '--find-rotors', '--rotor-folds', 'all', '--json').out)
    assert d['candidates'] and not d['other_folds']
    q = run(capsys, str(ROT / 'toluene.xyz'), '--find-rotors', '--json', '-q').out
    assert json.loads(q)['combined_command'] == '-r C6,H7-H9'


def test_find_rotors_json_still_refuses_what_it_refused(capsys):
    assert '--find-rotors only lists candidates' in fails(capsys, str(ROT / 'toluene.xyz'), '--find-rotors', '--json', '-o', 'x.csv')


def multiframe(tmp_path):
    text = XYZ.read_text().splitlines()
    frame = text[:int(text[0]) + 2]
    path = tmp_path / 'traj.xyz'
    path.write_text('\n'.join(frame + frame) + '\n')
    return path


def test_warnings_go_to_stderr_and_into_the_document(tmp_path, capsys):
    path = multiframe(tmp_path)
    cap = run(capsys, str(path), *ROTOR, '--json')
    warned = [l.removeprefix('warning: ') for l in cap.err.splitlines() if l.startswith('warning: ')]
    assert len(warned) == 1
    d = json.loads(cap.out)
    assert d['warnings'] == warned
    assert from_json(cap.out).warnings == warned


def test_isotope_warning_once_on_stderr(tmp_path, monkeypatch, capsys):
    shutil.copy(XYZ, tmp_path / 'ac.xyz')
    monkeypatch.chdir(tmp_path)
    cap = run(capsys, 'ac.xyz', '--json', '-i', '3-6')
    assert cap.err.count('no natural abundance') == 1
    assert any('no natural abundance' in w for w in json.loads(cap.out)['warnings'])


def test_rotor_symmetry_warning(capsys):
    cap = run(capsys, str(ROT / 'toluene-h-off20.xyz'), '-r', '11,12,13,14', '--json')
    assert 'deviates' in cap.err
    assert any('deviates' in w for w in json.loads(cap.out)['warnings'])
    assert 'warnings' not in json.loads(run(capsys, str(ROT / 'toluene.xyz'), '-r', '6,7,8,9', '--json').out)


def test_find_rotors_document_lists_warnings(tmp_path, capsys):
    cap = run(capsys, str(multiframe(tmp_path)), '--find-rotors', '--json')
    assert len(json.loads(cap.out)['warnings']) == 1


@pytest.mark.parametrize('args', [['missing.xyz'], ['ac.xyz', '-r', '99,98'], ['ac.xyz', '-i', '0-99'],
                                  ['ac.xyz', '-r', '0,1,2,3'], ['ac.xyz', '-r', '1,4,5,6', '-a', 'H', '-r', '0,2']])
def test_errors_exit_2_with_empty_stdout(ac, args):
    proc = cli(ac, *args, '--json')
    assert proc.returncode == 2 and proc.stdout == '' and 'Traceback' not in proc.stderr and 'error:' in proc.stderr


def test_error_in_a_later_isotopologue_leaves_stdout_empty(ac, capsys):
    fails(capsys, 'ac.xyz', *ROTOR, '-m', '1-13,3-99', '--json')


@pytest.mark.parametrize('flag', ['--xiam-out', '--belgi-out', '--erham-out'])
def test_fit_block_stdout_conflicts_with_json(ac, capsys, flag):
    assert f'{flag} - would print there too' in fails(capsys, 'ac.xyz', *ROTOR, '--json', flag, '-')


@pytest.mark.parametrize('flag', ['-o', '-bo'])
def test_dash_is_not_a_data_file_name(ac, capsys, flag):
    assert 'use --json' in fails(capsys, 'ac.xyz', *ROTOR, flag, '-')
    assert not (ac / '-').exists()


def test_fit_blocks_are_embedded_and_files_need_an_out_path(ac, capsys):
    out = run(capsys, 'ac.xyz', *ROTOR, '--json', '--xiam', '--erham').out
    d = json.loads(out)
    assert set(d['fit_blocks']) == {'xiam', 'erham'}
    assert sorted(p.name for p in ac.iterdir()) == ['ac.xyz']
    out = run(capsys, 'ac.xyz', *ROTOR, '--json', '--belgi-out', 'b.txt').out
    d = json.loads(out)
    assert list(d['fit_blocks']) == ['belgi'] and d['fit_blocks']['belgi'] == (ac / 'b.txt').read_text()


def test_fit_block_text_is_the_file_text_and_the_rest_is_the_json_file(ac, capsys):
    run(capsys, 'ac.xyz', *ROTOR, '-s', '-q', '--xiam', '-f', 'json')
    out = run(capsys, 'ac.xyz', *ROTOR, '--json', '--xiam').out
    d = json.loads(out)
    assert d.pop('fit_blocks')['xiam'] == (ac / 'ac-xiam.txt').read_text()
    assert json.dumps(d, indent=2) + '\n' == (ac / 'ac-moments.json').read_text()


def test_batch_fit_blocks_are_per_isotopologue_and_match_the_bf_files(ac, capsys):
    run(capsys, 'ac.xyz', *ROTOR, '-a', 'H', '-s', '-q', '--xiam', '--erham', '-bf', 'out')
    d = json.loads(run(capsys, 'ac.xyz', *ROTOR, '-a', 'H', '--json', '--xiam', '--erham').out)
    labels = ['Parent', 'H3-2', 'H4-2', 'H5-2', 'H6-2']
    for name in ('xiam', 'erham'):
        assert list(d['fit_blocks'][name]) == labels
        for n, label in enumerate(labels, 1):
            assert d['fit_blocks'][name][label] == (ac / 'out' / f'ac{n}-{name}.txt').read_text()


def test_fit_blocks_do_not_enter_the_json_file(ac, capsys):
    run(capsys, 'ac.xyz', *ROTOR, '--json', '--xiam', '-f', 'json')
    assert 'fit_blocks' not in (ac / 'ac-moments.json').read_text()


def test_fit_block_error_still_exits_2(ac, capsys):
    fails(capsys, 'ac.xyz', '--json', '--belgi')


def test_without_json_nothing_changes(ac, capsys):
    out = run(capsys, 'ac.xyz', *ROTOR).out
    assert out.startswith('rotmoments ') and 'Files written' in out
    assert {'ac-moments.csv', 'ac-moments.json', 'ac-planes.png'} <= {p.name for p in ac.iterdir()}
