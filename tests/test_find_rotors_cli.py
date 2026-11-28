"""--find-rotors on the command line."""
import os

import pytest

import rotmoments.detect as detect
from rotmoments.cli import main

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'tests', 'data', 'rotors')


def rot(name):
    return os.path.join(DATA, name)


def run(capsys, *args):
    main(list(args))
    return capsys.readouterr()


def test_cli_lists_candidates_with_header(capsys):
    out = run(capsys, rot('toluene.xyz'), '--find-rotors').out
    assert out.startswith('rotmoments ')
    assert 'rotor candidates: toluene.xyz (3-fold tops; atoms numbered from 0)' in out
    assert 'C6,H7-H9' in out and 'principal' in out
    assert 'other tops (not 3-fold): none' in out
    assert out.rstrip().splitlines()[-1] == 'combined: -r C6,H7-H9'


def test_cli_hidden_fold_note_and_explicit_folds(capsys):
    out = run(capsys, rot('sf5-benzene.xyz'), '--find-rotors').out
    assert 'other tops (not 3-fold): SF5 on C0 (4-fold); use --rotor-folds 4 or all' in out
    assert 'combined' not in out
    out = run(capsys, rot('sf5-benzene.xyz'), '--find-rotors', '--rotor-folds=4').out
    assert 'S6,F7-F11' in out and 'combined: -r S6,F7-F11' in out
    out = run(capsys, rot('sf5-benzene.xyz'), '--find-rotors', '--rotor-folds', 'all').out
    assert 'all tops' in out and 'S6,F7-F11' in out


def test_cli_quiet_prints_only_the_combined_command(capsys):
    out = run(capsys, rot('tert-butylbenzene.xyz'), '--find-rotors', '-q').out
    assert out == '-r C7,H10-H12 -r C8,H13-H15 -r C9,H16-H18\n'
    assert run(capsys, rot('sf5-benzene.xyz'), '--find-rotors', '-q').out == ''


def test_cli_one_based_and_isotopes(capsys):
    out = run(capsys, rot('toluene-ch2d.xyz'), '--find-rotors', '--one-based').out
    assert 'atoms numbered from 1' in out and 'C7,H8-H10' in out and 'isotopes: H7-2' in out
    out = run(capsys, rot('toluene.xyz'), '--find-rotors', '-i', 'H7-2').out
    assert 'isotopes: H7-2' in out and '4.244' in out


def test_cli_writes_nothing(capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    import shutil
    shutil.copy(rot('toluene.xyz'), tmp_path / 'toluene.xyz')
    run(capsys, 'toluene.xyz', '--find-rotors')
    assert sorted(os.listdir(tmp_path)) == ['toluene.xyz']


@pytest.mark.parametrize('extra', [['-r', '6,7,8,9'], ['-ra', 'bond'], ['--xiam'], ['--belgi-out', '-'],
                                   ['--erham'], ['-o', 'x.csv'], ['-p', 'x'], ['-bo', 'x.csv'], ['-bf', 'x'],
                                   ['-a', 'C'], ['-m', '0-13'], ['-e', '0-13'], ['-c', '0-13'], ['-t', '1e-3']])
def test_cli_refuses_conflicting_options(capsys, extra):
    with pytest.raises(SystemExit) as e:
        main([rot('toluene.xyz'), '--find-rotors', *extra])
    assert e.value.code == 2
    assert 'cannot be combined' in capsys.readouterr().err


def test_cli_file_name_may_follow_the_flag(capsys):
    out = run(capsys, '--find-rotors', rot('toluene.xyz')).out
    assert 'C6,H7-H9' in out


@pytest.mark.parametrize('extra', [['-s'], ['-d'], ['-f', 'csv'], ['--format=json'], ['-3d'], ['--dpi', '100'],
                                   ['--plot-format', 'png'], ['--plot-layout', 'grid'], ['--transparent'],
                                   ['--oblique'], ['--plot-labels', 'none']])
def test_cli_refuses_output_options_with_find_rotors(capsys, tmp_path, monkeypatch, extra):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as e:
        main([rot('toluene.xyz'), '--find-rotors', *extra])
    assert e.value.code == 2
    assert 'cannot be combined' in capsys.readouterr().err
    assert os.listdir(tmp_path) == []


@pytest.mark.parametrize('folds,expected', [('1', ['OH']), ('2,3', ['NO2', 'CH3']), ('all', ['OH', 'NO2', 'CH3']),
                                             ('4', [])])
def test_cli_rotor_folds_selects_tops(capsys, folds, expected):
    path = os.path.join(ROOT, 'tests', 'golden', '4mnp', '4mnp1_mp2.xyz')
    out = run(capsys, path, '--find-rotors', '--rotor-folds', folds).out
    rows = [l.split() for l in out.splitlines() if l.split() and l.split()[0].isdigit()]
    assert sorted(r[1] for r in rows) == sorted(expected)


def test_cli_rotor_folds_needs_find_rotors(capsys):
    with pytest.raises(SystemExit) as e:
        main([rot('toluene.xyz'), '--rotor-folds', '3'])
    assert e.value.code == 2
    assert '--rotor-folds needs --find-rotors' in capsys.readouterr().err


@pytest.mark.parametrize('bad', ['0', 'x', '3,', ''])
def test_cli_rotor_folds_rejects_bad_values(capsys, bad):
    with pytest.raises(SystemExit) as e:
        main([rot('toluene.xyz'), '--find-rotors', '--rotor-folds', bad])
    assert e.value.code == 2


def test_cli_size_cap_line(capsys, monkeypatch):
    monkeypatch.setattr(detect, 'MAX_TOP_HEAVY', 3)
    out = run(capsys, rot('tert-butylbenzene.xyz'), '--find-rotors').out
    assert 'excluded: C6,C7-C9,H10-H18: top of 4 heavy atoms (more than 3)' in out


def test_cli_lists_every_rejected_candidate(capsys):
    out = run(capsys, rot('p-cyanophenol-model.xyz'), '--find-rotors', '--rotor-folds=all').out
    lines = [l for l in out.splitlines() if l.startswith('excluded:')]
    # the nitrile group, whose reason is cut at its first semicolon
    assert 'excluded: C9,N10: Every rotor atom lies within 0.15 A of the rotor axis (largest offset 0.000 A)' in lines


@pytest.mark.parametrize('name,line', [
    ('styrene.xyz', 'multiple bond'),
    ('acetamide.xyz', 'amide, ester or acid C(=O)-X bond'),
])
def test_cli_rejection_lines_name_the_reason(capsys, name, line):
    out = run(capsys, rot(name), '--find-rotors', '--rotor-folds=all').out
    assert any(l.startswith('excluded: ') and l.endswith(': ' + line) for l in out.splitlines())


def test_cli_rejections_of_unlisted_folds_are_not_shown(capsys):
    # the default lists 3-fold tops only: the amide NH2 (2-fold) is not a would-be candidate
    out = run(capsys, rot('acetamide.xyz'), '--find-rotors').out
    assert 'excluded' not in out
