"""The --xiam, --xiam-rep, --xiam-kinetics and --xiam-tops command-line options."""
import subprocess
import sys

import pytest

import rotmoments as rm
from conftest import DATA, ROOT
from rotmoments.cli import main

ACET = DATA / 'acetaldehyde.xyz'


def acet(**kw):
    return rm.compute(str(ACET), rotor_atoms=[1, 4, 5, 6], **kw)


@pytest.fixture
def acet_copy(tmp_path):
    p = tmp_path / 'acetaldehyde.xyz'
    p.write_text(ACET.read_text())
    return p


def cli(*args):
    main([*args])


def test_cli_default_writes_nothing(acet_copy, tmp_path):
    cli(str(acet_copy), '-r', '1,4,5,6', '-s', '-q')
    assert not list(tmp_path.glob('*xiam*'))


def test_cli_xiam_default_path(acet_copy, tmp_path, capsys):
    cli(str(acet_copy), '-r', '1,4,5,6', '-s', '-d', '--xiam')
    out = tmp_path / 'acetaldehyde-xiam.txt'
    assert out.read_text() == rm.xiam_block(acet())
    assert capsys.readouterr().out.endswith(f'Files written:\n  {out}\n')


def test_cli_xiam_explicit_path_stdout_and_rep(acet_copy, tmp_path, capsys):
    out = tmp_path / 'sub.txt'
    cli(str(acet_copy), '-r', '1,4,5,6', '-s', '-d', '-q', '--xiam-out', str(out), '--xiam-rep', 'IIIr')
    assert out.read_text() == rm.xiam_block(acet(), 'IIIr')
    cli(str(acet_copy), '-r', '1,4,5,6', '-s', '-d', '-q', '--xiam-out', '-')
    assert capsys.readouterr().out == rm.xiam_block(acet())
    cli(str(acet_copy), '-r', '1,4,5,6', '-s', '-d', '-q', '--xiam-out', '-', '--xiam-kinetics', 'exact')
    assert capsys.readouterr().out == rm.xiam_block(acet(), kinetics='exact')


def test_cli_rigid_and_linear(acet_copy, tmp_path, capsys):
    cli(str(acet_copy), '-s', '-d', '-q', '--xiam-out', '-')
    assert capsys.readouterr().out == rm.xiam_block(rm.compute(str(ACET)))
    ocs = tmp_path / 'ocs.xyz'
    ocs.write_text((DATA / 'ocs.xyz').read_text())
    for extra in ([], ['-t', '0.01']):
        with pytest.raises(SystemExit) as e:
            cli(str(ocs), '-s', *extra, '--xiam')
        assert e.value.code != 0
        err = capsys.readouterr().err
        assert 'linear' in err and 'Traceback' not in err
        assert sorted(p.name for p in tmp_path.iterdir()) == ['acetaldehyde.xyz', 'ocs.xyz']


def test_cli_flags_do_not_take_the_input_file(acet_copy, tmp_path):
    before = acet_copy.read_text()
    cli('--xiam', str(acet_copy), '-r', '1,4,5,6', '-s', '-d', '-q')
    assert (tmp_path / 'acetaldehyde-xiam.txt').read_text() == rm.xiam_block(acet())
    out = tmp_path / 'x.txt'
    cli('--xiam-out', str(out), str(acet_copy), '-r', '1,4,5,6', '-s', '-d', '-q')
    assert out.read_text() == rm.xiam_block(acet())
    assert acet_copy.read_text() == before


def test_cli_batch(acet_copy, tmp_path, capsys):
    cli(str(acet_copy), '-r', '1,4,5,6', '-a', 'H,C', '-q', '--xiam')
    text = (tmp_path / 'acetaldehyde-all-xiam.txt').read_text()
    blocks = text.split('\n\n')
    labels = [b.split('\n')[0].rsplit(', ', 1)[1] for b in blocks]
    assert labels[0] == 'Parent' and 'C1-13' in labels
    assert [l for l, b in zip(labels, blocks) if 'warning: rho model angle' in b] == ['C1-13', 'H4-2', 'H5-2', 'H6-2']
    assert text.count('\\ representation Ir (') == len(blocks)
    #the per-calculation files exist only with --batch-folder
    assert not list(tmp_path.glob('*1-xiam.txt'))
    capsys.readouterr()
    cli(str(acet_copy), '-r', '1,4,5,6', '-a', 'C', '-q', '--xiam-out', '-')
    out = capsys.readouterr().out
    assert out.count('XIAM parameter block') == 3


def test_cli_batch_folder_and_names(acet_copy, tmp_path):
    folder = tmp_path / 'calcs'
    custom = tmp_path / 'tab.csv'
    cli(str(acet_copy), '-r', '1,4,5,6', '-a', 'C', '-q', '-s', '-bf', str(folder), '-bo', str(custom),
        '--xiam', '--xiam-rep', 'IIr')
    allx = (tmp_path / 'tab-xiam.txt').read_text()
    assert allx.count('\\ representation IIr (') == 3
    per = [(folder / f'acetaldehyde{n}-xiam.txt').read_text() for n in (1, 2, 3)]
    assert '\n'.join(per) == allx


def test_cli_xiam_tops_argument(acet_copy):
    from rotmoments.cli import xiam_tops
    assert xiam_tops('2,3') == (2, 3)
    for bad in ('2', '1,2,3', 'a,b', ''):
        with pytest.raises(SystemExit):
            cli(str(acet_copy), '-r', '1,4,5,6', '-s', '-q', '--xiam-out', '-', '--xiam-tops', bad)


DMSE = ROOT / 'tests' / 'golden' / 'dmse' / 'dmse_rs.xyz'


def run_cli(cwd, *args):
    return subprocess.run([sys.executable, str(ROOT / 'moments.py'), *args], cwd=cwd,
                          capture_output=True, text=True)


@pytest.fixture
def dmse_copy(tmp_path):
    p = tmp_path / 'dmse_rs.xyz'
    p.write_text(DMSE.read_text())
    return p


def test_cli_xiam_tops_out_of_range_is_usage_error(dmse_copy, tmp_path):
    before = sorted(p.name for p in tmp_path.iterdir())
    r = run_cli(tmp_path, dmse_copy.name, '-r', '1,2,3,4', '-r', '5,6,7,8', '-q', '-s', '-d',
                '--xiam-out', '-', '--xiam-tops', '1,3')
    assert r.returncode == 2
    assert '--xiam-tops must name two different rotors from 1 to 2 (N = number of -r options)' in r.stderr
    assert 'Traceback' not in r.stderr
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_cli_xiam_tops_equal_is_usage_error(dmse_copy, tmp_path):
    r = run_cli(tmp_path, dmse_copy.name, '-r', '1,2,3,4', '-r', '5,6,7,8', '-q', '-s', '-d',
                '--xiam-out', '-', '--xiam-tops', '1,1')
    assert r.returncode == 2
    assert '--xiam-tops must name two different rotors from 1 to 2' in r.stderr
    assert 'Traceback' not in r.stderr


def test_cli_xiam_tops_with_one_rotor_is_usage_error(dmse_copy, tmp_path):
    r = run_cli(tmp_path, dmse_copy.name, '-r', '1,2,3,4', '-q', '-s', '-d',
                '--xiam-out', '-', '--xiam-tops', '1,2')
    assert r.returncode == 2
    assert '--xiam-tops must name two different rotors from 1 to 1 (N = number of -r options)' in r.stderr
    assert 'Traceback' not in r.stderr


def test_cli_xiam_tops_two_rotors_accepted(dmse_copy, tmp_path):
    r = run_cli(tmp_path, dmse_copy.name, '-r', '1,2,3,4', '-r', '5,6,7,8', '-q', '-s', '-d',
                '--xiam-out', '-', '--xiam-tops', '2,1')
    assert r.returncode == 0, r.stderr
    assert 'top 1: rotor atoms 5,6,7,8' in r.stdout
