"""The --belgi, --belgi-out, --belgi-variant, --belgi-rotor and --belgi-c1-frame command-line options."""
import pytest

import rotmoments as rm
from rotmoments.cli import main
from test_fitinput_belgi import ACET, DMSE, TAPE5, TAPE5_ROTOR, acet, calc


@pytest.fixture
def acet_copy(tmp_path):
    p = tmp_path / 'acetaldehyde.xyz'
    p.write_text(ACET.read_text())
    return p


def cli(*args):
    main([*args])


def test_cli_default_writes_nothing(acet_copy, tmp_path):
    cli(str(acet_copy), '-r', '1,4,5,6', '-s', '-q')
    assert not list(tmp_path.glob('*belgi*'))


def test_cli_belgi_default_path(acet_copy, tmp_path, capsys):
    cli(str(acet_copy), '-r', '1,4,5,6', '-s', '-d', '--belgi')
    out = tmp_path / 'acetaldehyde-belgi.txt'
    assert out.read_text() == rm.belgi_block(acet())
    assert capsys.readouterr().out.endswith(f'Files written:\n  {out}\n')


def test_cli_explicit_path_stdout_and_options(acet_copy, tmp_path, capsys):
    out = tmp_path / 'sub.txt'
    cli(str(acet_copy), '-r', '1,4,5,6', '-s', '-d', '-q', '--belgi-out', str(out), '--belgi-variant', 'c1')
    assert out.read_text() == rm.belgi_block(acet(), 'c1')
    cli(str(acet_copy), '-r', '1,4,5,6', '-s', '-d', '-q', '--belgi-out', '-')
    assert capsys.readouterr().out == rm.belgi_block(acet())
    tape = tmp_path / 'tape5.xyz'
    tape.write_text(TAPE5.read_text())
    cli(str(tape), '-r', '0,1,2,3', '-s', '-d', '-q', '--belgi-out', '-', '--belgi-c1-frame', 'reduced')
    assert capsys.readouterr().out == rm.belgi_block(calc(TAPE5, TAPE5_ROTOR), c1_frame='reduced')


def test_cli_belgi_and_xiam_together(acet_copy, tmp_path):
    cli(str(acet_copy), '-r', '1,4,5,6', '-s', '-d', '-q', '--belgi', '--xiam')
    assert (tmp_path / 'acetaldehyde-belgi.txt').read_text() == rm.belgi_block(acet())
    assert (tmp_path / 'acetaldehyde-xiam.txt').read_text() == rm.xiam_block(acet())


def test_cli_needs_a_rotor(acet_copy, tmp_path, capsys):
    before = sorted(p.name for p in tmp_path.iterdir())
    with pytest.raises(SystemExit) as e:
        cli(str(acet_copy), '-s', '-d', '--belgi')
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert '--belgi needs a rotor' in err and 'Traceback' not in err
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_cli_belgi_rotor(tmp_path, capsys):
    dm = tmp_path / 'dmse_rs.xyz'
    dm.write_text(DMSE.read_text())
    two = ('-r', '1,2,3,4', '-r', '5,6,7,8', '-s', '-d', '-q')
    with pytest.raises(SystemExit) as e:
        cli(str(dm), *two, '--belgi-out', '-')
    assert e.value.code == 2
    assert '--belgi-rotor is required with two or more -r' in capsys.readouterr().err
    for bad in ('0', '3'):
        with pytest.raises(SystemExit) as e:
            cli(str(dm), *two, '--belgi-out', '-', '--belgi-rotor', bad)
        assert e.value.code == 2
        assert '--belgi-rotor must be a rotor from 1 to 2' in capsys.readouterr().err
    cli(str(dm), *two, '--belgi-out', '-', '--belgi-rotor', '2')
    both = rm.compute(str(DMSE), rotor_atoms=[[1, 2, 3, 4], [5, 6, 7, 8]])
    assert capsys.readouterr().out == rm.belgi_block(both, rotor=2)
    assert not list(tmp_path.glob('*belgi*'))


def test_cli_batch(acet_copy, tmp_path, capsys):
    cli(str(acet_copy), '-r', '1,4,5,6', '-a', 'H,C', '-q', '--belgi')
    text = (tmp_path / 'acetaldehyde-all-belgi.txt').read_text()
    blocks = text.split('\n\n')
    labels = [b.split('\n')[0].rsplit(', ', 1)[1] for b in blocks]
    assert labels[0] == 'Parent' and 'C1-13' in labels
    assert [l for l, b in zip(labels, blocks) if 'warning: rho model angle' in b] == ['C1-13', 'H4-2', 'H5-2', 'H6-2']
    assert not list(tmp_path.glob('*1-belgi.txt'))
    capsys.readouterr()
    cli(str(acet_copy), '-r', '1,4,5,6', '-a', 'C', '-q', '--belgi-out', '-')
    assert capsys.readouterr().out.count(' parameter block: ') == 3


def test_cli_batch_folder_and_names(acet_copy, tmp_path):
    folder = tmp_path / 'calcs'
    custom = tmp_path / 'tab.csv'
    cli(str(acet_copy), '-r', '1,4,5,6', '-a', 'C', '-q', '-s', '-bf', str(folder), '-bo', str(custom),
        '--belgi', '--belgi-variant', 'c1')
    allb = (tmp_path / 'tab-belgi.txt').read_text()
    assert allb.count('BELGI-C1 parameter block') == 3
    per = [(folder / f'acetaldehyde{n}-belgi.txt').read_text() for n in (1, 2, 3)]
    assert '\n'.join(per) == allb
