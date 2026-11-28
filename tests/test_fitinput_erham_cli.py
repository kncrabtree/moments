"""The --erham, --erham-out, --erham-tops, --erham-iscd and --erham-n command-line options."""
import pytest

import rotmoments as rm
from rotmoments.cli import main
from test_fitinput_erham import ACET, DMA, DMSE, MA, PHENOL, TAPE5, acet, calc, dma, dmse, ma


def cli(*args):
    main([*args])


def copy(src, tmp_path, name=None):
    p = tmp_path / (name or src.name)
    p.write_text(src.read_text())
    return p


@pytest.fixture
def acet_copy(tmp_path):
    return copy(ACET, tmp_path)


def fails(capsys, tmp_path, *args):
    """Run main expecting a parser error; return stderr, checking that nothing was written."""
    before = sorted(p.name for p in tmp_path.iterdir())
    with pytest.raises(SystemExit) as e:
        cli(*args)
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert 'Traceback' not in err
    assert sorted(p.name for p in tmp_path.iterdir()) == before
    return err


def test_cli_default_writes_nothing(acet_copy, tmp_path):
    cli(str(acet_copy), '-r', '1,4,5,6', '-s', '-q')
    assert not list(tmp_path.glob('*erham*'))


def test_cli_erham_default_path(acet_copy, tmp_path, capsys):
    cli(str(acet_copy), '-r', '1,4,5,6', '-s', '-d', '--erham')
    out = tmp_path / 'acetaldehyde-erham.txt'
    assert out.read_text() == rm.erham_block(acet())
    assert capsys.readouterr().out.endswith(f'Files written:\n  {out}\n')


def test_cli_explicit_path_stdout_and_options(acet_copy, tmp_path, capsys):
    out = tmp_path / 'sub.txt'
    cli(str(acet_copy), '-r', '1,4,5,6', '-s', '-d', '-q', '--erham-out', str(out), '--erham-iscd', '1', '--erham-n', '6')
    assert out.read_text() == rm.erham_block(acet(), iscd=1, periodicity=6)
    cli(str(acet_copy), '-r', '1,4,5,6', '-s', '-d', '-q', '--erham-out', '-')
    assert capsys.readouterr().out == rm.erham_block(acet())
    #negative values, as a separate word and joined
    for words in (['--erham-iscd', '-1'], ['--erham-iscd=-1']):
        cli(str(acet_copy), '-r', '1,4,5,6', '-s', '-d', '-q', '--erham-out', '-', *words)
        assert capsys.readouterr().out == rm.erham_block(acet(), iscd=-1)
    tape = copy(TAPE5, tmp_path)
    cli(str(tape), '-r', '0,1,2,3', '-s', '-d', '-q', '--erham-out', '-', '--erham-iscd', '-1')
    assert capsys.readouterr().out == rm.erham_block(calc(TAPE5, [0, 1, 2, 3]), iscd=-1)


def test_cli_erham_with_the_other_blocks(acet_copy, tmp_path):
    cli(str(acet_copy), '-r', '1,4,5,6', '-s', '-d', '-q', '--erham', '--belgi', '--xiam')
    assert (tmp_path / 'acetaldehyde-erham.txt').read_text() == rm.erham_block(acet())
    assert (tmp_path / 'acetaldehyde-belgi.txt').read_text() == rm.belgi_block(acet())
    assert (tmp_path / 'acetaldehyde-xiam.txt').read_text() == rm.xiam_block(acet())


def test_cli_two_tops(tmp_path, capsys):
    path = copy(DMSE, tmp_path)
    two = ('-r', '1,2,3,4', '-r', '5,6,7,8', '-s', '-d', '-q')
    cli(str(path), *two, '--erham-out', '-')
    assert capsys.readouterr().out == rm.erham_block(dmse())
    cli(str(path), *two, '--erham-out', '-', '--erham-tops', '2,1')
    assert capsys.readouterr().out == rm.erham_block(dmse(), tops=(2, 1))
    cli(str(path), *two, '--erham-out', '-', '--erham-tops', '2')
    assert capsys.readouterr().out == rm.erham_block(dmse(), tops=(2,))
    cli(str(path), *two, '--erham-out', '-', '--erham-iscd', '-1')
    assert capsys.readouterr().out == rm.erham_block(dmse(), iscd=-1)
    assert not list(tmp_path.glob('*erham*'))


def test_cli_three_rotors(tmp_path, capsys):
    path = copy(DMA, tmp_path)
    three = ('-r', '6,10,11,12', '-r', '7,13,14,15', '-r', '9,16,17,18', '-s', '-d', '-q')
    err = fails(capsys, tmp_path, str(path), *three, '--erham-out', '-')
    assert '--erham-tops is required with more than two -r (N = 3)' in err
    cli(str(path), *three, '--erham-out', '-', '--erham-tops', '3,1')
    assert capsys.readouterr().out == rm.erham_block(dma(), tops=(3, 1))


def test_cli_errors(acet_copy, tmp_path, capsys):
    err = fails(capsys, tmp_path, str(acet_copy), '-s', '-d', '--erham')
    assert '--erham needs a rotor' in err
    for bad in ('0', '2', '1,1', '1,2,3', 'a'):
        fails(capsys, tmp_path, str(acet_copy), '-r', '1,4,5,6', '-s', '-d', '--erham', '--erham-tops', bad)
    err = fails(capsys, tmp_path, str(acet_copy), '-r', '1,4,5,6', '-s', '-d', '--erham', '--erham-tops', '2')
    assert '--erham-tops must name different rotors from 1 to 1' in err
    err = fails(capsys, tmp_path, str(acet_copy), '-r', '1,4,5,6', '-s', '-d', '--erham', '--erham-iscd', '0')
    assert 'expected auto or one of' in err
    err = fails(capsys, tmp_path, str(acet_copy), '-r', '1,4,5,6', '-s', '-d', '--erham', '--erham-n', '0')
    assert '--erham-n must be a positive integer' in err
    err = fails(capsys, tmp_path, str(acet_copy), '-r', '1,4,5,6', '-s', '-d', '--erham', '--erham-iscd', '2')
    assert 'iscd 2 needs two tops' in err


def test_cli_non_methyl_top_needs_n(tmp_path, capsys):
    path = copy(PHENOL, tmp_path)
    err = fails(capsys, tmp_path, str(path), '-r', '6,12', '-s', '-d', '--erham')
    assert 'not a methyl-type top: give periodicity' in err
    cli(str(path), '-r', '6,12', '-s', '-d', '-q', '--erham-out', '-', '--erham-n', '2')
    assert capsys.readouterr().out == rm.erham_block(calc(PHENOL, [6, 12]), periodicity=2)


def test_cli_batch(acet_copy, tmp_path, capsys):
    cli(str(acet_copy), '-r', '1,4,5,6', '-a', 'H,C', '-q', '--erham')
    text = (tmp_path / 'acetaldehyde-all-erham.txt').read_text()
    blocks = text.split('\n\n')
    labels = [b.split('\n')[0].rsplit(', ', 1)[1] for b in blocks]
    assert labels[0] == 'Parent' and 'C1-13' in labels
    assert not list(tmp_path.glob('*1-erham.txt'))
    capsys.readouterr()
    cli(str(acet_copy), '-r', '1,4,5,6', '-a', 'C', '-q', '--erham-out', '-')
    assert capsys.readouterr().out.count(' ERHAM parameter lines: ') == 3


def test_cli_batch_resolves_iscd_per_isotopologue(tmp_path, capsys):
    path = copy(DMSE, tmp_path)
    cli(str(path), '-r', '1,2,3,4', '-r', '5,6,7,8', '-m', '1-13', '-q', '-s', '--erham-out', '-')
    first, second = capsys.readouterr().out.split('\n\n')
    assert 'ISCD = -2, NC = -1' in first and 'ISCD = -1, NC = -1' in second


@pytest.mark.parametrize('subs', [('-i', '1-13'), ('-m', '1-13'), ('-a', 'C')])
def test_cli_forced_iscd_is_checked_for_every_isotopologue(tmp_path, capsys, subs):
    #the parent is C2v; a 13C on one methyl has no equivalent tops
    path = copy(DMSE, tmp_path)
    err = fails(capsys, tmp_path, str(path), '-r', '1,2,3,4', '-r', '5,6,7,8', *subs, '-s', '--erham-iscd', '-2',
                '--erham-out', '-')
    assert 'iscd -2 needs two symmetry-equivalent tops' in err


def test_cli_batch_folder_and_names(acet_copy, tmp_path):
    folder = tmp_path / 'calcs'
    custom = tmp_path / 'tab.csv'
    cli(str(acet_copy), '-r', '1,4,5,6', '-a', 'C', '-q', '-s', '-bf', str(folder), '-bo', str(custom),
        '--erham', '--erham-iscd', '1')
    allb = (tmp_path / 'tab-erham.txt').read_text()
    assert allb.count('ISCD = 1, NC = -1') == 3
    per = [(folder / f'acetaldehyde{n}-erham.txt').read_text() for n in (1, 2, 3)]
    assert '\n'.join(per) == allb


def test_cli_methyl_acetate_pair(tmp_path, capsys):
    path = copy(MA, tmp_path)
    cli(str(path), '-r', '3,4,5,6', '-r', '7,8,9,10', '-s', '-d', '-q', '--erham-out', '-')
    assert capsys.readouterr().out == rm.erham_block(ma())
