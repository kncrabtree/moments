"""The printed report: header, input summary and (below) its numbers against the record."""
import platform
import shlex

import numpy as np
import pytest

import moments
from conftest import DATA
from rotmoments.cli import main
from rotmoments.report import CITATION

ACET = DATA / 'acetaldehyde.xyz'


@pytest.fixture
def acet(tmp_path):
    p = tmp_path / 'acetaldehyde.xyz'
    p.write_text(ACET.read_text())
    return p


def cli(capsys, *args):
    main([str(a) for a in args])
    return capsys.readouterr().out


def two_frames(tmp_path):
    lines = ACET.read_text().splitlines()
    frame2 = [lines[0], lines[1]] + [l.replace('H', 'D', 1) if l.startswith('H') else l for l in lines[2:]]
    p = tmp_path / 'two.xyz'
    p.write_text('\n'.join(lines + frame2) + '\n')
    return p


def test_header_single(acet, capsys):
    out = cli(capsys, acet, '-r', '1,4,5,6', '-s', '-d').splitlines()
    assert out[0].startswith('rotmoments ')
    assert out[1] == 'Author:  Kyle N. Crabtree'
    assert out[2] == 'Cite:    https://zenodo.org/badge/latestdoi/674807150' and CITATION in out[2]
    assert out[3] == f'Python {platform.python_version()}, numpy {np.__version__}'
    assert out[4] == f'Command: {shlex.join(["moments", str(acet), "-r", "1,4,5,6", "-s", "-d"])}'
    assert out[5] == (f'Input:   {acet} (xyz); frame 0 of 1 (numbered from 0); angstrom coordinates; '
                      'molecule acetaldehyde; isotopologue Parent; natural abundance 0.975887')
    assert out[6] == '' and out[7] == 'Initial coordinates'


def test_header_command_quotes_arguments(tmp_path, capsys):
    p = tmp_path / 'my file.xyz'
    p.write_text(ACET.read_text())
    out = cli(capsys, p, '-s', '-d', '-n', 'two words')
    assert f'Command: moments {shlex.quote(str(p))} -s -d -n \'two words\'' in out
    assert 'molecule two words;' in out


def test_header_isotopologue(acet, capsys):
    out = cli(capsys, acet, '-r', '1,4,5,6', '-s', '-d', '-i', '3-2')
    line = next(l for l in out.splitlines() if l.startswith('Input:'))
    assert 'isotopologue H3-2' in line and 'natural abundance 0.000112' in line


def test_header_frame_numbering(tmp_path, capsys):
    p = two_frames(tmp_path)
    zero = next(l for l in cli(capsys, p, '-s', '-d', '--frame', '1').splitlines() if l.startswith('Input:'))
    assert 'frame 1 of 2 (numbered from 0)' in zero and 'isotopologue H3-2,H4-2,H5-2,H6-2;' in zero
    one = next(l for l in cli(capsys, p, '-s', '-d', '--one-based', '--frame', '2').splitlines()
               if l.startswith('Input:'))
    assert 'frame 2 of 2;' in one and 'numbered from 0' not in one


def test_header_batch_once(acet, capsys):
    out = cli(capsys, acet, '-r', '1,4,5,6', '-s', '-d', '-a', 'H').splitlines()
    assert sum(l.startswith('rotmoments ') for l in out) == 1
    assert sum(l.startswith('Input:') for l in out) == 1
    assert out[4].startswith('Command: moments ') and ' -a H' in out[4]
    assert out[5].endswith('molecule acetaldehyde; 5 isotopologues')
    assert out[7] == '1:  Parent'


def test_quiet_prints_no_header(acet, capsys):
    assert cli(capsys, acet, '-r', '1,4,5,6', '-s', '-d', '-q') == ''
    assert cli(capsys, acet, '-r', '1,4,5,6', '-s', '-d', '-q', '-a', 'H') == ''


def test_moments_calc_header_has_no_command(acet, capsys):
    moments.moments_calc(str(acet), rotor_atoms=[1, 4, 5, 6], noplots=True, nooutfile=True)
    out = capsys.readouterr().out
    assert out.startswith('rotmoments ') and 'Command:' not in out and 'Input:   ' in out
