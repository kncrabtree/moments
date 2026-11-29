"""Input plumbing: Geometry or path into compute/moments_calc, frames, units, isotope indices."""
import shutil
import subprocess
import warnings
import sys

import numpy as np
import pytest

from conftest import DATA, ROOT
from rotmoments import GeometryWarning, IsotopeWarning, compute, moments_calc, read_geometry
from rotmoments.tidy import to_record

XYZ = DATA / 'acetaldehyde.xyz'


def values(result):
    return to_record(result).values


def cli(tmp_path, *args):
    cmd = [sys.executable, str(ROOT / 'moments.py'), *args]
    return subprocess.run(cmd, cwd=tmp_path, capture_output=True, text=True)


def test_geometry_equals_path():
    from_path = compute(XYZ, rotor_atoms=[1, 4, 5, 6], isotopes={3: 2})
    from_geom = compute(read_geometry(XYZ), rotor_atoms=[1, 4, 5, 6], isotopes={3: 2})
    assert values(from_path) == values(from_geom)
    assert from_geom.input_file == str(XYZ)
    assert from_geom.name == from_path.name


@pytest.mark.parametrize('idx', [-1, -4, 99])
def test_isotope_index_out_of_range(idx):
    with pytest.raises(ValueError, match='out of range'):
        compute(XYZ, isotopes={idx: 2})


def test_isotope_bad_mass_number():
    with pytest.raises(ValueError, match='no isotope with mass number 99'):
        compute(XYZ, isotopes={3: 99})
    with pytest.raises(ValueError, match='integer'):
        compute(XYZ, isotopes={1.5: 2})


def test_frame_and_format_need_a_path():
    g = read_geometry(XYZ)
    with pytest.raises(ValueError, match='only when reading a file'):
        compute(g, frame=0)
    with pytest.raises(ValueError, match='only when reading a file'):
        compute(g, input_format='xyz')


def multiframe(tmp_path):
    text = XYZ.read_text().splitlines()
    n = int(text[0])
    frame1 = text[:n + 2]
    frame2 = [frame1[0], frame1[1]] + [ln.replace('0.2318720', '0.3318720') for ln in frame1[2:]]
    path = tmp_path / 'traj.xyz'
    path.write_text('\n'.join(frame1 + frame2) + '\n')
    return path


def test_compute_frame_selection(tmp_path):
    path = multiframe(tmp_path)
    first = compute(path, frame=0)
    last = compute(path, frame=-1)
    assert values(first) != values(last)
    with pytest.warns(GeometryWarning, match='2 frames; using the last'):
        default = compute(path)
    assert values(default) == values(last)


def test_bohr_with_geometry():
    g_ang = read_geometry(XYZ)
    with pytest.raises(ValueError, match='angstrom'):
        compute(g_ang, bohr=True)
    g_bohr = read_geometry(XYZ, units='bohr')
    res = compute(g_bohr)
    assert res.input_units == 'bohr'
    assert values(compute(g_bohr, bohr=True)) == values(res)
    assert values(compute(XYZ, bohr=True)) == values(res)


def test_bohr_with_fixed_unit_format(tmp_path):
    p = tmp_path / 'm.xyz'
    p.write_text(XYZ.read_text())
    with pytest.raises(ValueError, match='applies only to xyz'):
        read_geometry(p, input_format='gaussian', units='bohr')
    proc = cli(tmp_path, str(p), '-b', '--input-format', 'orca', '-d', '-s', '-q')
    assert proc.returncode == 2
    assert 'applies only to xyz' in proc.stderr


def test_moments_calc_geometry_names_outputs_from_its_path(tmp_path):
    p = tmp_path / 'mol.xyz'
    p.write_text(XYZ.read_text())
    moments_calc(read_geometry(p), quiet=True, noplots=True)
    assert (tmp_path / 'mol-moments.csv').exists()
    assert (tmp_path / 'mol-moments.json').exists()


def test_cli_frame_and_note(tmp_path):
    path = multiframe(tmp_path)
    proc = cli(tmp_path, str(path), '-d', '-s', '-q')
    assert proc.returncode == 0
    assert 'warning: ' in proc.stderr and '2 frames; using the last' in proc.stderr
    proc = cli(tmp_path, str(path), '--frame', '0', '-s', '-q', '-o', 'f0.csv')
    assert proc.returncode == 0 and proc.stderr == ''
    cli(tmp_path, str(path), '--frame', '-1', '-s', '-q', '-o', 'f1.csv')
    from rotmoments import read_csv
    a, b = read_csv(tmp_path / 'f0.csv'), read_csv(tmp_path / 'f1.csv')
    assert a.values['A'] != b.values['A']
    proc = cli(tmp_path, str(path), '--frame', '5', '-d', '-s', '-q')
    assert proc.returncode == 2 and 'frame 5 requested' in proc.stderr


def test_cli_batch_reads_once_and_uses_frame(tmp_path):
    path = multiframe(tmp_path)
    proc = cli(tmp_path, str(path), '--frame', '0', '-a', 'H', '-q', '-bo', 'all.csv')
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ''
    assert (tmp_path / 'all.csv').exists()


def test_cli_unreadable_input_exits_2(tmp_path):
    p = tmp_path / 'bad.xyz'
    p.write_text('2\nname\nC 0 0\nH 0 0 1\n')
    proc = cli(tmp_path, str(p), '-d', '-s', '-q')
    assert proc.returncode == 2
    assert 'bad.xyz:3' in proc.stderr and 'Traceback' not in proc.stderr


def test_cli_one_based_frame_messages(tmp_path):
    path = multiframe(tmp_path)
    proc = cli(tmp_path, str(path), '--one-based', '-d', '-s', '-q')
    assert proc.returncode == 0 and 'using the last (frame 2)' in proc.stderr
    proc = cli(tmp_path, str(path), '--one-based', '--frame', '5', '-d', '-s', '-q')
    assert proc.returncode == 2 and 'frame 5 requested but the file has 2 frames (1-2)' in proc.stderr


def test_cli_skip_warning_uses_the_chosen_base(tmp_path):
    shutil.copy(DATA / 'ocs.xyz', tmp_path / 'ocs.xyz')
    proc = cli(tmp_path, 'ocs.xyz', '--one-based', '-q', '-s', '-m', '1-12', '-bo', 'all.csv')
    assert 'warning: skipping 1-12: identical to the parent' in proc.stderr


def test_isotope_without_natural_abundance_warns():
    with pytest.warns(IsotopeWarning, match=r'H-6 has no natural abundance \(atom H3\); check the mass number'):
        res = compute(XYZ, isotopes={3: 6})
    base = values(compute(XYZ))
    assert values(res)['A'] != base['A']
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        compute(XYZ, isotopes={3: 2, 0: 13})


def test_cli_isotope_without_natural_abundance_warns_once(tmp_path):
    shutil.copy(XYZ, tmp_path / 'ac.xyz')
    proc = cli(tmp_path, 'ac.xyz', '-i', '3-6', '-d', '-s', '-q')
    assert proc.returncode == 0
    assert proc.stderr.count('warning: H-6 has no natural abundance (atom H3)') == 1
    proc = cli(tmp_path, 'ac.xyz', '-c', '3-6,3-2,0-13', '-q', '-s', '-bo', 'all.csv')
    assert proc.returncode == 0
    assert proc.stderr.count('H-6 has no natural abundance (atom H3)') == 1


@pytest.mark.parametrize('rotor_args', [('-r', '0,1,2,3'), ('-r', '1'), ('-r', '1,4,5,6', '-r', '4,5,6,7'), ('-r', '0,2')])
def test_cli_invalid_rotor_exits_2_without_traceback(tmp_path, rotor_args):
    proc = cli(tmp_path, str(XYZ), *rotor_args, '-s', '-d', '-q')
    assert proc.returncode == 2
    assert proc.stdout == ''
    assert 'Traceback' not in proc.stderr and 'error:' in proc.stderr
    assert '0-based' not in proc.stderr


def test_cli_invalid_rotor_one_based_says_labels_are_0_based(tmp_path):
    proc = cli(tmp_path, str(XYZ), '-r', '1,2,3,4', '--one-based', '-s', '-d', '-q')
    assert proc.returncode == 2 and 'Traceback' not in proc.stderr and '(atom labels are 0-based)' in proc.stderr


def test_cli_invalid_rotor_in_batch_exits_2(tmp_path):
    proc = cli(tmp_path, str(XYZ), '-r', '0,1,2,3', '-a', 'H', '-s', '-d', '-q')
    assert proc.returncode == 2 and 'Traceback' not in proc.stderr
