"""ORCA output reader, the fixture trim script and detection."""
import importlib.util
import re
import subprocess
import sys
import warnings

import numpy as np
import pytest

from conftest import DATA, ROOT
from rotmoments import (GeometryError, GeometryWarning, compute, read_csv, read_frames,
                        read_geometry)
from rotmoments.geometry import detect_format
from rotmoments.tidy import to_record

INPUTS = DATA / 'inputs'
OUT = INPUTS / 'orca-acetaldehyde.out'
XYZ = INPUTS / 'orca-acetaldehyde.xyz'
SCAN = INPUTS / 'orca-scan.out'
GHOST = INPUTS / 'orca-ghost.out'


def constants(source, **kw):
    result, _ = caught(compute, source, **kw)
    v = to_record(result).values
    return np.array([v['A'], v['B'], v['C']])


def printed_mhz():
    for line in OUT.read_text().splitlines():
        if line.startswith('Rotational constants in MHz'):
            return np.array(line.split(':')[1].split(), dtype=float)


def caught(fn, *args, **kw):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        out = fn(*args, **kw)
    return out, [str(x.message) for x in w if issubclass(x.category, GeometryWarning)]


def test_final_block_matches_final_xyz():
    g, msgs = caught(read_geometry, OUT)
    assert msgs == []
    assert (g.format, g.units, g.nframes, g.frame, g.natoms) == ('orca', 'angstrom', 3, 2, 7)
    assert g.name == 'orca-acetaldehyde'
    assert g.mass_numbers == (None,) * 7
    assert np.allclose(constants(OUT), constants(XYZ), rtol=1e-6, atol=0)


def test_xyz_against_printed_constants():
    ratio = printed_mhz() / constants(XYZ)
    assert np.all(abs(ratio - 1) < 1e-7)
    assert ratio.max() - ratio.min() < 1e-9


def test_selected_frame():
    first = read_geometry(OUT, frame=0)
    assert first.coords[1, 0] == 1.21
    assert read_geometry(OUT, frame=-1).frame == 2
    with pytest.raises(GeometryError, match='frame 3 requested but the file has 3 frames'):
        read_geometry(OUT, frame=3)


def test_isotopes_come_only_from_the_caller():
    base = constants(OUT)
    assert not np.allclose(base, constants(OUT, isotopes={3: 2}))


def test_scan_has_one_frame_per_block_and_no_warning():
    frames, msgs = caught(read_frames, SCAN)
    assert len(frames) == 13 and msgs == []
    g, msgs = caught(read_geometry, SCAN)
    assert g.frame == 12 and g.converged_frame == 12 and msgs == []


def test_ghost_and_dummy_are_dropped_with_a_warning():
    g, msgs = caught(read_geometry, GHOST)
    assert g.symbols == ('O', 'H', 'H')
    assert g.dropped == ((1, 'H'), (4, 'XX'))
    assert len(msgs) == 1
    assert 'H (atom 1)' in msgs[0] and 'XX (atom 4)' in msgs[0]
    ref, _ = caught(read_geometry, INPUTS / 'orca-ghost.xyz')
    assert ref.symbols == g.symbols
    assert np.allclose(g.coords, ref.coords, atol=1e-5)


def test_ghost_without_au_block_is_not_read_as_an_atom(tmp_path):
    lines = GHOST.read_text().splitlines()
    start = [i for i, ln in enumerate(lines) if 'A.U.' in ln][0]
    bad = tmp_path / 'noau.out'
    bad.write_text('\n'.join(lines[:start - 1]) + '\n\n' + '\n'.join(
        ln for ln in lines[start - 1:] if 'COORDINATES (A.U.)' not in ln) + '\n')
    with pytest.raises(GeometryError, match='A.U. block'):
        read_frames(bad)


def test_truncated_last_block_is_skipped(tmp_path):
    lines = OUT.read_text().splitlines()
    heads = [i for i, ln in enumerate(lines) if 'COORDINATES (ANGSTROEM)' in ln]
    p = tmp_path / 'cut.out'
    p.write_text('\n'.join(lines[:heads[-1] + 4]) + '\n')
    frames, msgs = caught(read_frames, p)
    assert len(frames) == 2
    assert any('incomplete geometry block' in m and 'frames are 0-1' in m for m in msgs)
    au = [i for i, ln in enumerate(lines) if 'COORDINATES (A.U.)' in ln][-1]
    p.write_text('\n'.join(lines[:au + 5]) + '\n')
    frames, msgs = caught(read_frames, p)
    assert len(frames) == 2


def test_last_block_without_au_block_before_more_output_raises(tmp_path):
    # Only the end of the file makes a block incomplete; a final ANGSTROEM
    # block whose A.U. block is missing while the output goes on is malformed,
    # and skipping it would hand back an earlier optimization cycle.
    lines = OUT.read_text().splitlines()
    au = [i for i, ln in enumerate(lines) if 'COORDINATES (A.U.)' in ln][-1]
    end = next(i for i in range(au + 2, len(lines)) if not lines[i].strip())
    p = tmp_path / 'noau.out'
    p.write_text('\n'.join(lines[:au - 1] + lines[end + 1:]) + '\n')
    with pytest.raises(GeometryError, match='A.U. block'):
        read_frames(p)


def test_block_without_dashed_rule_raises(tmp_path):
    lines = OUT.read_text().splitlines()
    head = [i for i, ln in enumerate(lines) if 'COORDINATES (ANGSTROEM)' in ln][-1]
    del lines[head + 1]
    p = tmp_path / 'norule.out'
    p.write_text('\n'.join(lines) + '\n')
    with pytest.raises(GeometryError, match='dashed rule'):
        read_frames(p)


def test_atom_count_mismatch_raises(tmp_path):
    lines = OUT.read_text().splitlines()
    au = [i for i, ln in enumerate(lines) if 'COORDINATES (A.U.)' in ln][0]
    del lines[au + 3]
    p = tmp_path / 'bad.out'
    p.write_text('\n'.join(lines) + '\n')
    with pytest.raises(GeometryError, match=r'has 7 atoms, the following A.U. block has 6'):
        read_frames(p)


def test_no_geometry_raises(tmp_path):
    p = tmp_path / 'empty.out'
    p.write_text('                 * O   R   C   A *\n')
    with pytest.raises(GeometryError, match='no geometry found'):
        read_frames(p)


def test_unfinished_run_warns(tmp_path):
    text = OUT.read_text()
    p = tmp_path / 'run.out'
    p.write_text(text.replace('OPTIMIZATION RUN DONE', 'x').replace('ORCA TERMINATED NORMALLY', 'x'))
    _, msgs = caught(read_frames, p)
    assert any('did not finish' in m for m in msgs)
    assert any('did not terminate normally' in m for m in msgs)


def test_default_frame_differing_from_converged_frame_warns(tmp_path):
    lines = OUT.read_text().splitlines()
    heads = [i for i, ln in enumerate(lines) if 'COORDINATES (ANGSTROEM)' in ln]
    # Move the stationary-point marker onto the first block.
    marker = next(i for i, ln in enumerate(lines) if 'FINAL ENERGY EVALUATION' in ln)
    text = '\n'.join(lines[:marker] + lines[marker + 1:])
    first = text.replace('GEOMETRY OPTIMIZATION CYCLE   1', 'FINAL ENERGY EVALUATION AT THE STATIONARY POINT')
    p = tmp_path / 'moved.out'
    p.write_text(first + '\n')
    assert len(heads) == 3
    _, msgs = caught(read_geometry, p)
    assert any('differs from frame 0' in m for m in msgs)
    _, msgs = caught(read_geometry, p, frame=2)
    assert msgs == []


def test_later_job_with_other_atoms_warns(tmp_path):
    # A compound job whose last job holds another molecule: the converged
    # frame has other atoms than the default frame, which then differs.
    lines = OUT.read_text().splitlines()
    ghost = GHOST.read_text().splitlines()
    first_au = next(i for i, ln in enumerate(ghost) if 'COORDINATES (A.U.)' in ln)
    au_end = next(i for i in range(first_au + 2, len(ghost)) if not ghost[i].strip())
    job2 = ghost[ghost.index('CARTESIAN COORDINATES (ANGSTROEM)') - 1:au_end + 1]
    term = next(i for i, ln in enumerate(lines) if 'TERMINATED NORMALLY' in ln)
    p = tmp_path / 'compound.out'
    p.write_text('\n'.join(lines[:term] + job2 + lines[term:]) + '\n')
    geom, msgs = caught(read_geometry, p)
    assert geom.natoms == 3
    assert any('differs from frame 2' in m for m in msgs)


def test_detection():
    assert detect_format(OUT) == 'orca'
    assert detect_format(SCAN) == 'orca'
    assert detect_format(INPUTS / 'orca-scan.allxyz') == 'xyz'


def test_log_extension_is_sniffed(tmp_path):
    p = tmp_path / 'job.log'
    p.write_text(OUT.read_text())
    assert detect_format(p) == 'orca'
    assert read_geometry(p).format == 'orca'


def test_bohr_is_rejected_for_orca():
    with pytest.raises(ValueError, match='applies only to xyz'):
        read_geometry(OUT, units='bohr')


def test_cli_end_to_end(tmp_path):
    p = tmp_path / 'acet.out'
    p.write_text(OUT.read_text())
    proc = subprocess.run([sys.executable, str(ROOT / 'moments.py'), str(p), '-r', '2,4,5,6',
                           '-s', '-q'], cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    csv = tmp_path / 'acet-moments.csv'
    assert csv.exists() and (tmp_path / 'acet-moments.json').exists()
    table = read_csv(csv)
    assert table.metadata['input_file'] == 'acet.out'
    assert abs(table.values['A'] / constants(p)[0] - 1) < 1e-12


def load_trim():
    spec = importlib.util.spec_from_file_location('trim', ROOT / 'tools' / 'fixtures' / 'trim.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_trim_keeps_only_allowlisted_lines(tmp_path):
    trim = load_trim()
    src = tmp_path / 'src.out'
    src.write_text('\n'.join([
        '  * O   R   C   A *'.rjust(30),
        '  Host name:  somebox.example.org',
        '  Working dir.:  /home/someone/job',
        'Program Version 6.1.1',
        'some other line',
    ] + OUT.read_text().splitlines()[4:]) + '\n')
    dst = tmp_path / 'dst.out'
    assert trim.main([str(src), str(dst), '--format', 'orca', '--blocks', '0,-1']) == 0
    text = dst.read_text()
    assert 'Host' not in text and 'some other line' not in text and '/home' not in text
    assert text.count('COORDINATES (ANGSTROEM)') == 2
    assert text.count('COORDINATES (A.U.)') == 2
    assert 'ORCA TERMINATED NORMALLY' in text


@pytest.mark.parametrize('leak', ['user@host', '/home/someone/x/y', 'Working dir'])
def test_trim_refuses_a_leak(leak):
    trim = load_trim()
    with pytest.raises(SystemExit, match='still contains'):
        trim.check_clean(['ok', f'a {leak} b'])


def test_fixtures_hold_no_paths_or_hosts():
    pattern = re.compile(r'(^|[\s=(])/[A-Za-z0-9_.-]+/|@|Host|Working dir')
    for p in INPUTS.iterdir():
        assert not pattern.search(p.read_text()), p.name


def test_one_based_frame_numbers_in_messages(tmp_path):
    lines = OUT.read_text().splitlines()
    marker = next(i for i, ln in enumerate(lines) if 'FINAL ENERGY EVALUATION' in ln)
    text = '\n'.join(lines[:marker] + lines[marker + 1:])
    p = tmp_path / 'moved.out'
    p.write_text(text.replace('GEOMETRY OPTIMIZATION CYCLE   1',
                              'FINAL ENERGY EVALUATION AT THE STATIONARY POINT') + '\n')
    _, msgs = caught(read_geometry, p, one_based=True)
    assert any('default frame 3 differs from frame 1' in m for m in msgs)
    heads = [i for i, ln in enumerate(lines) if 'COORDINATES (ANGSTROEM)' in ln]
    cut = tmp_path / 'cut.out'
    cut.write_text('\n'.join(lines[:heads[-1] + 4]) + '\n')
    _, msgs = caught(read_frames, cut, one_based=True)
    assert any('frames are 1-2' in m for m in msgs)


def test_ghost_warning_describes_the_returned_frame(tmp_path):
    ghost = GHOST.read_text().splitlines()
    out = OUT.read_text().splitlines()
    final = next(i for i, ln in enumerate(out) if 'FINAL ENERGY EVALUATION' in ln)
    stop = next(i for i, ln in enumerate(ghost) if 'FINAL ENERGY EVALUATION' in ln)
    p = tmp_path / 'mixed.out'
    p.write_text('\n'.join(ghost[:stop] + out[final:]) + '\n')
    g, msgs = caught(read_geometry, p)
    assert g.frame == 2 and g.natoms == 7 and g.dropped == ()
    assert not any('ghost' in m for m in msgs)
    g, msgs = caught(read_geometry, p, frame=1, one_based=True)
    assert g.dropped == ((1, 'H'), (4, 'XX'))
    ghost_msgs = [m for m in msgs if 'ghost' in m]
    assert len(ghost_msgs) == 1 and 'from frame 2:' in ghost_msgs[0]


def test_multi_frame_output_without_a_marker_warns_and_uses_the_last(tmp_path):
    p = tmp_path / 'nomark.out'
    p.write_text('\n'.join(ln for ln in SCAN.read_text().splitlines()
                           if 'FINAL ENERGY EVALUATION' not in ln) + '\n')
    g, msgs = caught(read_geometry, p)
    assert g.frame == 12 and g.converged_frame is None
    assert len(msgs) == 1 and 'no convergence marker' in msgs[0] and 'last (frame 12)' in msgs[0]
    _, msgs = caught(read_geometry, p, frame=0)
    assert msgs == []
    _, msgs = caught(read_geometry, p, one_based=True)
    assert 'last (frame 13)' in msgs[0]


def test_ecp_footnote_is_not_an_atom_row():
    # the A.U. table of an ECP run marks the reduced core charge with `25.0000*` and ends with a
    # `* core charge reduced due to ECP` line
    geom, warns = caught(read_geometry, INPUTS / 'orca-ecp.out')
    assert geom.symbols == ('I', 'H')
    assert geom.coords[1][2] == pytest.approx(1.61)
    assert not warns
