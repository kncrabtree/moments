"""Gaussian log reader and its fixtures."""
import importlib.util
import subprocess
import sys
import warnings

import numpy as np
import pytest

from conftest import DATA, ROOT
from rotmoments import GeometryError, GeometryWarning, compute, read_csv, read_frames, read_geometry
from rotmoments.geometry import detect_format
from rotmoments.tidy import to_record

INPUTS = DATA / 'inputs'
OPT = INPUTS / 'gaussian-dvb-opt.log'
FREQ = INPUTS / 'gaussian-dvb-freq.log'
NOSYM = INPUTS / 'gaussian-dvb-nosym.log'
TRP = INPUTS / 'gaussian-trp-nosym.log'
SCAN = INPUTS / 'gaussian-dvb-scan.log'
NMR = INPUTS / 'gaussian-dvb-nmr.log'
SCAN_UNRELAXED = INPUTS / 'gaussian-dvb-scan-unrelaxed.log'

RULE = ' ' + '-' * 69
HEAD = [' Entering Gaussian System, Link 0=g16', ' #p hf/sto-3g', ' IAtWgt=          16           1           1']
TAIL = ' Normal termination of Gaussian 16 at Wed Apr  4 10:19:28 2018.'


def constants(source, **kw):
    result, _ = caught(compute, source, **kw)
    v = to_record(result).values
    return np.array([v['A'], v['B'], v['C']])


def printed_ghz(path):
    """A, B, C (GHz) of the last 7-decimal `Rotational constants (GHZ)` line."""
    rows = [ln.split(':')[1].split() for ln in path.read_text().splitlines()
            if ln.strip().startswith('Rotational constants (GHZ)')]
    return np.array([r for r in rows if len(r[0].split('.')[1]) == 7][-1], dtype=float)


def caught(fn, *args, **kw):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        out = fn(*args, **kw)
    return out, [str(x.message) for x in w if issubclass(x.category, GeometryWarning)]


def table(kind, rows):
    """An orientation table; rows are (Z, x, y, z)."""
    out = [f'                         {kind} orientation:', RULE,
           ' Center     Atomic      Atomic             Coordinates (Angstroms)',
           ' Number     Number       Type             X           Y           Z', RULE]
    out += [f'{i + 1:7d}{z:11d}           0{x:16.6f}{y:12.6f}{zz:12.6f}'
            for i, (z, x, y, zz) in enumerate(rows)]
    return out + [RULE]


WATER = [(8, 0.0, 0.0, 0.1), (1, 0.0, 0.75, -0.5), (1, 0.0, -0.75, -0.5)]


def log(tmp_path, *blocks, name='t.log', tail=TAIL):
    lines = list(HEAD)
    for b in blocks:
        lines += b
    p = tmp_path / name
    p.write_text('\n'.join(lines + ([tail] if tail else [])) + '\n')
    return p


def test_opt_steps_pair_input_and_standard_tables():
    frames, msgs = caught(read_frames, OPT)
    assert len(frames) == 3 and msgs == []
    g, msgs = caught(read_geometry, OPT)
    assert msgs == []
    assert (g.format, g.units, g.frame, g.converged_frame, g.natoms) == ('gaussian', 'angstrom', 2, 1, 20)
    assert g.name == 'gaussian-dvb-opt' and g.mass_numbers == (None,) * 20
    # The Standard orientation (the second table of the step) supplies the coordinates.
    lines = OPT.read_text().splitlines()
    std = [i for i, ln in enumerate(lines) if 'Standard orientation' in ln][0]
    first = [float(v) for v in lines[std + 5].split()[-3:]]
    assert np.allclose(frames[0].coords[0], first)


def test_constants_follow_the_printed_ones():
    for path in (OPT, FREQ, NOSYM, TRP, SCAN):
        assert np.allclose(constants(path), printed_ghz(path) * 1e3, rtol=1e-6, atol=0), path.name


def test_reprint_after_the_marker_is_the_same_geometry():
    frames, _ = caught(read_frames, OPT)
    assert np.array_equal(frames[1].coords, frames[2].coords)


def test_single_step_freq_has_its_marker_frame():
    g, msgs = caught(read_geometry, FREQ)
    assert msgs == [] and (g.nframes, g.converged_frame) == (1, 0)


def test_input_only_tables():
    for path, n in ((NOSYM, 20), (TRP, 27)):
        g, msgs = caught(read_geometry, path)
        assert msgs == [] and g.nframes == 1 and g.natoms == n and g.converged_frame is None
    assert set(read_geometry(TRP).symbols) == {'C', 'H', 'N', 'O'}


def test_scan_counts_every_step_and_defaults_to_the_last():
    frames, msgs = caught(read_frames, SCAN)
    assert len(frames) == 11 and msgs == []
    g, msgs = caught(read_geometry, SCAN)
    assert msgs == [] and g.frame == 10 and g.converged_frame == 10
    assert not np.allclose(frames[0].coords, frames[10].coords, atol=1e-3)


def test_scan_markers_belong_to_kept_steps_only():
    # One marker per converged scan point, none from a step the trim dropped; the last
    # step is the last converged one, so the default frame is the converged frame.
    lines = SCAN.read_text().splitlines()
    marks = [i for i, ln in enumerate(lines) if 'Stationary point found' in ln]
    heads = [i for i, ln in enumerate(lines) if 'orientation:' in ln]
    assert len(marks) == 3 and marks[-1] > heads[-1]
    assert read_geometry(SCAN).converged_frame == read_geometry(SCAN).nframes - 1
    assert read_frames(SCAN)[0].converged_frame == 10


def test_selected_frame():
    assert read_geometry(OPT, frame=0).frame == 0
    with pytest.raises(GeometryError, match='frame 3 requested but the file has 3 frames'):
        read_geometry(OPT, frame=3)


def test_default_frame_differing_from_the_marker_frame_warns(tmp_path):
    lines = OPT.read_text().splitlines()
    marker = next(i for i, ln in enumerate(lines) if 'Stationary point found' in ln)
    inputs = [i for i, ln in enumerate(lines) if 'Input orientation' in ln]
    moved = lines[:marker] + lines[marker + 1:]
    moved.insert(inputs[1] - 1, lines[marker])
    p = tmp_path / 'm.log'
    p.write_text('\n'.join(moved) + '\n')
    g, msgs = caught(read_geometry, p)
    assert g.converged_frame == 0
    assert any('default frame 2 differs from frame 0' in m for m in msgs)


def test_dummy_in_z_matrix_table_is_dropped_and_standard_pairs(tmp_path):
    zmat = [(8, 0.0, 0.0, 0.1), (-1, 0.0, 0.0, 1.0), (1, 0.0, 0.75, -0.5), (1, 0.0, -0.75, -0.5)]
    p = log(tmp_path, table('Z-Matrix', zmat), table('Standard', WATER))
    g, msgs = caught(read_geometry, p)
    assert g.symbols == ('O', 'H', 'H') and g.dropped == ((1, 'X'),) and g.nframes == 1
    assert len(msgs) == 1 and 'X (atom 1)' in msgs[0] and "Gaussian's numbering" in msgs[0]
    assert g.coords[1, 1] == 0.75


def test_bq_ghost_in_input_table_is_dropped(tmp_path):
    rows = [(8, 0.0, 0.0, 0.1), (0, 5.0, 5.0, 5.0), (1, 0.0, 0.75, -0.5), (1, 0.0, -0.75, -0.5)]
    p = log(tmp_path, table('Input', rows))
    g, msgs = caught(read_geometry, p)
    assert g.symbols == ('O', 'H', 'H') and g.dropped == ((1, 'Bq'),)
    assert len(msgs) == 1 and 'Bq (atom 1)' in msgs[0]


def test_translation_vector_raises(tmp_path):
    p = log(tmp_path, table('Input', WATER + [(-2, 10.0, 0.0, 0.0)]))
    with pytest.raises(GeometryError, match=r't\.log:\d+: translation vectors'):
        read_geometry(p)


def test_other_negative_z_raises(tmp_path):
    p = log(tmp_path, table('Input', WATER + [(-3, 1.0, 0.0, 0.0)]))
    with pytest.raises(GeometryError, match='atomic number -3'):
        read_geometry(p)


def test_standard_count_must_match_the_paired_table(tmp_path):
    p = log(tmp_path, table('Input', WATER), table('Standard', WATER[:2]))
    with pytest.raises(GeometryError, match='2 atoms but the Input table before it has 3'):
        read_geometry(p)


def test_standard_table_without_input_starts_a_step(tmp_path):
    shifted = [(z, x, y + 1, zz) for z, x, y, zz in WATER]
    p = log(tmp_path, table('Standard', WATER), table('Standard', shifted))
    frames = read_frames(p)
    assert len(frames) == 2 and frames[1].coords[0, 1] == 1.0


def test_input_after_standard_starts_a_new_step(tmp_path):
    p = log(tmp_path, table('Input', WATER), table('Standard', WATER), table('Input', WATER))
    assert len(read_frames(p)) == 2


def test_abnormal_endings_warn(tmp_path):
    _, msgs = caught(read_geometry, log(tmp_path, table('Input', WATER), tail=None))
    assert any('did not terminate normally' in m for m in msgs)
    _, msgs = caught(read_geometry, log(tmp_path, table('Input', WATER),
                                        tail=' Error termination via Lnk1e in l502.exe'))
    assert any('did not terminate normally' in m for m in msgs)
    _, msgs = caught(read_geometry, log(tmp_path, table('Input', WATER),
                                        [' Optimization stopped.', ' -- Number of steps exceeded']))
    assert any('optimization did not finish' in m for m in msgs)


def test_error_termination_before_a_later_normal_one_still_warns(tmp_path):
    p = log(tmp_path, table('Input', WATER), [' Error termination via Lnk1e in l502.exe'],
            table('Input', WATER))
    _, msgs = caught(read_geometry, p)
    assert any('did not terminate normally' in m for m in msgs)


def test_truncated_last_table_is_skipped(tmp_path):
    p = log(tmp_path, table('Input', WATER), table('Input', WATER)[:6])
    frames, msgs = caught(read_frames, p)
    assert len(frames) == 1
    assert any('incomplete geometry block' in m and 'frames are 0-0' in m for m in msgs)
    bad = log(tmp_path, table('Input', WATER)[:6], table('Input', WATER), name='b.log')
    with pytest.raises(GeometryError, match='not closed by a dashed rule'):
        read_frames(bad)


def test_no_orientation_table_raises(tmp_path):
    p = tmp_path / 'e.log'
    p.write_text(' Entering Gaussian System\n')
    with pytest.raises(GeometryError, match='no geometry found'):
        read_frames(p, input_format='gaussian')


def test_malformed_row_raises_with_its_line(tmp_path):
    rows = table('Input', WATER)
    rows[6] = rows[6][:30]
    p = log(tmp_path, rows)
    with pytest.raises(GeometryError, match=r"t\.log:\d+: expected 'center atomic-number"):
        read_geometry(p)


def test_fused_coordinate_fields_raise(tmp_path):
    rows = table('Input', WATER)
    rows[5] = '      1          8           0   -10.000000-10.000000   0.000000'
    with pytest.raises(GeometryError, match='expected'):
        read_geometry(log(tmp_path, rows))


def test_six_and_five_column_rows_both_parse(tmp_path):
    rows = table('Input', WATER)
    rows[5] = '      1          8       0.000000    0.000000    0.100000'
    g = read_geometry(log(tmp_path, rows))
    assert g.natoms == 3 and g.coords[0, 2] == 0.1


def test_stated_isotopes_are_ignored_with_a_matching_i_spec(tmp_path):
    p = log(tmp_path, table('Input', WATER))
    p.write_text(p.read_text().replace('16           1           1', '18           2           1'))
    g, msgs = caught(read_geometry, p)
    assert g.mass_numbers == (None,) * 3
    assert len(msgs) == 1 and '18O to atom 0' in msgs[0] and '2H to atom 1' in msgs[0]
    assert '-i 0-18,1-2' in msgs[0]
    _, msgs = caught(read_geometry, p, one_based=True)
    assert '-i 1-18,2-2' in msgs[0]


def test_default_isotopes_and_odd_listing_lengths_do_not_warn(tmp_path):
    _, msgs = caught(read_geometry, OPT)
    assert msgs == []
    p = log(tmp_path, table('Input', WATER))
    p.write_text(p.read_text().replace('16           1           1', '18           2'))
    _, msgs = caught(read_geometry, p)
    assert msgs == []


def test_bohr_flag_is_rejected():
    with pytest.raises(ValueError, match='applies only to xyz'):
        read_geometry(OPT, units='bohr')


def test_detected_by_content():
    for path in (OPT, FREQ, NOSYM, TRP, SCAN):
        assert detect_format(path) == 'gaussian'


def test_cli_end_to_end(tmp_path):
    p = tmp_path / 'dvb.log'
    p.write_text(OPT.read_text())
    proc = subprocess.run([sys.executable, str(ROOT / 'moments.py'), str(p), '-s', '-q'],
                          cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    table_ = read_csv(tmp_path / 'dvb-moments.csv')
    assert table_.metadata['input_format'] == 'gaussian' and table_.metadata['input_frame'] == 2
    assert abs(table_.values['A'] / constants(p)[0] - 1) < 1e-12


def load_trim():
    spec = importlib.util.spec_from_file_location('trim', ROOT / 'tools' / 'fixtures' / 'trim.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_trim_keeps_only_allowlisted_gaussian_lines(tmp_path):
    trim = load_trim()
    src = tmp_path / 'src.log'
    src.write_text('\n'.join([
        ' Entering Gaussian System, Link 0=/software/g16/g16',
        ' Cite this work as:',
        ' Gaussian 16, Revision A.03, M. J. Frisch, et al.',
        ' ****************************************',
        ' %chk=/home/someone/job.chk',
        RULE, ' #p hf/sto-3g opt', ' geom=check', RULE,
        'user name: someone', ' IAtWgt=          16           1           1',
        *table('Input', WATER), *table('Standard', WATER), ' Rotational constants (GHZ):  1.0 2.0 3.0',
        ' Step number   1 out of a maximum of  100',
        *table('Input', WATER), *table('Standard', WATER), ' Rotational constants (GHZ):  4.0 5.0 6.0',
        ' -- Stationary point found.', 'Job cpu time: 1 days',
        ' Normal termination of Gaussian 16 at Wed Apr  4 10:19:28 2018.']) + '\n')
    dst = tmp_path / 'dst.log'
    assert trim.main([str(src), str(dst), '--format', 'gaussian', '--blocks', '-1']) == 0
    text = dst.read_text()
    for gone in ('Cite', 'chk', 'user name', 'cpu time', '/software', 'Step number', '1.0 2.0'):
        assert gone not in text
    assert text.splitlines()[0] == ' Entering Gaussian System'
    assert '#p hf/sto-3g opt' in text and ' geom=check' in text
    assert text.count('orientation:') == 2 and '4.0 5.0 6.0' in text
    assert 'Stationary point found' in text and 'Normal termination' in text
    assert len(read_frames(dst)) == 1


def test_trim_refuses_a_leaking_route(tmp_path):
    trim = load_trim()
    src = tmp_path / 'src.log'
    src.write_text(' Entering Gaussian System\n #p hf/sto-3g extra=/home/someone/x/y\n')
    with pytest.raises(SystemExit, match='still contains'):
        trim.main([str(src), str(tmp_path / 'dst'), '--format', 'gaussian'])


FCHK = INPUTS / 'gaussian-dvb-opt.fchk'
FCHK_NOSYM = INPUTS / 'gaussian-dvb-nosym.fchk'
BOHR = 0.529177210544


def fchk_text(tmp_path, old=None, new=None, name='t.fchk'):
    text = FCHK.read_text()
    if old is not None:
        assert old in text
        text = text.replace(old, new, 1)
    p = tmp_path / name
    p.write_text(text)
    return p


def test_fchk_reads_one_bohr_frame():
    g, msgs = caught(read_geometry, FCHK)
    assert msgs == []
    assert (g.format, g.units, g.nframes, g.frame, g.natoms) == ('fchk', 'bohr', 1, 0, 20)
    assert g.name == 'gaussian-dvb-opt' and g.mass_numbers == (None,) * 20
    assert g.symbols[:6] == ('C',) * 5 + ('H',) and g.coords[0, 0] == pytest.approx(0.509177602)
    assert not g.coords.flags.writeable


def test_fchk_agrees_with_the_log():
    f = read_geometry(FCHK)
    last = read_geometry(OPT)
    assert f.symbols == last.symbols
    assert np.allclose(f.coords * BOHR, last.coords, rtol=0, atol=1e-6)
    assert np.allclose(constants(FCHK), constants(OPT), rtol=5e-7, atol=0)
    assert np.allclose(constants(FCHK_NOSYM), constants(NOSYM), rtol=5e-7, atol=0)


def test_fchk_frame_selection():
    assert read_geometry(FCHK, frame=-1).frame == 0
    with pytest.raises(GeometryError, match='frame 1 requested but the file has 1 frame '):
        read_geometry(FCHK, frame=1)


def test_fchk_bohr_flag_is_rejected():
    with pytest.raises(ValueError, match='applies only to xyz'):
        read_geometry(FCHK, units='bohr')


def test_fchk_detected_by_extension_and_content(tmp_path):
    assert detect_format(FCHK) == 'fchk'
    p = tmp_path / 'check.dat'
    p.write_text(FCHK.read_text())
    assert detect_format(p) == 'fchk'


def test_fchk_atom_count_mismatch_names_the_section(tmp_path):
    p = fchk_text(tmp_path, 'Atomic numbers                             I   N=          20',
                  'Atomic numbers                             I   N=          19')
    with pytest.raises(GeometryError, match=r"t\.fchk:\d+: 'Atomic numbers' declares N=19"):
        read_geometry(p)
    p = fchk_text(tmp_path, 'Current cartesian coordinates              R   N=          60',
                  'Current cartesian coordinates              R   N=          57')
    with pytest.raises(GeometryError, match="'Current cartesian coordinates' declares N=57"):
        read_geometry(p)


def test_fchk_short_section_names_the_section(tmp_path):
    lines = FCHK.read_text().splitlines()
    k = next(i for i, ln in enumerate(lines) if ln.startswith('Current cartesian'))
    lines[k + 1] = ' '.join(lines[k + 1].split()[:4])
    p = tmp_path / 's.fchk'
    p.write_text('\n'.join(lines) + '\n')
    with pytest.raises(GeometryError, match=r"'Current cartesian coordinates' declares N=60 "
                                            r"values, found 59"):
        read_geometry(p)


def test_fchk_zero_atomic_number_raises(tmp_path):
    p = fchk_text(tmp_path, '           6           6           6           6           6           1',
                  '           0           6           6           6           6           1')
    with pytest.raises(GeometryError, match='atom 0 has atomic number 0'):
        read_geometry(p)


def test_fchk_missing_sections_raise(tmp_path):
    p = tmp_path / 'e.fchk'
    p.write_text('Title\nJob\nCharge                                     I                0\n')
    with pytest.raises(GeometryError, match='no geometry found'):
        read_geometry(p)
    lines = [ln for ln in FCHK.read_text().splitlines() if not ln.startswith('Atomic numbers')]
    p.write_text('\n'.join(lines) + '\n')
    with pytest.raises(GeometryError, match="the 'Atomic numbers' section is missing"):
        read_geometry(p)


def test_fchk_stated_isotopes_are_ignored_with_a_matching_i_spec(tmp_path):
    lines = FCHK.read_text().splitlines()
    k = next(i for i, ln in enumerate(lines) if ln.startswith('Integer atomic weights'))
    vals = lines[k + 1].split()
    vals[0] = '13'
    lines[k + 1] = ''.join(f'{v:>12}' for v in vals)
    p = tmp_path / 'iso.fchk'
    p.write_text('\n'.join(lines) + '\n')
    g, msgs = caught(read_geometry, p)
    assert g.mass_numbers == (None,) * 20
    assert len(msgs) == 1 and '13C to atom 0' in msgs[0] and '-i 0-13' in msgs[0]
    _, msgs = caught(read_geometry, FCHK)
    assert msgs == []


def test_fchk_cli_end_to_end(tmp_path):
    p = tmp_path / 'dvb.fchk'
    p.write_text(FCHK.read_text())
    proc = subprocess.run([sys.executable, str(ROOT / 'moments.py'), str(p), '-s', '-q'],
                          cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    table_ = read_csv(tmp_path / 'dvb-moments.csv')
    assert table_.metadata['input_format'] == 'fchk' and table_.metadata['input_units'] == 'bohr'


def test_trim_keeps_only_allowlisted_fchk_lines(tmp_path):
    trim = load_trim()
    src = tmp_path / 'src.fchk'
    src.write_text('\n'.join([
        'A title with /home/someone/secret/dir in it',
        'SP        RHF                                                         STO-3G',
        'Number of atoms                            I                1',
        'Info1-9                                    I   N=           9',
        '           1           2           3           4           5           6',
        '           7           8           9',
        'Atomic numbers                             I   N=           1',
        '           8',
        'Route                                      C   N=           1',
        '#p hf/sto-3g',
        'Current cartesian coordinates              R   N=           3',
        '  0.00000000E+00  0.00000000E+00  1.00000000E+00',
        'Integer atomic weights                     I   N=           1',
        '          16']) + '\n')
    dst = tmp_path / 'dst.fchk'
    assert trim.main([str(src), str(dst), '--format', 'fchk']) == 0
    text = dst.read_text()
    assert text.splitlines()[0] == 'Title Card Required'
    assert 'secret' not in text and 'Info1-9' not in text and '#p' not in text
    assert read_geometry(dst).symbols == ('O',)
    with pytest.raises(SystemExit, match='blocks'):
        trim.main([str(src), str(dst), '--format', 'fchk', '--blocks', '0'])


def test_scan_without_a_marker_warns_and_uses_the_last_step():
    frames, msgs = caught(read_frames, SCAN_UNRELAXED)
    assert len(frames) == 3 and msgs == []
    g, msgs = caught(read_geometry, SCAN_UNRELAXED)
    assert g.frame == 2 and g.converged_frame is None
    assert len(msgs) == 1 and 'no convergence marker' in msgs[0] and 'last (frame 2)' in msgs[0]
    _, msgs = caught(read_geometry, SCAN_UNRELAXED, frame=0)
    assert msgs == []


def test_isotope_rows_in_chunks_are_joined():
    # dvb_nmr lists 20 atoms as two chunks of ten, with the other isotope rows between them.
    g, msgs = caught(read_geometry, NMR)
    assert g.natoms == 20 and len(msgs) == 1
    carbons = [0, 1, 2, 3, 4, 5, 10, 11, 14, 15]
    assert all(f'13C to atom {k}' in msgs[0] for k in carbons)
    assert f'pass -i {",".join(f"{k}-13" for k in carbons)}' in msgs[0]
    assert msgs[0].count('13C') == 10


def test_chunked_rows_with_a_ghost_drop_the_ghost_entry(tmp_path):
    rows = [(8, 0.0, 0.0, 0.1), (0, 0.0, 0.0, 1.0), (1, 0.0, 0.75, -0.5), (1, 0.0, -0.75, -0.5)]
    head = [' Entering Gaussian System, Link 0=g16', ' #p hf/sto-3g',
            '  Atom         1           2', ' IAtWgt=          18           1',
            ' AtmWgt=  17.9991600   1.0078250', '', '  Atom         3           4',
            ' IAtWgt=           2           1', ' AtmWgt=   2.0141018   1.0078250']
    p = tmp_path / 'chunks.log'
    p.write_text('\n'.join(head + table('Input', rows) + [TAIL]) + '\n')
    _, msgs = caught(read_geometry, p)
    assert len(msgs) == 2
    assert '18O to atom 0' in msgs[0] and '2H to atom 1' in msgs[0] and '-i 0-18,1-2' in msgs[0]
    assert 'Bq' in msgs[1]


def test_trim_keeps_the_isotope_rows_with_their_chunks(tmp_path):
    trim = load_trim()
    src = tmp_path / 'src.log'
    chunk = ['  Atom         1           2', ' IAtWgt=          16           1',
             ' AtmWgt=  15.9949146   1.0078250', ' NucSpn=           0           1',
             ' NMagM=    0.0000000   2.7928460', '']
    src.write_text('\n'.join([' Entering Gaussian System', ' #p hf/sto-3g', RULE, 'junk line', *chunk,
                              *chunk[:-1], 'Leave Link  101 at Wed', ' Atom 3 is not a row',
                              *table('Input', WATER), TAIL]) + '\n')
    dst = tmp_path / 'dst.log'
    assert trim.main([str(src), str(dst), '--format', 'gaussian']) == 0
    lines = dst.read_text().splitlines()
    first = lines.index(chunk[0])
    assert lines[first:first + 11] == chunk + chunk[:-1]
    assert 'junk line' not in lines and 'Leave Link  101 at Wed' not in lines
    assert not any('is not a row' in ln for ln in lines)


def test_trim_drops_the_markers_of_dropped_steps(tmp_path):
    trim = load_trim()
    src = tmp_path / 'src.log'
    step = [*table('Input', WATER), *table('Standard', WATER), ' -- Stationary point found.']
    src.write_text('\n'.join([' Entering Gaussian System', ' #p hf/sto-3g', *step, *step, *step,
                              TAIL]) + '\n')
    dst = tmp_path / 'dst.log'
    assert trim.main([str(src), str(dst), '--format', 'gaussian', '--blocks', '0,1']) == 0
    assert dst.read_text().count('Stationary point found') == 2
    frames = read_frames(dst)
    assert len(frames) == 2 and frames[0].converged_frame == 1
