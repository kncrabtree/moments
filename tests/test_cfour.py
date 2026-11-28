"""CFOUR output reader and its fixtures."""
import importlib.util
import subprocess
import sys
import warnings

import numpy as np
import pytest

from conftest import DATA, ROOT
from rotmoments import GeometryError, GeometryWarning, compute, read_csv, read_frames, read_geometry
from rotmoments.tidy import to_record

INPUTS = DATA / 'inputs'
OPT = INPUTS / 'cfour-acetaldehyde-opt.out'
JMOL = INPUTS / 'cfour-acetaldehyde.jmolplot'
DUMMY = INPUTS / 'cfour-dummy-opt.out'
GHOST = INPUTS / 'cfour-ghost.out'
GHOST_JMOL = INPUTS / 'cfour-ghost.jmolplot'
ISO = INPUTS / 'cfour-iso.out'
FINDIF = INPUTS / 'cfour-findif.out'
VPT2 = INPUTS / 'cfour-vpt2.out'
MASSLESS = INPUTS / 'cfour-massless.out'


def constants(source, **kw):
    result, _ = caught(compute, source, **kw)
    v = to_record(result).values
    return np.array([v['A'], v['B'], v['C']])


def printed_mhz(path, nth):
    """The nth (0-based) `Rotational constants (in MHz)` triple of a fixture, as A, B, C."""
    lines = path.read_text().splitlines()
    heads = [i for i, ln in enumerate(lines) if ln.strip().startswith('Rotational constants (in MHz)')]
    return np.array(lines[heads[nth] + 1].split(), dtype=float)[::-1]


def caught(fn, *args, **kw):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        out = fn(*args, **kw)
    return out, [str(x.message) for x in w if issubclass(x.category, GeometryWarning)]


def test_opt_output_frames_and_converged_marker():
    frames, msgs = caught(read_frames, OPT)
    assert len(frames) == 11 and msgs == []
    g, msgs = caught(read_geometry, OPT)
    assert msgs == []
    assert (g.format, g.units, g.frame, g.converged_frame, g.natoms) == ('cfour', 'bohr', 10, 10, 7)
    assert g.name == 'acetaldehyde SCF/DZ opt Cs'
    assert g.mass_numbers == (None,) * 7 and g.dropped == ()


def test_default_frame_constants_follow_the_printed_ones():
    # The constants printed before the last table belong to the geometry of
    # the previous step; CFOUR's old conversion constants add about -7e-7.
    ratio = constants(OPT) / printed_mhz(OPT, -1)
    assert np.all(abs(ratio - 1) < 2e-6)


def test_jmolplot_agrees_with_the_output_frame():
    out, _ = caught(read_geometry, OPT)
    jm, _ = caught(read_geometry, JMOL)
    assert jm.symbols == out.symbols and jm.units == 'angstrom'
    assert np.allclose(jm.coords, out.coords * 0.529177210544, rtol=0, atol=2e-7)
    assert np.allclose(constants(JMOL), constants(OPT), rtol=5e-7, atol=0)


def test_dummy_is_dropped_with_a_warning_and_constants_unchanged():
    g, msgs = caught(read_geometry, DUMMY)
    assert g.symbols == ('C', 'C', 'O', 'H', 'H', 'H', 'H')
    assert g.dropped == ((3, 'X'),)
    assert len(msgs) == 1 and 'X (atom 3)' in msgs[0] and "CFOUR's numbering" in msgs[0]
    assert np.allclose(constants(DUMMY), constants(OPT), rtol=1e-7, atol=0)


def test_ghost_is_dropped_from_the_output_and_jmolplot():
    g, msgs = caught(read_geometry, GHOST)
    assert g.symbols == ('C', 'C', 'O', 'H', 'H', 'H', 'H')
    assert g.dropped == ((7, 'GH'),)
    assert len(msgs) == 1 and 'GH (atom 7)' in msgs[0]
    j, msgs = caught(read_geometry, GHOST_JMOL)
    assert j.symbols == g.symbols and any('GH' in m for m in msgs)
    assert np.allclose(j.coords, g.coords * 0.529177210544, rtol=0, atol=2e-7)
    # Same Z-matrix geometry as the finite-difference reference job.
    assert np.allclose(constants(GHOST), constants(FINDIF), rtol=1e-7, atol=0)


def test_stated_isotopes_are_ignored_with_a_matching_i_spec():
    g, msgs = caught(read_geometry, ISO)
    assert g.mass_numbers == (None,) * 7
    assert len(msgs) == 1
    assert '13C to atom 1' in msgs[0] and '2H to atom 3' in msgs[0] and '-i 1-13,3-2' in msgs[0]
    ratio = constants(ISO, isotopes={1: 13, 3: 2}) / printed_mhz(ISO, 0)
    assert np.all(abs(ratio - 1) < 2e-6)
    _, msgs = caught(read_geometry, ISO, one_based=True)
    assert '-i 2-13,4-2' in msgs[0] and '13C to atom 2' in msgs[0]


def test_default_isotopes_do_not_warn():
    _, msgs = caught(read_geometry, OPT)
    assert msgs == []


def test_mass_matching_no_isotope_is_reported_without_a_suggestion(tmp_path):
    p = tmp_path / 'm.out'
    p.write_text(ISO.read_text().replace('13.00335', '12.50000'))
    _, msgs = caught(read_geometry, p)
    assert 'a mass of 12.50000 u, matching no isotope of C, to atom 1' in msgs[0]
    assert '-i 3-2' in msgs[0] and '1-13' not in msgs[0]


def test_findif_output_has_one_frame():
    frames, msgs = caught(read_frames, FINDIF)
    assert len(frames) == 1 and msgs == []


def test_job_title_else_stem(tmp_path):
    p = tmp_path / 'out'
    p.write_text('\n'.join(ln for ln in OPT.read_text().splitlines()
                           if not ln.strip().startswith('Job Title')) + '\n')
    assert read_geometry(p).name == 'out'
    p.write_text(OPT.read_text().replace('acetaldehyde SCF/DZ opt Cs', ''))
    assert read_geometry(p).name == 'out'


def test_missing_completion_marker_warns_that_the_optimization_did_not_finish(tmp_path):
    p = tmp_path / 'u.out'
    p.write_text('\n'.join(ln for ln in OPT.read_text().splitlines()
                           if 'Convergence criterion satisfied' not in ln) + '\n')
    g, msgs = caught(read_geometry, p)
    assert any('optimization did not finish' in m for m in msgs)
    assert g.converged_frame is None


def test_error_flag_warns_that_cfour_did_not_terminate_normally(tmp_path):
    p = tmp_path / 'e.out'
    p.write_text(OPT.read_text() + '  Job has terminated with error flag\n')
    _, msgs = caught(read_geometry, p)
    assert any('did not terminate normally' in m for m in msgs)
    p.write_text('\n'.join(ln for ln in OPT.read_text().splitlines()
                           if 'The final electronic energy' not in ln) + '\n')
    _, msgs = caught(read_geometry, p)
    assert any('did not terminate normally' in m for m in msgs)


def test_truncated_last_table_is_skipped_and_a_middle_one_raises(tmp_path):
    lines = OPT.read_text().splitlines()
    heads = [i for i, ln in enumerate(lines) if 'QCOMP' in ln]
    p = tmp_path / 'cut.out'
    p.write_text('\n'.join(lines[:heads[-1] + 6]) + '\n')
    frames, msgs = caught(read_frames, p)
    assert len(frames) == 10
    assert any('incomplete geometry block' in m and 'frames are 0-9' in m for m in msgs)
    # Table 3 loses its closing rule and everything up to the next table's header line.
    bad = lines[:heads[3] + 6] + lines[heads[4] + 2:]
    p.write_text('\n'.join(bad) + '\n')
    with pytest.raises(GeometryError, match='not closed by a dashed rule'):
        read_frames(p)


def test_unknown_atomic_number_raises_with_its_line(tmp_path):
    p = tmp_path / 'z.out'
    lines = ISO.read_text().splitlines()
    k = next(i for i, ln in enumerate(lines) if ln.split()[:2] == ['O', '8'] and len(ln.split()) == 5)
    lines[k] = lines[k].replace(' 8 ', '500')
    p.write_text('\n'.join(lines) + '\n')
    with pytest.raises(GeometryError, match=rf'z\.out:{k + 1}: atomic number 500'):
        read_frames(p)


def test_malformed_row_raises(tmp_path):
    p = tmp_path / 'r.out'
    lines = ISO.read_text().splitlines()
    k = next(i for i, ln in enumerate(lines) if ln.split()[:2] == ['O', '8'] and len(ln.split()) == 5)
    lines[k] = ' '.join(lines[k].split()[:4])
    p.write_text('\n'.join(lines) + '\n')
    with pytest.raises(GeometryError, match='expected'):
        read_frames(p)


def test_no_qcomp_table_raises(tmp_path):
    p = tmp_path / 'n.out'
    p.write_text('     * CFOUR Coupled-Cluster techniques for Computational Chemistry *\n')
    with pytest.raises(GeometryError, match='no geometry found'):
        read_frames(p, input_format='cfour')


def test_bohr_flag_is_rejected():
    with pytest.raises(ValueError, match='applies only to xyz'):
        read_geometry(OPT, units='bohr')


@pytest.mark.parametrize('path', [OPT, DUMMY, GHOST, ISO, FINDIF])
def test_detected_by_content(path):
    from rotmoments.geometry import detect_format
    assert detect_format(path) == 'cfour'
    assert detect_format(JMOL) == 'xyz'


def test_cfour_output_named_log_or_out_is_detected(tmp_path):
    from rotmoments.geometry import detect_format
    for name in ('x.log', 'x.out', 'out'):
        (tmp_path / name).write_text(OPT.read_text())
        assert detect_format(tmp_path / name) == 'cfour'


def test_cli_end_to_end(tmp_path):
    p = tmp_path / 'acet.out'
    p.write_text(OPT.read_text())
    proc = subprocess.run([sys.executable, str(ROOT / 'moments.py'), str(p), '-r', '1,4,5,6',
                           '-s', '-q'], cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    table = read_csv(tmp_path / 'acet-moments.csv')
    assert table.metadata['input_format'] == 'cfour'
    assert table.metadata['input_frame'] == 10
    assert abs(table.values['A'] / constants(p)[0] - 1) < 1e-12
    assert 'rotor1.F0' in table.values


def load_trim():
    spec = importlib.util.spec_from_file_location('trim', ROOT / 'tools' / 'fixtures' / 'trim.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_trim_keeps_only_allowlisted_cfour_lines(tmp_path):
    trim = load_trim()
    src = tmp_path / 'src.out'
    src.write_text('\n'.join([
        '  Host name: somebox.example.org',
        '  --invoking executable-- /home/someone/cfour/bin/xjoda',
        'some other line',
    ] + OPT.read_text().splitlines()) + '\n')
    dst = tmp_path / 'dst.out'
    assert trim.main([str(src), str(dst), '--format', 'cfour', '--blocks', '0,-1']) == 0
    text = dst.read_text()
    assert 'Host' not in text and 'some other line' not in text and '/home' not in text
    assert text.count('(QCOMP)') == 2
    assert 'Job Title : acetaldehyde SCF/DZ opt Cs' in text
    assert 'Convergence criterion satisfied' in text
    frames, _ = caught(read_frames, dst)
    assert len(frames) == 2


def test_trim_refuses_a_leaking_cfour_line():
    trim = load_trim()
    with pytest.raises(SystemExit, match='still contains'):
        trim.check_clean(['   Job Title : run in /home/someone/job/dir'])


def with_displaced_tables(tmp_path, n, step=0.01):
    """The VPT2 fixture with `n` further QCOMP tables, each the reference table with the
    first atom's z moved by `step` bohr per table, after the displaced-geometry list."""
    lines = VPT2.read_text().splitlines()
    head = next(i for i, ln in enumerate(lines) if 'QCOMP' in ln)
    first = head - 1
    last = next(i for i in range(head + 5, len(lines)) if set(lines[i].strip()) == {'-'})
    table = lines[first:last + 1]
    out = list(lines)
    for k in range(1, n + 1):
        moved = list(table)
        sym, z, x, y, zz = moved[6].split()
        moved[6] = f'     {sym}         {z}         {x}    {y}     {float(zz) + k * step:.8f}'
        out += moved
    p = tmp_path / 'vpt2.out'
    p.write_text('\n'.join(out) + '\n')
    return p


def test_finite_difference_output_defaults_to_the_reference_with_a_note(tmp_path):
    p = with_displaced_tables(tmp_path, 4)
    frames, msgs = caught(read_frames, p)
    assert len(frames) == 5 and msgs == []
    assert all(f.displaced for f in frames) and frames[0].converged_frame is None
    g, msgs = caught(read_geometry, p)
    assert g.frame == 0 and np.array_equal(g.coords, frames[0].coords)
    assert len(msgs) == 1 and 'finite-difference' in msgs[0] and 'reference' in msgs[0]
    assert 'frame 0)' in msgs[0] and '5 geometries' in msgs[0]
    _, msgs = caught(read_geometry, p, one_based=True)
    assert 'frame 1)' in msgs[0]
    assert np.allclose(constants(p), constants(VPT2), rtol=0, atol=0)
    last, msgs = caught(read_geometry, p, frame=-1)
    assert last.frame == 4 and msgs == []
    assert not np.allclose(constants(p, frame=-1), constants(VPT2), rtol=1e-4)


def test_finite_difference_output_with_one_table_does_not_warn():
    g, msgs = caught(read_geometry, VPT2)
    assert g.frame == 0 and g.displaced and msgs == []


def test_plain_output_is_not_flagged_displaced():
    assert not read_geometry(OPT).displaced


def test_optimization_without_a_marker_warns_and_uses_the_last_table(tmp_path):
    p = tmp_path / 'u.out'
    p.write_text('\n'.join(ln for ln in OPT.read_text().splitlines()
                           if 'Convergence criterion satisfied' not in ln) + '\n')
    g, msgs = caught(read_geometry, p)
    assert g.frame == 10 and not g.displaced
    assert any('no convergence marker' in m and 'last (frame 10)' in m for m in msgs)


def test_trim_keeps_the_displaced_geometry_markers(tmp_path):
    trim = load_trim()
    src = tmp_path / 'src.out'
    src.write_text('\n'.join(['  List of displaced geometries used in the calculation',
                              '  Displaced point   1:', 'H 0.0 0.0 0.0',
                              '  Summary of displaced coordinates used in calculation']
                             + OPT.read_text().splitlines()) + '\n')
    dst = tmp_path / 'dst.out'
    assert trim.main([str(src), str(dst), '--format', 'cfour']) == 0
    text = dst.read_text()
    assert 'List of displaced geometries' in text and 'Summary of displaced coordinates' in text
    assert 'Displaced point' not in text
    assert read_frames(dst)[0].displaced


def cfour1_output(path, tables=1, reference=True):
    """A synthetic CFOUR 1.x layout: geometry tables without the QCOMP title, after the
    table printed under `@SYMMETRY-I, Reference coordinates` (scaled, so that it is a
    different geometry). The rows are those of the first table of the 2.x fixture."""
    lines = OPT.read_text().splitlines()
    head = next(i for i, ln in enumerate(lines) if 'QCOMP' in ln)
    last = next(i for i in range(head + 5, len(lines)) if set(lines[i].strip()) == {'-'})
    table = lines[head + 1:last + 1]
    ref = list(table)
    for k in range(4, len(ref) - 1):
        sym, z, x, y, zz = ref[k].split()
        ref[k] = (f'     {sym}   {z}   {1.1 * float(x):.8f}  {1.1 * float(y):.8f}'
                  f'  {1.1 * float(zz):.8f}')
    out = [lines[0], '                       Version 1.2']
    if reference:
        out += [' @SYMMETRY-I, Reference coordinates used for subgroup specification.'] + ref
    for _ in range(tables):
        out += ['   Rotational constants (in MHz): ', '   1.0  2.0  3.0'] + table
    out += ['  The final electronic energy is       -152.0 a.u.']
    path.write_text('\n'.join(out) + '\n')
    return path


def test_cfour_1x_output_without_qcomp_titles_is_read(tmp_path):
    p = cfour1_output(tmp_path / 'one.out')
    frames, msgs = caught(read_frames, p)
    ref = read_geometry(OPT, frame=0)
    assert len(frames) == 1 and msgs == [] and frames[0].format == 'cfour'
    assert frames[0].symbols == ref.symbols and np.array_equal(frames[0].coords, ref.coords)
    assert not frames[0].displaced
    assert np.allclose(constants(p), constants(OPT, frame=0), rtol=0, atol=0)


def test_cfour_1x_reference_coordinates_table_is_not_a_frame(tmp_path):
    with_ref = cfour1_output(tmp_path / 'ref.out', tables=2)
    without = cfour1_output(tmp_path / 'noref.out', tables=2, reference=False)
    a, b = read_frames(with_ref), read_frames(without)
    assert len(a) == len(b) == 2
    assert all(np.array_equal(x.coords, y.coords) for x, y in zip(a, b))
    g, msgs = caught(read_geometry, with_ref)
    assert g.frame == 1 and any('no convergence marker' in m for m in msgs)


def test_cfour_2x_reads_one_frame_per_qcomp_table():
    assert len(read_frames(OPT)) == 11
    lines = OPT.read_text().splitlines()
    assert sum(ln.split() == ['Z-matrix', 'Atomic', 'Coordinates', '(in', 'bohr)']
               for ln in lines) == 11


def test_trim_keeps_cfour_1x_tables_but_not_the_reference_table(tmp_path):
    trim = load_trim()
    src = cfour1_output(tmp_path / 'src.out', tables=2)
    dst = tmp_path / 'dst.out'
    assert trim.main([str(src), str(dst), '--format', 'cfour']) == 0
    text = dst.read_text()
    assert text.count('Coordinates (in bohr)') == 2 and 'Reference coordinates' not in text
    assert len(read_frames(dst)) == 2
    assert trim.main([str(src), str(dst), '--format', 'cfour', '--blocks', '-1']) == 0
    assert len(read_frames(dst)) == 1


def test_cfour_1x_masses_read_from_zmat_are_reported_as_ignored(tmp_path):
    p = cfour1_output(tmp_path / 'm.out')
    _, msgs = caught(read_geometry, p)
    assert msgs == []
    p.write_text(p.read_text().replace('Version 1.2', 'Version 1.2\n  read masses from ZMAT file '))
    _, msgs = caught(read_geometry, p)
    assert len(msgs) == 1 and 'read masses from the ZMAT file' in msgs[0]
    assert 'does not print them' in msgs[0]


def test_massless_atom_is_dropped_like_a_ghost():
    # %isotopes counts real atoms only, so the 0 meant for the dummy landed on the first
    # H: CFOUR keeps that atom in the table but gives it no mass.
    g, msgs = caught(read_geometry, MASSLESS)
    assert g.symbols == ('O', 'C', 'H') and g.dropped == ((2, 'X'), (3, 'H'))
    assert any('mass 0 to H (atom 3)' in m for m in msgs)
    assert any('X (atom 2), H (atom 3)' in m for m in msgs)
    assert any('13C to atom 1; 2H to atom 2' in m and 'a mass of 0' not in m for m in msgs)
    ratio = constants(MASSLESS, isotopes={1: 13, 2: 2}) / printed_mhz(MASSLESS, 0)
    assert np.all(abs(ratio - 1) < 2e-6)
