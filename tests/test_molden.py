"""Molden reader (CFOUR MOLDEN, ORCA orca_2mkl, Molden) and its fixtures."""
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
BOHR = 0.529177210544
DVB = INPUTS / 'molden-dvb.molden'
CF_MOLDEN = INPUTS / 'cfour-acetaldehyde.molden'
CF_OUT = INPUTS / 'cfour-acetaldehyde-opt.out'
CF_JMOL = INPUTS / 'cfour-acetaldehyde.jmolplot'
CF_GHOST = INPUTS / 'cfour-ghost.molden'
CF_GHOST_OUT = INPUTS / 'cfour-ghost.out'
FINDIF = INPUTS / 'cfour-findif.molden'
MASSLESS = INPUTS / 'cfour-massless.molden'
MASSLESS_OUT = INPUTS / 'cfour-massless.out'
NH3_FINDIF = INPUTS / 'cfour-nh3-findif.molden'
EXACT = INPUTS / 'cfour-exact.molden'
ORCA_GHOST = INPUTS / 'orca-ghost.molden'
ORCA_GHOST_OUT = INPUTS / 'orca-ghost.out'
ECP = INPUTS / 'orca-ecp.molden'


def constants(source, **kw):
    result, _ = caught(compute, source, **kw)
    v = to_record(result).values
    return np.array([v['A'], v['B'], v['C']])


def caught(fn, *args, **kw):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        out = fn(*args, **kw)
    return out, [str(x.message) for x in w if issubclass(x.category, GeometryWarning)]


def angstrom(g):
    return g.coords * (BOHR if g.units == 'bohr' else 1.0)


def molden(tmp_path, body, name='t.molden'):
    p = tmp_path / name
    p.write_text('[Molden Format]\n' + body)
    return p


def test_dvb_atoms_angs_and_fr_coord_agree():
    frames, msgs = caught(read_frames, DVB)
    assert msgs == [] and len(frames) == 2
    assert [f.units for f in frames] == ['angstrom', 'bohr']
    assert frames[0].symbols == frames[1].symbols and frames[0].natoms == 20
    assert np.allclose(angstrom(frames[0]), angstrom(frames[1]), rtol=0, atol=1e-6)
    g, msgs = caught(read_geometry, DVB)
    assert msgs == [] and (g.format, g.frame, g.nframes, g.name) == ('molden', 1, 2, 'molden-dvb')
    assert g.mass_numbers == (None,) * 20 and g.converged_frame is None


def test_cfour_molden_matches_the_output_and_jmolplot():
    g, msgs = caught(read_geometry, CF_MOLDEN)
    assert len(msgs) == 1 and 'no [FR-COORD]' in msgs[0]
    assert g.nframes == 1 and g.units == 'bohr' and g.program == 'CFOUR'
    out, _ = caught(read_geometry, CF_OUT)
    assert g.symbols == out.symbols
    assert np.allclose(angstrom(g), angstrom(out), rtol=0, atol=2e-7)
    jm, _ = caught(read_geometry, CF_JMOL)
    assert np.allclose(angstrom(g), jm.coords, rtol=0, atol=2e-7)
    assert np.allclose(constants(CF_MOLDEN), constants(CF_JMOL), rtol=5e-7, atol=0)
    assert np.allclose(constants(CF_MOLDEN), constants(CF_OUT), rtol=5e-7, atol=0)


def test_cfour_ghost_is_dropped_from_molden():
    g, msgs = caught(read_geometry, CF_GHOST)
    assert g.symbols == ('C', 'C', 'O', 'H', 'H', 'H', 'H') and g.dropped == ((7, 'GH'),)
    assert len(msgs) == 2 and 'no [FR-COORD]' in msgs[0]
    assert 'GH (atom 7)' in msgs[1] and "Molden file's numbering" in msgs[1]
    out, _ = caught(read_geometry, CF_GHOST_OUT)
    assert np.allclose(angstrom(g), angstrom(out), rtol=0, atol=2e-7)


def test_findif_molden_defaults_to_the_reference_geometry():
    frames, msgs = caught(read_frames, FINDIF)
    assert len(frames) == 2 and msgs == []
    g, msgs = caught(read_geometry, FINDIF)
    assert g.frame == 1 and len(msgs) == 1
    assert 'interatomic distances differ by up to 0.00015 A' in msgs[0]
    assert 'CFOUR VIB=FINDIF' in msgs[0] and 'using [FR-COORD]' in msgs[0]
    first, msgs = caught(read_geometry, FINDIF, frame=0)
    assert first.frame == 0 and msgs == []
    exact, msgs = caught(read_frames, EXACT)
    assert msgs == [] and np.array_equal(exact[0].coords, exact[1].coords)
    assert np.allclose(g.coords, exact[0].coords, rtol=0, atol=1e-9)
    # The displaced [Atoms] geometry is not planar.
    assert abs(frames[0].coords[0, 2]) > 1e-5 and frames[1].coords[0, 2] == 0.0


def test_findif_molden_in_another_orientation_warns_with_the_invariant_difference():
    frames = read_frames(NH3_FINDIF)
    # The two sections hold the molecule in different orientations, so a
    # coordinate comparison would see bohr-sized differences.
    assert np.abs(frames[0].coords - frames[1].coords).max() > 1.0
    g, msgs = caught(read_geometry, NH3_FINDIF)
    assert g.frame == 1 and len(msgs) == 1 and 'up to 0.00016 A' in msgs[0]
    assert caught(read_geometry, NH3_FINDIF, frame=0)[1] == []


def test_unit_error_between_atoms_and_fr_coord_raises_unless_a_frame_is_chosen(tmp_path):
    body = ('[Atoms] Angs\nO 1 8 0 0 0\nH 2 1 0 0 1\nH 3 1 0 1 0\n'
            '[FR-COORD]\nO 0 0 0\nH 0 0 1\nH 0 1 0\n')
    p = molden(tmp_path, body)
    with pytest.raises(GeometryError, match=r'differ by up to 0\.67 A') as e:
        read_geometry(p)
    msg = str(e.value)
    assert '--frame' in msg and 'frame 0 is [Atoms], frame 1 is [FR-COORD]' in msg
    assert 'CFOUR' not in msg
    with pytest.raises(GeometryError, match='frame 1 is .Atoms., frame 2 is .FR-COORD.'):
        read_geometry(p, one_based=True)
    assert read_geometry(p, frame=0).units == 'angstrom'
    assert read_geometry(p, frame=1).units == 'bohr'
    assert len(read_frames(p)) == 2
    cfour = tmp_path / 'c.molden'
    cfour.write_text('[Molden Format]\n[ATOMS] AU\nO 1 8 0 0 0\nH 2 1 0 0 1\nH 3 1 0 1 0\n'
                     '[Molden Format]\n[FR-COORD]\nO 0 0 0\nH 0 0 2\nH 0 2 0\n')
    with pytest.raises(GeometryError, match='CFOUR VIB=FINDIF leaves'):
        read_geometry(cfour)


def test_orca_ghost_and_dummy_labels_are_dropped():
    g, msgs = caught(read_geometry, ORCA_GHOST)
    assert g.symbols == ('O', 'H', 'H')
    assert g.dropped == ((1, 'Bq'), (4, 'XX'))
    assert len(msgs) == 1 and 'Bq (atom 1)' in msgs[0] and 'XX (atom 4)' in msgs[0]
    out, _ = caught(read_geometry, ORCA_GHOST_OUT)
    assert out.symbols == g.symbols
    assert np.allclose(angstrom(g), out.coords, rtol=0, atol=1e-6)


def test_ecp_file_reads_the_true_element():
    g, msgs = caught(read_geometry, ECP)
    assert msgs == [] and g.symbols == ('I', 'H')
    assert np.allclose(angstrom(g)[1], [0, 0, 3.0424590756 * BOHR])


def test_detected_by_content_and_extension(tmp_path):
    for p in (DVB, CF_MOLDEN, FINDIF, ORCA_GHOST, ECP):
        assert detect_format(p) == 'molden'
    (tmp_path / 'MOLDEN').write_text(CF_MOLDEN.read_text())
    assert detect_format(tmp_path / 'MOLDEN') == 'molden'


@pytest.mark.parametrize('arg', ['AU', '(AU)', 'au', '(Angs)', 'Angs', 'angstrom'])
def test_unit_headers(tmp_path, arg):
    p = molden(tmp_path, f'[Atoms] {arg}\nO 1 8 0 0 0\nH 2 1 0 0 1\n')
    g = read_geometry(p)
    assert g.units == ('bohr' if arg.strip('()').lower() == 'au' else 'angstrom')
    assert g.symbols == ('O', 'H')


@pytest.mark.parametrize('arg', ['', 'bohr', '(Bohr)', 'nm'])
def test_bad_unit_headers_raise(tmp_path, arg):
    p = molden(tmp_path, f'[Atoms] {arg}\nO 1 8 0 0 0\n')
    with pytest.raises(GeometryError, match='unit'):
        read_geometry(p)


def test_label_naming_another_element_raises(tmp_path):
    p = molden(tmp_path, '[Atoms] AU\nMo 1 14 0 0 0\nH 2 1 0 0 1\n')
    with pytest.raises(GeometryError, match=r"t\.molden:3: label 'Mo' names Mo but the atomic number is 14"):
        read_geometry(p)


def test_decorated_labels_and_uppercase_symbols(tmp_path):
    p = molden(tmp_path, '[Atoms] AU\nCL12 1 17 0 0 0\nC1 2 6 0 0 3\nCo 3 27 0 0 6\nH 4 1 0 0 8\n')
    assert read_geometry(p).symbols == ('Cl', 'C', 'Co', 'H')


def test_z_beyond_the_table_raises(tmp_path):
    p = molden(tmp_path, '[Atoms] AU\nC 1 500 0 0 0\n')
    with pytest.raises(GeometryError, match='atomic number 500'):
        read_geometry(p)


def test_gh_and_high_z_are_ghosts(tmp_path):
    p = molden(tmp_path, '[Atoms] AU\nO 1 8 0 0 0\nGH 2 999 0 0 5\nH 3 998 0 0 7\nH 4 1 0 0 1\n')
    g, msgs = caught(read_geometry, p)
    assert g.symbols == ('O', 'H') and g.dropped == ((1, 'GH'), (2, 'H'))
    assert len(msgs) == 1


def test_geometries_trajectory_raises(tmp_path):
    p = molden(tmp_path, '[Atoms] AU\nO 1 8 0 0 0\n[GEOMETRIES] XYZ\n 1\n\nO 0 0 0\n')
    with pytest.raises(GeometryError, match=r'\[GEOMETRIES\] trajectories are not supported'):
        read_geometry(p)


def test_zero_or_two_atoms_sections_raise(tmp_path):
    with pytest.raises(GeometryError, match=r'exactly one \[Atoms\] section, found 0'):
        read_geometry(molden(tmp_path, '[GTO]\n'))
    with pytest.raises(GeometryError, match=r'exactly one \[Atoms\] section, found 2'):
        read_geometry(molden(tmp_path, '[Atoms] AU\nO 1 8 0 0 0\n[Atoms] AU\nO 1 8 0 0 0\n'))


def test_fr_coord_mismatch_raises(tmp_path):
    base = '[Atoms] AU\nO 1 8 0 0 0\nH 2 1 0 0 1\n'
    with pytest.raises(GeometryError, match=r'\[FR-COORD\] holds 1 atoms'):
        read_geometry(molden(tmp_path, base + '[FR-COORD]\nO 0 0 0\n'))
    with pytest.raises(GeometryError, match=r'\[FR-COORD\] holds 2 atoms \(O C\)'):
        read_geometry(molden(tmp_path, base + '[FR-COORD]\nO 0 0 0\nC 0 0 1\n'))


def test_fr_coord_applies_ghost_rules_and_its_difference_is_reported(tmp_path):
    body = ('[Atoms] AU\nO 1 8 0 0 0\nBq 2 1 3 3 3\nH 3 1 0 0 1\n'
            '[FR-COORD]\nO 0 0 0\nBq 3 3 3\nH 0 0 1.0001\n')
    p = molden(tmp_path, body)
    frames, msgs = caught(read_frames, p)
    assert frames[1].symbols == ('O', 'H') and frames[1].dropped == ((1, 'Bq'),)
    assert not any('geometries differ' in m for m in msgs)
    _, msgs = caught(read_geometry, p)
    diff = [m for m in msgs if 'geometries differ' in m]
    assert len(diff) == 1 and 'up to 5.3e-05 A' in diff[0] and 'CFOUR' not in diff[0]


def test_malformed_row_raises(tmp_path):
    with pytest.raises(GeometryError, match=r't\.molden:3: expected'):
        read_geometry(molden(tmp_path, '[Atoms] AU\nO 1 8 0 0\n'))


def test_bohr_flag_is_rejected():
    with pytest.raises(ValueError, match='applies only to xyz'):
        read_geometry(DVB, units='bohr')


def test_cli_end_to_end(tmp_path):
    p = tmp_path / 'acet.molden'
    p.write_text(CF_MOLDEN.read_text())
    proc = subprocess.run([sys.executable, str(ROOT / 'moments.py'), str(p), '-r', '1,4,5,6',
                           '-s', '-q'], cwd=tmp_path, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    table = read_csv(tmp_path / 'acet-moments.csv')
    assert table.metadata['input_format'] == 'molden' and table.metadata['input_frame'] == 0
    assert abs(table.values['A'] / constants(p)[0] - 1) < 1e-12


def load_trim():
    spec = importlib.util.spec_from_file_location('trim', ROOT / 'tools' / 'fixtures' / 'trim.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_trim_keeps_section_headers_and_geometry_rows_only(tmp_path):
    trim = load_trim()
    src = tmp_path / 'MOLDEN'
    src.write_text('[Molden Format]\n[Title]\n title line\n[Atoms] AU\nO 1 8 0 0 0\n[GTO]\n'
                   '  1 0\ns 3 1.0\n 1.0 2.0\n[MO]\n Sym= 1a\n Ene= -1.0\n[FR-COORD]\nO 0 0 0\n')
    dst = tmp_path / 'dst.molden'
    assert trim.main([str(src), str(dst), '--format', 'molden']) == 0
    assert dst.read_text().splitlines() == [
        '[Molden Format]', '[Title]', ' title line', '[Atoms] AU', 'O 1 8 0 0 0', '[GTO]', '[MO]',
        '[FR-COORD]', 'O 0 0 0']
    with pytest.raises(SystemExit, match='blocks'):
        trim.main([str(src), str(dst), '--format', 'molden', '--blocks', '0'])


def test_trim_refuses_a_leaking_molden_title(tmp_path):
    trim = load_trim()
    src = tmp_path / 'MOLDEN'
    src.write_text('[Molden Format]\n[Title]\n /home/someone/job/run\n[Atoms] AU\nO 1 8 0 0 0\n')
    with pytest.raises(SystemExit, match='still contains'):
        trim.main([str(src), str(tmp_path / 'dst'), '--format', 'molden'])


def test_cfour_molden_without_fr_coord_always_warns():
    for kw in ({}, {'frame': 0}):
        _, msgs = caught(read_geometry, CF_MOLDEN, **kw)
        assert len(msgs) == 1 and 'finite-difference' in msgs[0] and 'JMOLplot' in msgs[0]
    _, msgs = caught(read_frames, CF_MOLDEN)
    assert len(msgs) == 1 and 'CFOUR Molden file' in msgs[0]


def test_cfour_molden_with_fr_coord_does_not_get_that_warning():
    _, msgs = caught(read_geometry, EXACT)
    assert msgs == []
    _, msgs = caught(read_frames, FINDIF)
    assert not any('no [FR-COORD]' in m for m in msgs)


def test_cfour_signature_needs_the_whole_layout(tmp_path):
    body = '[ATOMS] AU\nO 1 8 0 0 0\nH 2 1 0 0 1.8\n'
    cfour = tmp_path / 'c.molden'
    cfour.write_text('[Molden Format]\n' + body + '[Molden Format]\n[GTO]\n')
    g, msgs = caught(read_geometry, cfour)
    assert len(msgs) == 1 and g.program == 'CFOUR'
    cases = {'one header': '[Molden Format]\n' + body,
             'title': '[Molden Format]\n[Title]\nx\n' + body + '[Molden Format]\n',
             'mixed case': '[Molden Format]\n[Atoms] AU\nO 1 8 0 0 0\nH 2 1 0 0 1.8\n'
                           '[Molden Format]\n'}
    for name, text in cases.items():
        p = tmp_path / f'{name.replace(" ", "")}.molden'
        p.write_text(text)
        g, msgs = caught(read_geometry, p)
        assert msgs == [] and g.program is None, name


def test_massless_atom_missing_from_fr_coord_is_paired_and_dropped():
    frames, msgs = caught(read_frames, MASSLESS)
    assert [f.symbols for f in frames] == [('O', 'C', 'H')] * 2
    assert frames[0].dropped == ((2, 'H'),) and frames[1].dropped == ()
    assert len([m for m in msgs if 'mass 0' in m]) == 1 and 'H (atom 2)' in msgs[0]
    g, msgs = caught(read_geometry, MASSLESS)
    assert g.frame == 1 and not any('differ' in m for m in msgs)
    out, _ = caught(read_geometry, MASSLESS_OUT)
    assert g.symbols == out.symbols
    assert np.allclose(angstrom(g), angstrom(out), rtol=0, atol=2e-7)
    iso = {1: 13, 2: 2}
    assert np.allclose(constants(MASSLESS, isotopes=iso), constants(MASSLESS_OUT, isotopes=iso),
                       rtol=1e-6, atol=0)


def test_massless_pairing_ignores_the_orientation_of_fr_coord(tmp_path):
    lines = MASSLESS.read_text().splitlines()
    k = lines.index(' [FR-COORD]')
    for i in range(k + 1, k + 4):
        sym, x, y, z = lines[i].split()
        lines[i] = f'{sym} {-float(y)} {float(x)} {z}'
    p = tmp_path / 'rot.molden'
    p.write_text('\n'.join(lines) + '\n')
    frames, _ = caught(read_frames, p)
    assert frames[0].symbols == ('O', 'C', 'H') and frames[0].dropped == ((2, 'H'),)


def test_unpairable_atom_count_still_raises(tmp_path):
    lines = MASSLESS.read_text().splitlines()
    k = lines.index(' [FR-COORD]')
    lines[k + 3] = 'H 9.0 9.0 9.0'
    p = tmp_path / 'bad.molden'
    p.write_text('\n'.join(lines) + '\n')
    with pytest.raises(GeometryError, match=r'\[FR-COORD\] holds 3 atoms'):
        read_frames(p)
    plain = molden(tmp_path, '[Atoms] AU\nO 1 8 0 0 0\nH 2 1 0 0 1\nH 3 1 0 1 0\n'
                             '[FR-COORD]\nO 0 0 0\nH 0 0 1\n', 'plain.molden')
    with pytest.raises(GeometryError, match=r'\[FR-COORD\] holds 2 atoms'):
        read_frames(plain)
