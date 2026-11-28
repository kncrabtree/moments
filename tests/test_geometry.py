"""Atom identifiers, the xyz/allxyz reader and the Geometry record."""
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pytest

from rotmoments import (Atom, GeometryError, GeometryWarning, read_frames,
                        read_geometry, readjmol)
from rotmoments.elements import parse_atom_token

ROOT = Path(__file__).resolve().parents[1]
# Reader fixtures (multi-frame files, ORCA ghosts) are beyond readjmol by
# design, so the bit-for-bit comparison covers every other tracked xyz.
READER_FIXTURES = 'tests/data/inputs/'
TRACKED_XYZ = sorted(f for f in subprocess.run(
    ['git', 'ls-files', '*.xyz'], cwd=ROOT, capture_output=True, text=True, check=True
).stdout.split() if not f.startswith(READER_FIXTURES))

WATER = ['O 0.0 0.0 0.1173', 'H 0.0 0.7572 -0.4692', 'H 0.0 -0.7572 -0.4692']


def write(tmp_path, text, name='t.xyz'):
    p = tmp_path / name
    p.write_text(text)
    return str(p)


def frame_text(atoms, comment='c'):
    return '\n'.join([str(len(atoms)), comment, *atoms]) + '\n'


@pytest.mark.parametrize('rel', TRACKED_XYZ)
def test_matches_readjmol_bit_for_bit(rel):
    path = str(ROOT / rel)
    name, atoms, _, coords = readjmol(path)
    g = read_geometry(path)
    assert g.name == name
    assert g.symbols == tuple(a.symbol for a in atoms)
    assert g.mass_numbers == tuple(a.mass_number if a.special_isotope else None for a in atoms)
    assert np.array_equal(g.coords, coords)
    assert g.units == 'angstrom' and g.format == 'xyz' and g.nframes == 1 and g.frame == 0


def test_tracked_xyz_found():
    assert TRACKED_XYZ


@pytest.mark.parametrize('token,expect', [
    ('c', ('C', None)), ('CL', ('Cl', None)), ('cl', ('Cl', None)), ('Xe', ('Xe', None)),
    ('6', ('C', None)), ('06', ('C', None)), ('118', ('Og', None)),
    ('D', ('H', 2)), ('t', ('H', 3)),
    ('13C', ('C', 13)), ('2H', ('H', 2)), ('18o', ('O', 18)), ('37CL', ('Cl', 37)),
])
def test_parse_atom_token(token, expect):
    assert parse_atom_token(token) == expect


@pytest.mark.parametrize('token,fragment', [
    ('C13', 'ambiguous'), ('C1', 'ambiguous'), ('H12', 'ambiguous'),
    ('0', 'outside 1-118'), ('119', 'outside 1-118'),
    ('Bq', 'unknown atom identifier'), ('Q', 'unknown'), ('Gh', 'unknown'),
    ('99C', 'valid mass numbers'), ('2D', 'unknown'), ('-1', 'unknown'),
])
def test_parse_atom_token_errors(token, fragment):
    with pytest.raises(ValueError, match=fragment):
        parse_atom_token(token)


def test_ambiguous_message_suggests_fix():
    with pytest.raises(ValueError, match=r"Write 13C, or give the mass number in column 5"):
        parse_atom_token('C13')


def test_labels_equal_column5(tmp_path):
    lab = write(tmp_path, frame_text(['D 0 0 0', '13C 1 0 0', 'o 0 1 0']), 'a.xyz')
    col = write(tmp_path, frame_text(['H 0 0 0 2', 'C 1 0 0 13', 'O 0 1 0']), 'b.xyz')
    a, b = read_geometry(lab), read_geometry(col)
    assert a.symbols == b.symbols == ('H', 'C', 'O')
    assert a.mass_numbers == b.mass_numbers == (2, 13, None)
    for x, y in zip(a.atoms(), b.atoms()):
        assert (x.symbol, x.mass_number, x.special_isotope, x.label, x.mass) == \
               (y.symbol, y.mass_number, y.special_isotope, y.label, y.mass)
    assert a.atoms()[0].special_isotope and isinstance(a.atoms()[0], Atom)


def test_label_agreeing_with_column5(tmp_path):
    p = write(tmp_path, frame_text(['13C 0 0 0 13', 'D 1 0 0 2', 'H 0 1 0']))
    assert read_geometry(p).mass_numbers == (13, 2, None)


def test_label_conflicting_with_column5(tmp_path):
    p = write(tmp_path, frame_text(['13C 0 0 0 12', 'H 1 0 0', 'H 0 1 0']))
    with pytest.raises(GeometryError, match=r"t\.xyz:3: '13C' conflicts with mass number 12") as e:
        read_geometry(p)
    assert e.value.line == 3 and e.value.path == p


def test_trailing_digit_label_rejected(tmp_path):
    p = write(tmp_path, frame_text(['C13 0 0 0', 'H 1 0 0', 'H 0 1 0']))
    with pytest.raises(GeometryError, match='ambiguous'):
        read_geometry(p)


def test_invalid_mass_number_in_column5(tmp_path):
    p = write(tmp_path, frame_text(['H 0 0 0 99', 'H 1 0 0']))
    with pytest.raises(GeometryError, match='no isotope with mass number 99'):
        read_geometry(p)


def test_atomic_number_identifiers(tmp_path):
    p = write(tmp_path, frame_text(['8 0 0 0', '1 1 0 0', '01 0 1 0']))
    assert read_geometry(p).symbols == ('O', 'H', 'H')


def test_dummies_dropped(tmp_path):
    p = write(tmp_path, frame_text(['X 0 0 0', *WATER[:2], 'xx 5 5 5', 'x 1 1 1']))
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        g = read_geometry(p)
    assert g.symbols == ('O', 'H')
    assert g.dropped == ((0, 'X'), (3, 'xx'), (4, 'x'))
    assert g.coords.shape == (2, 3)


def test_orca_ghost_dropped_with_warning(tmp_path):
    p = write(tmp_path, frame_text(['O 0 0 0', 'H : 1 0 0', 'H 0 1 0', 'XX : 3 3 3']))
    with pytest.warns(GeometryWarning, match=r'ghost atoms removed: H \(atom 1, line 4\)'):
        g = read_geometry(p)
    assert g.symbols == ('O', 'H')
    assert np.array_equal(g.coords, [[0, 0, 0], [0, 1, 0]])
    assert g.dropped == ((1, 'H'), (3, 'XX'))


def test_name_rules(tmp_path):
    named = write(tmp_path, frame_text(WATER, ' my water '), 'n.xyz')
    blank = write(tmp_path, frame_text(WATER, ''), 'blank.xyz')
    assert read_geometry(named).name == 'my water'
    assert read_geometry(blank).name == 'blank'


def test_trailing_blank_lines(tmp_path):
    p = write(tmp_path, frame_text(WATER) + '\n\n  \n')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        g = read_geometry(p)
    assert g.natoms == 3 and g.nframes == 1


def test_coords_read_only_and_frozen(tmp_path):
    g = read_geometry(write(tmp_path, frame_text(WATER)))
    with pytest.raises(ValueError):
        g.coords[0, 0] = 1.0
    with pytest.raises(AttributeError):
        g.name = 'x'


def multi(tmp_path, sep='', name='m.xyz', nframes=3):
    parts = []
    for k in range(nframes):
        atoms = [f'O 0 0 {0.1 * k}', 'H 0 0.75 -0.47', 'H 0 -0.75 -0.47']
        parts.append(frame_text(atoms, f'E {-76 - k}'))
    return write(tmp_path, sep.join(parts), name)


@pytest.mark.parametrize('sep', ['', '>\n'])
def test_multiframe(tmp_path, sep):
    p = multi(tmp_path, sep)
    frames = read_frames(p)
    assert [f.frame for f in frames] == [0, 1, 2]
    assert all(f.nframes == 3 and f.name == 'm' for f in frames)
    assert [f.coords[0, 2] for f in frames] == [0.0, 0.1, 0.2]


def test_default_is_last_frame_with_note(tmp_path):
    p = multi(tmp_path)
    with pytest.warns(GeometryWarning, match=r'has 3 frames; using the last \(frame 2\)'):
        g = read_geometry(p)
    assert g.frame == 2 and g.coords[0, 2] == 0.2


def test_single_frame_has_no_note(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        read_geometry(write(tmp_path, frame_text(WATER)))


@pytest.mark.parametrize('frame,expect', [(0, 0.0), (1, 0.1), (-1, 0.2), (-3, 0.0)])
def test_frame_selection(tmp_path, frame, expect):
    g = read_geometry(multi(tmp_path), frame=frame)
    assert g.coords[0, 2] == expect


@pytest.mark.parametrize('frame', [3, -4, 9])
def test_frame_out_of_range(tmp_path, frame):
    with pytest.raises(GeometryError,
                       match=rf'frame {frame} requested but the file has 3 frames \(0-2\)'):
        read_geometry(multi(tmp_path), frame=frame)


def test_allxyz_equals_per_step_files(tmp_path):
    steps = [frame_text([f'O 0 0 {0.1 * k:.6f}', 'H 0 0.750000 -0.470000',
                         'H 0 -0.750000 -0.470000'],
                        f'Coordinates from ORCA-job w Relaxed Surface Scan Step {k + 1}')
             for k in range(3)]
    allxyz = read_frames(write(tmp_path, '>\n'.join(steps), 'scan.allxyz'))
    assert len(allxyz) == 3
    for k, s in enumerate(steps):
        one = read_geometry(write(tmp_path, s, f'step{k}.xyz'))
        assert np.array_equal(allxyz[k].coords, one.coords)
        assert allxyz[k].symbols == one.symbols


def test_single_frame_orca_name_is_comment_line(tmp_path):
    p = write(tmp_path, frame_text(WATER, 'Coordinates from ORCA-job foo E -76.0'), 'foo.xyz')
    assert read_geometry(p).name == 'Coordinates from ORCA-job foo E -76.0'


def test_legacy_fallback_count_too_large(tmp_path):
    p = write(tmp_path, '5\nname\n' + '\n'.join(WATER) + '\n')
    with pytest.warns(GeometryWarning, match='count line is missing or disagrees'):
        g = read_geometry(p)
    assert g.natoms == 3 and g.name == 'name'


def test_legacy_fallback_count_too_small(tmp_path):
    p = write(tmp_path, '2\nname\n' + '\n'.join(WATER) + '\n')
    with pytest.warns(GeometryWarning, match='disagrees'):
        g = read_geometry(p)
    assert g.natoms == 3


def test_legacy_fallback_missing_count(tmp_path):
    p = write(tmp_path, 'name\n' + '\n'.join(WATER) + '\n')
    with pytest.warns(GeometryWarning):
        g = read_geometry(p)
    assert g.symbols == ('H', 'H')
    assert g.name == WATER[0]


def test_bad_count_in_multiframe_reports_strict_error(tmp_path):
    p = write(tmp_path, frame_text(WATER) + '9\nc\n' + '\n'.join(WATER) + '\n'
              + frame_text(WATER))
    with pytest.raises(GeometryError,
                       match=r't\.xyz:6: frame 1 declares 9 atoms but 8 atom lines follow'):
        read_geometry(p)


@pytest.mark.parametrize('sep', ['', '>\n'])
def test_truncated_last_frame_is_skipped(tmp_path, sep):
    full = multi(tmp_path, sep, nframes=2)
    cut = Path(full).read_text() + sep + '3\nE cut\nO 0 0 0.2\nH 0 0.75\n'
    p = write(tmp_path, cut, 'cut.xyz')
    with pytest.warns(GeometryWarning, match=r'cut\.xyz:\d+: the last frame declares 3 atoms '
                                             r'but only 2 atom lines follow; it was skipped, '
                                             r'leaving 2 frames'):
        frames = read_frames(p)
    assert [f.frame for f in frames] == [0, 1] and all(f.nframes == 2 for f in frames)
    with pytest.warns(GeometryWarning):
        g = read_geometry(p, frame=-1)
    assert g.coords[0, 2] == 0.1


def test_truncated_last_frame_with_only_its_count_line(tmp_path):
    p = write(tmp_path, frame_text(WATER) + '3\n', 'cut.xyz')
    with pytest.warns(GeometryWarning, match='only 0 atom lines follow'):
        frames = read_frames(p)
    assert len(frames) == 1


def test_unreadable_atom_line(tmp_path):
    p = write(tmp_path, '3\nc\nO 0 0 0\nH 0.0 0.0\nH 1 1 1\n')
    with pytest.raises(GeometryError,
                       match=r"t\.xyz:4: expected 'symbol x y z \[mass number\]', got 'H 0\.0 0\.0'"):
        read_geometry(p)


def test_nonnumeric_coordinate(tmp_path):
    p = write(tmp_path, '2\nc\nO 0 0 0\nH a b c\n')
    with pytest.raises(GeometryError, match=r't\.xyz:4:'):
        read_geometry(p)


def test_unknown_identifier_located(tmp_path):
    p = write(tmp_path, '2\nc\nO 0 0 0\nBq 1 0 0\n')
    with pytest.raises(GeometryError, match=r"t\.xyz:4: unknown atom identifier 'Bq'"):
        read_geometry(p)


def test_six_token_lines_ignore_extra_columns(tmp_path):
    p = write(tmp_path, '2\nc\nH 0 0 0 1 2\nH 1 0 0 1 2\n')
    assert read_geometry(p).mass_numbers == (None, None)


def test_empty_and_all_dummy_files(tmp_path):
    with pytest.raises(GeometryError, match='no geometry found'):
        read_geometry(write(tmp_path, '', 'e.xyz'))
    with pytest.raises(GeometryError, match='no atoms'):
        read_geometry(write(tmp_path, '1\nc\nX 0 0 0\n', 'x.xyz'))


def test_missing_file(tmp_path):
    with pytest.raises(GeometryError, match='cannot read file'):
        read_geometry(str(tmp_path / 'nope.xyz'))


def test_units_keyword(tmp_path):
    p = write(tmp_path, frame_text(WATER))
    assert read_geometry(p, units='bohr').units == 'bohr'
    with pytest.raises(ValueError, match='units'):
        read_geometry(p, units='nm')


def test_format_detection(tmp_path):
    odd = write(tmp_path, frame_text(WATER), 'geom.dat')
    assert read_geometry(odd).format == 'xyz'
    assert read_geometry(odd, input_format='xyz').format == 'xyz'
    assert read_geometry(odd, input_format='auto').format == 'xyz'
    assert read_geometry(write(tmp_path, frame_text(WATER), 'a.allxyz')).format == 'xyz'
    with pytest.raises(GeometryError, match='cannot tell the format'):
        read_geometry(write(tmp_path, 'hello\nworld\n', 'junk.dat'))
    with pytest.raises(ValueError, match='input_format'):
        read_geometry(odd, input_format='molden')


@pytest.mark.parametrize('fmt', ['gaussian', 'fchk'])
def test_other_formats_not_yet_supported(tmp_path, fmt):
    p = write(tmp_path, frame_text(WATER))
    with pytest.raises(GeometryError, match=f'{fmt} input is not supported yet'):
        read_geometry(p, input_format=fmt)


def test_sniffed_program_outputs_not_yet_supported(tmp_path):
    gau = write(tmp_path, ' Entering Gaussian System, Link 0=g16\n', 'job.log')
    fchk = write(tmp_path, 'title\nNumber of atoms                          I                3\n',
                 'job.fchk')
    for p, fmt in ((gau, 'gaussian'), (fchk, 'fchk')):
        with pytest.raises(GeometryError, match=f'{fmt} input is not supported yet'):
            read_geometry(p)


def test_one_based_frame_numbers_in_messages(tmp_path):
    p = multi(tmp_path)
    with pytest.warns(GeometryWarning, match=r'using the last \(frame 3\)'):
        read_geometry(p, one_based=True)
    with pytest.raises(GeometryError,
                       match=r'frame 4 requested but the file has 3 frames \(1-3\)'):
        read_geometry(p, frame=3, one_based=True)
    with pytest.raises(GeometryError, match=r'frame -4 requested .* \(1-3\)'):
        read_geometry(p, frame=-4, one_based=True)
