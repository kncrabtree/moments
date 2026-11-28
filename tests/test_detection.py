"""Format detection, the shared ruled-table helper and xyz ghost labels."""
import numpy as np
import pytest

from rotmoments import GeometryError, GeometryWarning, read_geometry
from rotmoments.elements import is_ghost_token
from rotmoments.geometry import INPUT_FORMATS, _ruled_table, detect_format

CFOUR_BANNER = '     * CFOUR Coupled-Cluster techniques for Computational Chemistry *\n'


def write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return p


def test_new_formats_are_selectable():
    assert {'cfour', 'molden'} <= set(INPUT_FORMATS)


@pytest.mark.parametrize('name', ['out', 'job.log', 'job.out', 'output.dat'])
def test_cfour_banner_detected_by_content(tmp_path, name):
    p = write(tmp_path, name, '\n' * 3 + CFOUR_BANNER + 'more\n')
    assert detect_format(p) == 'cfour'


@pytest.mark.parametrize('name', ['MOLDEN', 'MOLDEN_NAT', 'x.molden.input', 'a.dat'])
def test_molden_header_detected_by_content(tmp_path, name):
    p = write(tmp_path, name, '\n[Molden Format]\n[Atoms] AU\n')
    assert detect_format(p) == 'molden'
    q = write(tmp_path, 'lower.' + name, '[molden format]  \n')
    assert detect_format(q) == 'molden'


def test_molden_extension(tmp_path):
    assert detect_format(write(tmp_path, 'a.molden', 'anything\n')) == 'molden'


def test_jmolplot_is_xyz(tmp_path):
    p = write(tmp_path, 'JMOLplot', '   2\n\nC 0.0 0.0 0.0\nO 0.0 0.0 1.2\n')
    assert detect_format(p) == 'xyz'


def test_molden_header_not_on_first_line_is_not_molden(tmp_path):
    p = write(tmp_path, 'f.dat', 'title\n[Molden Format]\n')
    with pytest.raises(GeometryError, match='matches no known format'):
        detect_format(p)


def test_cfour_and_xyz_content_together_is_ambiguous(tmp_path):
    p = write(tmp_path, 'f.dat', '3\n' + CFOUR_BANNER)
    with pytest.raises(GeometryError, match='matches several formats'):
        detect_format(p)


@pytest.mark.parametrize('token', ['GH', 'gh', 'Gx', 'Bq', 'BQ'])
def test_ghost_tokens(token):
    assert is_ghost_token(token)


@pytest.mark.parametrize('token', ['X', 'C', 'Ga', 'B', 'Be', 'Gd', 'H'])
def test_real_labels_are_not_ghost_tokens(token):
    assert not is_ghost_token(token)


@pytest.mark.parametrize('token', ['GH', 'gx', 'Bq'])
def test_xyz_ghost_labels_dropped_with_warning(tmp_path, token):
    p = write(tmp_path, 'g.xyz', f'3\nname\nO 0 0 0\nH 0 0 1\n{token} 5 5 5\n')
    with pytest.warns(GeometryWarning, match=rf'ghost atoms removed: {token} \(atom 2, line 5\)'):
        g = read_geometry(p)
    assert g.symbols == ('O', 'H')
    assert np.array_equal(g.coords, [[0, 0, 0], [0, 0, 1]])
    assert g.dropped == ((2, token),)


def test_xyz_ghost_between_atoms_shifts_later_indices(tmp_path):
    p = write(tmp_path, 'g.xyz', '3\nname\nO 0 0 0\nGH 5 5 5\nH 0 0 1\n')
    with pytest.warns(GeometryWarning, match='atom indices after them differ'):
        g = read_geometry(p)
    assert g.symbols == ('O', 'H')


def test_ruled_table_rows():
    lines = ['junk', ' header', ' ----', ' col a', ' col b', ' ----', ' r1', ' r2', ' ----', 'tail']
    rows, done = _ruled_table(lines, 1)
    assert done and rows == [(7, ' r1'), (8, ' r2')]


def test_ruled_table_truncated_and_missing_rule():
    lines = [' header', ' ----', ' col', ' ----', ' r1', ' r2']
    rows, done = _ruled_table(lines, 0)
    assert not done and [r[1] for r in rows] == [' r1', ' r2']
    with pytest.raises(GeometryError, match='expected a dashed rule') as e:
        _ruled_table([' header', ' oops'], 0, path='p.out')
    assert e.value.line == 2 and e.value.path == 'p.out'


def test_stray_geometry_warnings_fail_the_test_run(tmp_path):
    p = write(tmp_path, 'g.xyz', '2\nname\nO 0 0 0\nGH 5 5 5\n')
    with pytest.raises(GeometryWarning, match='ghost atoms removed'):
        read_geometry(p)
