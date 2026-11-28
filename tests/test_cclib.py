"""The optional cclib reader (`--input-format cclib`)."""
import subprocess
import sys
import types

import numpy as np
import pytest

from conftest import DATA, ROOT
from rotmoments import GeometryError, GeometryWarning, compute, read_frames, read_geometry
from rotmoments.cli import main
from rotmoments.geometry import INPUT_FORMATS, detect_format
from rotmoments.tidy import to_record

INPUTS = DATA / 'inputs'
ORCA = INPUTS / 'orca-acetaldehyde.out'
NOSYM = INPUTS / 'gaussian-dvb-nosym.log'
TRP = INPUTS / 'gaussian-trp-nosym.log'
UNRELAXED = INPUTS / 'gaussian-dvb-scan-unrelaxed.log'


def fake_cclib(monkeypatch, ccread):
    """Install a stand-in `cclib.io.ccread`."""
    io = types.ModuleType('cclib.io')
    io.ccread = ccread
    monkeypatch.setitem(sys.modules, 'cclib', types.ModuleType('cclib'))
    monkeypatch.setitem(sys.modules, 'cclib.io', io)


def constants(source, fmt):
    v = to_record(compute(source, input_format=fmt)).values
    return np.array([v['A'], v['B'], v['C']])


def test_import_does_not_load_cclib():
    code = "import sys, rotmoments; sys.exit('cclib' in sys.modules)"
    assert subprocess.run([sys.executable, '-c', code],
                          env={'PYTHONPATH': str(ROOT / 'src')}).returncode == 0


def test_never_auto_detected(tmp_path):
    assert 'cclib' in INPUT_FORMATS
    p = tmp_path / 'job.out'
    p.write_text('output of some other program\n')
    with pytest.raises(GeometryError, match='--input-format cclib'):
        detect_format(p)


def test_missing_cclib_message(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, 'cclib', None)
    monkeypatch.setitem(sys.modules, 'cclib.io', None)
    with pytest.raises(GeometryError, match=r'rotmoments\[cclib\]'):
        read_frames(tmp_path / 'x.out', 'cclib')


def test_ghost_atoms_dropped(monkeypatch):
    coords = np.arange(12.0).reshape(1, 4, 3)
    data = types.SimpleNamespace(atomcoords=coords, atomnos=np.array([8, 0, 1, 1]), optdone=[],
                                 metadata={'package': 'Psi4'})
    fake_cclib(monkeypatch, lambda *a, **k: data)
    with pytest.warns(GeometryWarning, match=r'ghost and dummy atoms removed.*X \(atom 1\)'):
        g = read_geometry('x.out', 'cclib')
    assert g.symbols == ('O', 'H', 'H') and g.format == 'cclib' and g.program == 'Psi4'
    assert g.dropped == ((1, 'X'),)
    np.testing.assert_array_equal(g.coords, coords[0][[0, 2, 3]])


def test_unparsed_file_is_geometry_error(monkeypatch):
    fake_cclib(monkeypatch, lambda *a, **k: None)
    with pytest.raises(GeometryError, match='does not recognize'):
        read_frames('x.out', 'cclib')


@pytest.fixture
def real_cclib():
    pytest.importorskip('cclib')


@pytest.mark.usefixtures('real_cclib')
def test_orca_frames_match_native():
    native = read_frames(ORCA, 'orca')
    got = read_frames(ORCA, 'cclib')
    assert len(got) == len(native) == 3
    for a, b in zip(native, got):
        assert a.symbols == b.symbols
        np.testing.assert_allclose(b.coords, a.coords, rtol=0, atol=1e-6)
        assert b.format == 'cclib' and b.program == 'ORCA' and b.units == 'angstrom'
        assert b.converged_frame == a.converged_frame == 2
        assert not b.coords.flags.writeable


@pytest.mark.usefixtures('real_cclib')
@pytest.mark.parametrize('path', [NOSYM, TRP])
def test_gaussian_frame_matches_native(path):
    a, = read_frames(path, 'gaussian')
    b, = read_frames(path, 'cclib')
    assert a.symbols == b.symbols and b.program == 'Gaussian'
    np.testing.assert_allclose(b.coords, a.coords, rtol=0, atol=1e-6)
    assert b.converged_frame is None


@pytest.mark.usefixtures('real_cclib')
@pytest.mark.parametrize('path,fmt', [(ORCA, 'orca'), (NOSYM, 'gaussian'), (TRP, 'gaussian')])
def test_constants_match_native(path, fmt):
    np.testing.assert_allclose(constants(path, 'cclib'), constants(path, fmt), rtol=1e-9, atol=0)


@pytest.mark.usefixtures('real_cclib')
def test_default_frame_is_last_and_frame_is_honored():
    g = read_geometry(ORCA, 'cclib')
    assert g.frame == 2 and g.nframes == 3
    first = read_geometry(ORCA, 'cclib', frame=0)
    last = read_geometry(ORCA, 'cclib', frame=-1)
    assert first.frame == 0 and last.frame == 2
    assert not np.allclose(first.coords, last.coords)
    with pytest.raises(GeometryError, match='frame 3 requested'):
        read_geometry(ORCA, 'cclib', frame=3)


@pytest.mark.usefixtures('real_cclib')
def test_several_frames_without_marker_warn():
    with pytest.warns(GeometryWarning, match=r'cclib atomcoords.*no convergence marker'):
        g = read_geometry(UNRELAXED, 'cclib')
    assert g.frame == 2 and g.converged_frame is None


@pytest.mark.usefixtures('real_cclib')
def test_not_a_program_output():
    with pytest.raises(GeometryError, match='does not recognize'):
        read_frames(INPUTS / 'orca-acetaldehyde.xyz', 'cclib')


@pytest.mark.usefixtures('real_cclib')
def test_parse_failure_is_geometry_error():
    # The trimmed optimization log lacks sections cclib needs.
    with pytest.raises(GeometryError, match='cclib could not parse'):
        read_frames(INPUTS / 'gaussian-dvb-opt.log', 'cclib')


@pytest.mark.usefixtures('real_cclib')
def test_cli_writes_native_values(tmp_path):
    from rotmoments import read_csv
    for fmt, name in (('cclib', 'c'), ('orca', 'n')):
        main([str(ORCA), '--input-format', fmt, '-s', '-q', '-n', 'x', '-o', str(tmp_path / f'{name}.csv')])
    a = read_csv(tmp_path / 'c.csv').values
    b = read_csv(tmp_path / 'n.csv').values
    assert a.keys() == b.keys()
    for k in a:
        assert a[k] == pytest.approx(b[k], rel=1e-9, abs=1e-6)
