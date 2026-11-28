"""compute() returns a Result without side effects, and the Result agrees with
the table, report and plots built from it."""
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import rotmoments
from conftest import DATA, ROOT, calc, get
from rotmoments import compute, to_dataframe

ACET = DATA / 'acetaldehyde.xyz'
ROTOR = [1, 4, 5, 6]


def test_compute_has_no_side_effects(tmp_path, monkeypatch, capsys):
    xyz = tmp_path / 'acetaldehyde.xyz'
    xyz.write_text(ACET.read_text())
    monkeypatch.chdir(tmp_path)
    before = sorted(p.name for p in tmp_path.iterdir())
    compute(str(xyz), rotor_atoms=ROTOR)
    assert capsys.readouterr().out == ''
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_compute_does_not_import_matplotlib():
    code = (f'import sys; sys.path.insert(0, {str(ROOT / "src")!r})\n'
            'import rotmoments\n'
            f'rotmoments.compute({str(ACET)!r}, rotor_atoms=[1,4,5,6])\n'
            "assert 'matplotlib' not in sys.modules\n")
    subprocess.run([sys.executable, '-c', code], check=True)


def test_rotmoments_is_this_tree():
    assert str(ROOT) in rotmoments.__file__


@pytest.fixture(scope='module')
def result():
    return compute(str(ACET), rotor_atoms=ROTOR)


@pytest.fixture(scope='module')
def df(result):
    return to_dataframe(result)


def test_result_matches_dataframe(result, df):
    r = result.rotor
    assert get(df, 'A', 'MHz') == result.rotational_constants[0]
    assert get(df, 'C', 'cm-1') == result.rotational_constants[2] / 29979.2458
    assert get(df, 'Delta', 'amu A^2') == result.inertial_defect
    assert get(df, 'Paa', 'amu A^2') == result.second_moments[0]
    assert get(df, 'F', 'MHz') == r.F
    assert get(df, 'F0', 'GHz') == r.F0 / 1000.
    assert get(df, 'I_alpha', 'amu A^2') == r.i_alpha
    assert get(df, 'rho_a', '') == r.rho[0]
    assert get(df, 'rho', '') == r.rho_magnitude
    assert get(df, 'lambda_c', '') == r.axis[2]
    assert get(df, 'D_ab', 'MHz') == r.D_ab
    assert get(df, 'D_ac', 'cm-1') == r.D_ac / 29979.2458
    assert get(df, 'A_ram', 'MHz') == r.A_ram
    assert get(df, 'rho model angle', 'deg') == r.rho_model_angle
    assert get(df, 'F (XIAM model)', 'MHz') == r.F_xiam_model
    assert get(df, 'f_a', '') == result.abundance
    assert df[df.param == 'Rotor axis'].value.iloc[0] == r.axis_definition == 'principal'
    for rep, x in r.xiam.items():
        assert get(df, f'BJ{rep}', 'GHz') == x.BJ / 1000.
        assert get(df, f'd{rep}', 'deg') == x.delta * 180 / np.pi
        assert get(df, f'g{rep}', 'rad') == x.gamma
    assert list(r.xiam) == ['Ir', 'IIr', 'IIIr', 'Il', 'IIl', 'IIIl']


def test_result_geometry(result):
    n = len(result.atoms)
    assert result.pas_coords.shape == (n, 3)
    assert len(result.masses) == n
    # PAS coordinates reproduce the principal moments
    p = result.pas_coords
    m = result.masses
    ia = np.sum(m * (p[:, 1]**2 + p[:, 2]**2))
    assert ia == pytest.approx(result.principal_moments[0], rel=1e-10)
    assert result.distance_matrix.shape == (n, n)
    assert result.rotor.axis_definition == 'principal'
    assert result.rotor.rotor_atoms == tuple(ROTOR)
    assert all(type(i) is int for i in result.rotor.rotor_atoms)


def test_auto_axis_is_resolved():
    r = compute(str(DATA / 'phenol_rs_larsen1979.xyz'), rotor_atoms=[6, 12])
    assert r.rotor.axis_definition == 'com-frame'


def test_moments_calc_equals_to_dataframe():
    for kw in ({}, {'rotor_atoms': ROTOR}, {'rotor_atoms': ROTOR, 'isotopes': {4: 2}}):
        df = calc(ACET, **kw)
        ref = to_dataframe(compute(str(ACET), **kw))
        pd.testing.assert_frame_equal(df, ref)


def test_no_rotor_gives_none():
    r = compute(str(ACET))
    assert r.rotor is None
    assert 'F' not in set(to_dataframe(r).param)


def test_coords_are_the_input_geometry():
    result = compute(str(ACET), rotor_atoms=ROTOR)
    lines = ACET.read_text().splitlines()[2:]
    file_coords = np.asarray([l.split()[1:4] for l in lines if l.strip()], float)
    assert np.array_equal(result.coords, file_coords)
    # the center of mass of acetaldehyde is not at the file's origin
    assert np.linalg.norm(rotmoments.com(result.coords, result.masses)) > 1e-3


def test_calc_I_does_not_modify_its_input():
    c = np.array([[0., 0., 0.], [1., 0.2, 0.], [-0.5, 1., 0.3]]) + 5.
    m = np.array([12., 1., 16.])
    before = c.copy()
    I = rotmoments.calc_I(c, m)
    assert np.array_equal(c, before)
    shifted = c - rotmoments.com(c, m)
    assert np.allclose(I, rotmoments.calc_I(shifted, m), rtol=1e-12, atol=1e-12)
