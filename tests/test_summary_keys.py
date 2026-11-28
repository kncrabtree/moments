"""The principal moments, Ray's kappa and the per-rotor summary keys (I_red and the
angles to the a axis) agree with the quantities they are defined from."""
import numpy as np
import pytest

from conftest import DATA, ROOT, write_xyz
from rotmoments import amuMHz, compute, from_json, read_csv, to_json, to_record, write_csv

ACET = DATA / 'acetaldehyde.xyz'
DMSE = ROOT / 'tests' / 'golden' / 'dmse' / 'dmse_rs.xyz'


def values(*a, **kw):
    return to_record(compute(*a, **kw)).values


def test_principal_moments_and_kappa():
    v = values(str(ACET), rotor_atoms=[1, 4, 5, 6])
    A, B, C = v['A'], v['B'], v['C']
    assert v['I_a'] == pytest.approx(amuMHz / A, rel=1e-12)
    assert v['I_b'] == pytest.approx(amuMHz / B, rel=1e-12)
    assert v['I_c'] == pytest.approx(amuMHz / C, rel=1e-12)
    assert v['I_a'] < v['I_b'] < v['I_c']
    assert v['kappa'] == pytest.approx((2 * B - A - C) / (A - C), rel=1e-12)
    assert -1 < v['kappa'] < 0


def test_kappa_limits(tmp_path):
    # prolate symmetric top (CH3Cl-like), oblate symmetric top (BF3-like), spherical top (CH4-like), linear
    th = np.radians([0, 120, 240])
    prolate = [(0, 0, 0), (0, 0, 1.78)] + [(1.03 * np.cos(t), 1.03 * np.sin(t), -0.37) for t in th]
    p = write_xyz(tmp_path / 'p.xyz', ['C', 'Cl', 'H', 'H', 'H'], prolate)
    assert values(p)['kappa'] == pytest.approx(-1, abs=1e-9)
    oblate = [(0, 0, 0)] + [(1.31 * np.cos(t), 1.31 * np.sin(t), 0) for t in th]
    o = write_xyz(tmp_path / 'o.xyz', ['B', 'F', 'F', 'F'], oblate)
    assert values(o)['kappa'] == pytest.approx(1, abs=1e-9)
    s = 0.629
    tetra = [(0, 0, 0), (s, s, s), (s, -s, -s), (-s, s, -s), (-s, -s, s)]
    t = write_xyz(tmp_path / 't.xyz', ['C', 'H', 'H', 'H', 'H'], tetra)
    assert np.isnan(values(t)['kappa'])
    lin = write_xyz(tmp_path / 'l.xyz', ['O', 'C', 'S'], [(0, 0, 0), (0, 0, 1.16), (0, 0, 2.72)])
    assert values(lin)['kappa'] == -1.0


def test_rotor_summary_keys_acetaldehyde():
    r = compute(str(ACET), rotor_atoms=[1, 4, 5, 6])
    v = to_record(r).values
    assert v['rotor1.I_red'] == pytest.approx(v['rotor1.r'] * v['rotor1.I_alpha'], rel=1e-12)
    assert v['rotor1.F'] == pytest.approx(amuMHz / v['rotor1.I_red'], rel=1e-12)
    assert v['rotor1.axis_angle_a'] == pytest.approx(np.degrees(np.arccos(abs(v['rotor1.lambda_a']))), abs=1e-9)
    rho = np.array([v[f'rotor1.rho_{k}'] for k in 'abc'])
    assert v['rotor1.rho_angle_a'] == pytest.approx(np.degrees(np.arccos(abs(rho[0]) / np.linalg.norm(rho))), abs=1e-9)
    # the minimal rotation takes a onto the rho line, so R_aa = cos of that line's angle to a
    assert v['rotor1.theta_ram'] == pytest.approx(v['rotor1.rho_angle_a'], abs=1e-9)
    assert v['rotor1.theta_ram'] == pytest.approx(np.degrees(np.arccos(r.rotors[0].ram_rotation[0, 0])), abs=1e-12)
    # acetaldehyde: rho 4.3 degrees from a (the RAM rotation matrix of the report)
    assert v['rotor1.theta_ram'] == pytest.approx(4.3239, abs=1e-3)


def test_rotor_summary_keys_per_rotor():
    v = values(str(DMSE), rotor_atoms=[[1, 2, 3, 4], [5, 6, 7, 8]])
    for n in (1, 2):
        for k in ('I_red', 'axis_angle_a', 'rho_angle_a', 'theta_ram'):
            assert f'rotor{n}.{k}' in v
        assert v[f'rotor{n}.I_red'] == pytest.approx(v[f'rotor{n}.r'] * v[f'rotor{n}.I_alpha'], rel=1e-12)
        assert 0 <= v[f'rotor{n}.axis_angle_a'] <= 90 and 0 <= v[f'rotor{n}.rho_angle_a'] <= 90
    # I_red of the coupled matrix diagonal is the same quantity
    assert v['coupling.I_red.1.1'] == pytest.approx(v['rotor1.I_red'], rel=1e-12)


def test_summary_keys_round_trip(tmp_path):
    res = compute(str(ACET), rotor_atoms=[1, 4, 5, 6])
    rec = to_record(res)
    write_csv(res, tmp_path / 'a.csv')
    to_json(res, tmp_path / 'a.json')
    assert read_csv(tmp_path / 'a.csv') == rec
    assert from_json(tmp_path / 'a.json') == rec
    assert rec.unit('kappa') == '' and rec.unit('I_a') == 'amu A^2' and rec.unit('rotor1.I_red') == 'amu A^2'
    assert rec.unit('rotor1.theta_ram') == 'deg'
