"""Outputs must not depend on the orientation, position or atom order of the input."""
import numpy as np
import pytest

from conftest import DATA, calc, get, pas_coords, random_rotation, read_xyz, values, write_xyz
from rotmoments.tidy import param_info

AXES = ['auto', 'com-frame', 'principal', 'bond', 'centroid', 'normal']

CASES = [
    ('acetaldehyde.xyz', [1, 4, 5, 6], AXES),
    ('ac-ala-ome.xyz', [13, 14, 15, 16], AXES),
    ('ac-ala-ome.xyz', [17, 18, 19, 20], ['auto']),
    ('phenol_rs_larsen1979.xyz', [6, 12], ['auto', 'com-frame', 'bond']),
    ('ocs.xyz', None, ['auto']),
]


# Round-off limits that are not relative to the value itself:
# - small off-diagonal RAM constants carry round-off of order 1e-12 of A.
def abs_tol(k, atol):
    return 1e-6 if k.rsplit('.', 1)[-1].startswith('D_') else atol


def assert_same(d0, d1, rtol=1e-8, atol=1e-8):
    assert d0.keys() == d1.keys()
    for k in d0:
        a, b = d0[k], d1[k]
        if abs(a) > 1e12 or abs(b) > 1e12:
            # A of a linear molecule: infinite or round-off limited
            assert abs(a) > 1e12 and abs(b) > 1e12, k
            continue
        # angles of +-180 deg are the same angle
        if param_info(k)[0] == 'deg' and np.isclose(abs(a), 180.0):
            a, b = abs(a), abs(b)
        tol = abs_tol(k, atol)
        assert np.isclose(a, b, rtol=rtol, atol=tol), f'{k}: {a} vs {b}'


@pytest.mark.parametrize('fname,rotor,axes', CASES)
def test_rotation_translation(tmp_path, rng, fname, rotor, axes):
    syms, c = read_xyz(DATA / fname)
    for ax in axes:
        df0 = calc(DATA / fname, rotor_atoms=rotor, rotor_axis_def=ax)
        for trial in range(3):
            Q = random_rotation(rng)
            shift = rng.normal(scale=5.0, size=3)
            f = write_xyz(tmp_path / f'rot{trial}.xyz', syms, c @ Q.T + shift)
            df1 = calc(f, rotor_atoms=rotor, rotor_axis_def=ax)
            assert_same(values(df0), values(df1))
            assert np.allclose(pas_coords(df0), pas_coords(df1), atol=1e-7)


# Quantities that do not depend on the sign conventions of the principal
# axes (which are fixed by the first atoms in the file) and so must survive
# reordering the atoms.
ORDER_INVARIANT = ['A', 'B', 'C', 'Paa', 'Pbb', 'Pcc', 'Delta', 'rotor1.F0', 'rotor1.I_alpha',
                   'rotor1.r', 'rotor1.rho', 'rotor1.F', 'rotor1.F_xiam_model', 'rotor1.rho_model_angle',
                   'rotor1.A_ram', 'rotor1.B_ram', 'rotor1.C_ram', 'abundance']
ABS_INVARIANT = ['rotor1.lambda_a', 'rotor1.lambda_b', 'rotor1.lambda_c', 'rotor1.rho_a', 'rotor1.rho_b', 'rotor1.rho_c',
                 'rotor1.D_ab', 'rotor1.D_bc', 'rotor1.D_ac']


@pytest.mark.parametrize('fname,rotor,axes', CASES)
def test_atom_reordering(tmp_path, rng, fname, rotor, axes):
    syms, c = read_xyz(DATA / fname)
    n = len(syms)
    for trial in range(3):
        perm = rng.permutation(n)          # new atom k is old atom perm[k]
        inv = np.argsort(perm)              # old atom i is new atom inv[i]
        f = write_xyz(tmp_path / f'perm{trial}.xyz', [syms[p] for p in perm], c[perm])
        # rotor order must be kept (the first atom is the attachment atom)
        new_rotor = None if rotor is None else [int(inv[i]) for i in rotor]
        for ax in axes:
            d0 = values(calc(DATA / fname, rotor_atoms=rotor, rotor_axis_def=ax))
            d1 = values(calc(f, rotor_atoms=new_rotor, rotor_axis_def=ax))
            assert d0.keys() == d1.keys()
            for p, v in d0.items():
                tol = abs_tol(p, 1e-8)
                if p in ORDER_INVARIANT or p.startswith('rotor1.axis_angle.') or p.rsplit('.', 1)[-1] in ('BJ', 'BK', 'B_minus'):
                    assert np.isclose(v, d1[p], rtol=1e-8, atol=tol), (p, v, d1[p])
                elif p in ABS_INVARIANT:
                    assert np.isclose(abs(v), abs(d1[p]), rtol=1e-8, atol=tol), p


def test_isotope_in_file_matches_cli_dict(tmp_path):
    """Mass number in the 5th column is the same as passing isotopes={}."""
    syms, c = read_xyz(DATA / 'phenol_rs_larsen1979.xyz')
    mn = [None] * len(syms)
    mn[12] = 2
    f = write_xyz(tmp_path / 'pod.xyz', syms, c, mass_numbers=mn)
    d0 = values(calc(DATA / 'phenol_rs_larsen1979.xyz', rotor_atoms=[6, 12], isotopes={12: 2}))
    d1 = values(calc(f, rotor_atoms=[6, 12]))
    assert_same(d0, d1, rtol=1e-11, atol=1e-11)


def test_bohr_option(tmp_path):
    syms, c = read_xyz(DATA / 'acetaldehyde.xyz')
    bohr = 0.529177210903
    f = write_xyz(tmp_path / 'b.xyz', syms, c / bohr)
    d0 = calc(DATA / 'acetaldehyde.xyz', rotor_atoms=[1, 4, 5, 6])
    d1 = calc(f, rotor_atoms=[1, 4, 5, 6], bohr=True)
    assert np.isclose(get(d0, 'A', 'MHz'), get(d1, 'A', 'MHz'), rtol=1e-8)
    assert np.isclose(get(d0, 'rotor1.F', 'MHz'), get(d1, 'rotor1.F', 'MHz'), rtol=1e-8)
