import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / 'data'
sys.path.insert(0, str(ROOT))

import moments  # noqa: E402


def write_xyz(path, syms, coords, name='test', mass_numbers=None):
    lines = [str(len(syms)), name]
    for i, (s, c) in enumerate(zip(syms, coords)):
        line = f'{s} {c[0]:.12f} {c[1]:.12f} {c[2]:.12f}'
        if mass_numbers is not None and mass_numbers[i] is not None:
            line += f' {mass_numbers[i]}'
        lines.append(line)
    Path(path).write_text('\n'.join(lines) + '\n')
    return str(path)


def read_xyz(path):
    """Symbols and coordinates of an xyz file (dummy atoms dropped)."""
    _, atoms, _, coords = moments.readjmol(str(path))
    return [a.symbol for a in atoms], coords


def calc(path, **kw):
    """Run moments_calc silently; return the DataFrame."""
    kw.setdefault('quiet', True)
    kw.setdefault('noplots', True)
    kw.setdefault('nooutfile', True)
    df, _, _ = moments.moments_calc(str(path), **kw)
    return df


def values(df):
    """Numeric rows of df keyed by (param, unit). Atom rows are skipped."""
    out = {}
    for row in df.itertuples():
        if row.unit == 'amu' or row.param == '':
            continue
        if isinstance(row.value, (float, int, np.floating, np.integer)):
            key = (row.param, row.unit)
            assert key not in out, f'duplicate key {key}'
            out[key] = float(row.value)
    return out


def pas_coords(df):
    """Principal-axis coordinates from the atom rows (n x 3)."""
    rows = df[df.unit == 'amu']
    return np.asarray([[float(x) for x in c.split(',')] for c in rows.comment])


def get(df, param, unit):
    return values(df)[(param, unit)]


def random_rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


@pytest.fixture
def rng():
    return np.random.default_rng(20261127)
