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
    """{key: float} of a table from to_table. Atom keys are skipped."""
    return {k: float(v) for k, v in df['value'].items() if not k.startswith('atom.')}


def pas_coords(df):
    """Principal-axis coordinates from the atom.<label>.a/b/c keys (n x 3)."""
    idx = [k for k in df.index if k.startswith('atom.') and k.endswith('.mass')]
    return np.asarray([[df['value'][k[:-4] + c] for c in 'abc'] for k in idx])


def get(df, key, unit=None):
    """Value of key; asserts its unit if one is given."""
    if unit is not None:
        assert df['unit'][key] == unit, (key, df['unit'][key], unit)
    return float(df['value'][key])


def random_rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q @ np.diag(np.sign(np.diag(r)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


@pytest.fixture
def rng():
    return np.random.default_rng(20261127)
