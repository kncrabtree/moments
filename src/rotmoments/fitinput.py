"""Fitting-program input: parameter blocks for XIAM (Kisiel's PROSPE page,
http://info.ifpan.edu.pl/~kisiel/prospe.htm).

Only what the geometry fixes is written: BJ, BK and B- (GHz) and, for a rotor,
F0_n (GHz), delta_n and epsil_n (rad), from which XIAM derives F, rho, beta and
gamma with its symmetric-top model. Barriers, distortion, coupling, quadrupole
and dipole terms are the user's. Everything is computed from a Record, so a
Result, a table and a record read back from CSV or JSON give identical text.

XIAM block grammar that the text respects:
- a line that is empty once its comment is removed ends the block, so
  informational lines are `\\ ` lines placed first and the block ends with a
  value line;
- keywords are matched as prefixes, so only the full single-slot names
  BJ, BK, B-, F0_n, delta_n, epsil_n (and F_n, rho_n, beta_n, gamma_n in
  exact-kinetics mode) are written;
- no space between a sign and its digits, no negative zero, ASCII only.
"""
import numpy as np
import pandas as pd

from .results import REPRESENTATIONS as REP_AXES
from .rotor import xiam_angles
from .tidy import REPRESENTATIONS, Record, _record

XIAM_REPRESENTATIONS = REPRESENTATIONS
KINETICS = ('model', 'exact')
#representations 'auto' chooses among (right-handed; the left-handed ones swap x and y)
AUTO_CHOICES = ('Ir', 'IIr', 'IIIr')
HEADER_MAX = 200
AXES = 'abc'
#the rho model angle (deg) above which the rotor is not a symmetric top for XIAM
SYMMETRIC_TOP_TOL = 0.01


def _num(x):
    s = f'{x:.9f}'
    return '0.000000000' if s.lstrip('-') == '0.000000000' else s


def _line(name, value, unit):
    return f'{name:<9s}{_num(value):>18s}  ! {unit}'


def _header(text):
    text = ''.join(c if ' ' <= c <= '~' else '?' for c in '\\ ' + text)
    return text[:HEADER_MAX]


def _check_options(representation, kinetics):
    if representation != 'auto' and representation not in XIAM_REPRESENTATIONS:
        raise ValueError(f'unknown representation {representation!r}; use auto or one of '
                         f'{", ".join(XIAM_REPRESENTATIONS)}')
    if kinetics not in KINETICS:
        raise ValueError(f'unknown kinetics {kinetics!r}; use one of {", ".join(KINETICS)}')


def _rotational_constants(rec):
    """(A, B, C) in MHz; ValueError for a linear molecule."""
    v = rec.values
    abc = np.array([v['A'], v['B'], v['C']])
    if not np.all(np.isfinite(abc)) or abc[0] > 1e12:
        raise ValueError('XIAM cannot model a linear molecule')
    return abc


def _lambda(v, p):
    return np.array([v[p + 'lambda_a'], v[p + 'lambda_b'], v[p + 'lambda_c']])


def _exact_rho(v, p):
    return np.array([v[p + 'rho_a'], v[p + 'rho_b'], v[p + 'rho_c']])


def _model_rho(rec, p):
    """The XIAM-model rho vector, rho_g = lambda_g B_g / F0 (dimensionless)."""
    return _lambda(rec.values, p) * _rotational_constants(rec) / rec.values[p + 'F0']


def _single_rotor(rec):
    """The key prefix of the record's rotor, or None if it has none; ValueError
    for two or more rotors."""
    n = len(rec.metadata['rotors'])
    if n > 1:
        raise ValueError(f'the XIAM block is written for one rotor; this calculation has {n}')
    return 'rotor1.' if n else None


def _resolve(rec, representation, kinetics):
    """The representation name for one record."""
    _check_options(representation, kinetics)
    _rotational_constants(rec)
    if representation != 'auto':
        return representation
    p = _single_rotor(rec)
    if p is None:
        return 'Ir'
    rho = _exact_rho(rec.values, p) if kinetics == 'exact' else _model_rho(rec, p)
    norm = np.linalg.norm(rho)
    if norm == 0.0:
        return 'Ir'
    #z is the axis of the representation: a for Ir, b for IIr, c for IIIr
    score = {r: abs(rho[REP_AXES[r][2]]) / norm for r in AUTO_CHOICES}
    best = max(score.values())
    return next(r for r in AUTO_CHOICES if score[r] >= best - 1e-9)


def xiam_representation(obj, kinetics='model'):
    """The representation 'auto' resolves to: the right-handed one (Ir, IIr or
    IIIr) whose z axis is nearest the rho vector XIAM will use (the model rho
    for kinetics='model', the exact rho for 'exact'); ties go to Ir, then IIr.
    Ir for a molecule without a rotor. ValueError for a linear molecule."""
    return _resolve(_record(obj), 'auto', kinetics)


def _block(rec, rep, kinetics):
    meta, v = rec.metadata, rec.values
    ax = REP_AXES[rep]
    mapping = ' '.join(f'{c}={AXES[i]}' for c, i in zip('xyz', ax))
    head = [f'rotmoments {meta["version"]} XIAM parameter block: {meta["molecule"]}, {meta["isotopologue"]}',
            f'representation {rep} ({mapping})']
    p = _single_rotor(rec)
    abc = _rotational_constants(rec)
    if p is None:
        rc = abc[ax]
        bj = (rc[0] + rc[1]) / 2
        body = [_line('BJ', bj / 1e3, 'GHz'), _line('BK', (rc[2] - bj) / 1e3, 'GHz'),
                _line('B-', (rc[0] - rc[1]) / 2e3, 'GHz')]
        return '\n'.join([_header(h) for h in head] + body) + '\n'

    rotor = meta['rotors'][0]
    head.append(f'top 1: rotor atoms {",".join(map(str, rotor["atoms"]))}, '
                f'axis {rotor["axis_definition"]}, I_alpha {v[p + "I_alpha"]:.6f} amu A^2')
    xp = f'xiam.{rep}.'
    rp = p + xp
    angle = f'rho model angle {v[p + "rho_model_angle"]:.4f} deg'
    body = [_line('BJ', v[xp + 'BJ'] / 1e3, 'GHz'), _line('BK', v[xp + 'BK'] / 1e3, 'GHz'),
            _line('B-', v[xp + 'B_minus'] / 1e3, 'GHz')]
    if kinetics == 'model':
        rho = np.linalg.norm(_model_rho(rec, p))
        head.append(f'XIAM derives: F_1 {_num(v[p + "F_xiam_model"] / 1e3)} GHz, rho_1 {_num(rho)}, '
                    f'beta_1 {_num(np.radians(v[rp + "beta"]))} rad, '
                    f'gamma_1 {_num(np.radians(v[rp + "gamma"]))} rad')
        head.append(f'exact kinetics: F {_num(v[p + "F"] / 1e3)} GHz, {angle}')
        body += [_line('F0_1', v[p + 'F0'] / 1e3, 'GHz'),
                 _line('delta_1', np.radians(v[rp + 'delta']), 'rad'),
                 _line('epsil_1', np.radians(v[rp + 'epsilon']), 'rad')]
    else:
        rho_vec = _exact_rho(v, p)
        _, _, beta, gamma = xiam_angles(_lambda(v, p)[ax], rho_vec[ax])
        head.append('exact kinetics: F_1, rho_1, beta_1 and gamma_1 are written; XIAM then derives F0_1, '
                    'delta_1 and epsil_1 from them')
        head.append(f'geometry: F0_1 {_num(v[p + "F0"] / 1e3)} GHz, delta_1 {_num(np.radians(v[rp + "delta"]))} rad, '
                    f'epsil_1 {_num(np.radians(v[rp + "epsilon"]))} rad; XIAM derives different values '
                    'when the rho model angle is nonzero')
        head.append(f'exact kinetics: F_1 {_num(v[p + "F"] / 1e3)} GHz, rho_1 {_num(np.linalg.norm(rho_vec))}, '
                    f'beta_1 {_num(beta)} rad, gamma_1 {_num(gamma)} rad, {angle}')
        body += [_line('F_1', v[p + 'F'] / 1e3, 'GHz'), _line('rho_1', np.linalg.norm(rho_vec), 'dimensionless'),
                 _line('beta_1', beta, 'rad'), _line('gamma_1', gamma, 'rad')]
    if v[p + 'rho_model_angle'] > SYMMETRIC_TOP_TOL:
        head.append(f'warning: rho model angle {v[p + "rho_model_angle"]:.4f} deg exceeds {SYMMETRIC_TOP_TOL} deg '
                    '(not a symmetric top); XIAM assumes a C3 top')
    head.append('not set: V1n_1 (V3, GHz) and all distortion, coupling, quadrupole and dipole terms')
    #informational lines come first; the block ends with a value line
    return '\n'.join([_header(h) for h in head] + body) + '\n'


def xiam_block(obj, representation='auto', kinetics='model'):
    """XIAM block-3 parameter lines for one calculation (newline-terminated).

    obj: a Result, a Record, a table from to_table, or a record read back from
        CSV or JSON.
    representation: 'auto' (see xiam_representation) or one of Ir, IIr, IIIr,
        Il, IIl, IIIl.
    kinetics: 'model' writes F0_1, delta_1 and epsil_1 and lets XIAM derive F,
        rho, beta and gamma with its symmetric-top model; 'exact' writes the
        exact F_1, rho_1, beta_1 and gamma_1 of rigid rotation about the rotor
        axis instead.
    A molecule without a rotor gets BJ, BK and B- only. Raises ValueError for
    an unknown option or a linear molecule."""
    rec = _record(obj)
    return _block(rec, _resolve(rec, representation, kinetics), kinetics)


def _records(objs):
    """Records of a list of Results, Records or tables, or of a batch table
    (as batch_table, read_csv or from_json give it)."""
    if (isinstance(objs, tuple) and len(objs) == 2 and isinstance(objs[0], pd.DataFrame)
            and isinstance(objs[1], dict)):
        objs = objs[0]
    if isinstance(objs, pd.DataFrame) and 'value' not in objs.columns:
        meta = objs.attrs['metadata']
        shared = {k: meta[k] for k in ('version', 'molecule', 'input_file', 'input_units', 'rotors')}
        return [Record({**shared, 'isotopologue': label}, objs[label].dropna().to_dict())
                for label in meta['isotopologues']]
    if isinstance(objs, (list, tuple)):
        return [_record(o) for o in objs]
    return [_record(objs)]


def xiam_blocks(objs, representation='auto', kinetics='model'):
    """One block per calculation, separated by one empty line. 'auto' is
    resolved once, from the first calculation, so the blocks stay comparable.
    objs: a list of Results, Records or tables, or a batch table. Raises
    ValueError for an empty list."""
    recs = _records(objs)
    if not recs:
        raise ValueError('no calculations to write')
    rep = _resolve(recs[0], representation, kinetics)
    return '\n'.join(_block(r, rep, kinetics) for r in recs)
