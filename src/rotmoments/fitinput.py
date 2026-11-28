"""Fitting-program input: parameter blocks for XIAM (Kisiel's PROSPE page,
http://info.ifpan.edu.pl/~kisiel/prospe.htm).

Only what the geometry fixes is written: BJ, BK and B- (GHz) and, for a rotor,
F0_n (GHz), delta_n and epsil_n (rad), from which XIAM derives F, rho, beta and
gamma with its symmetric-top model. Two rotors also get the F12 that XIAM
derives from the same model (exact kinetics writes it). Barriers, distortion,
quadrupole and dipole terms are the user's. Everything is computed from a
Record, so a Result, a table and a record read back from CSV or JSON give
identical text.

XIAM block grammar that the text respects:
- a line that is empty once its comment is removed ends the block, so
  informational lines are `\\ ` lines placed first and the block ends with a
  value line;
- keywords are matched as prefixes, so only the full single-slot names
  BJ, BK, B-, F0_n, delta_n, epsil_n (and F_n, rho_n, beta_n, gamma_n, F12 in
  exact-kinetics mode) are written;
- XIAM has one F12 slot that it applies to every pair of tops, so a block
  covers at most two tops;
- no space between a sign and its digits, no negative zero, ASCII only.
"""
import numpy as np
import pandas as pd

from .inertia import amuMHz
from .results import REPRESENTATIONS as REP_AXES
from .rotor import xiam_angles, xiam_model_coupling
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


def _select(rec, tops):
    """The 0-based indices of the rotors a block covers, in block order: [] for a
    rigid molecule, [0] for one rotor, a pair for two or for tops=(i, j)
    (1-based rotor numbers, as in the rotorN keys). ValueError otherwise."""
    n = len(rec.metadata['rotors'])
    if tops is None:
        if n > 2:
            raise ValueError(f'a XIAM block covers at most two rotors; this calculation has {n}: '
                             'select a pair with tops=(i, j), 1-based rotor numbers')
        return list(range(n))
    tops = tuple(tops)
    if len(tops) != 2 or any(isinstance(t, bool) or not isinstance(t, (int, np.integer)) for t in tops):
        raise ValueError(f'tops must be two rotor numbers (i, j), not {tops!r}')
    if n < 2:
        raise ValueError(f'tops selects two rotors; this calculation has {n}')
    if tops[0] == tops[1] or not all(1 <= t <= n for t in tops):
        raise ValueError(f'tops {tops!r} must be two different rotor numbers from 1 to {n}')
    return [int(t) - 1 for t in tops]


def _prefix(k):
    return f'rotor{k + 1}.'


def _resolve(rec, representation, kinetics, tops=None):
    """The representation name for one record."""
    _check_options(representation, kinetics)
    _rotational_constants(rec)
    sel = _select(rec, tops)
    if representation != 'auto':
        return representation
    #the worst top decides; z is the axis of the representation: a for Ir, b for IIr, c for IIIr
    score = {r: 1.0 for r in AUTO_CHOICES}
    for k in sel:
        p = _prefix(k)
        rho = _exact_rho(rec.values, p) if kinetics == 'exact' else _model_rho(rec, p)
        norm = np.linalg.norm(rho)
        if norm > 0.0:
            for r in AUTO_CHOICES:
                score[r] = min(score[r], abs(rho[REP_AXES[r][2]]) / norm)
    best = max(score.values())
    return next(r for r in AUTO_CHOICES if score[r] >= best - 1e-9)


def xiam_representation(obj, kinetics='model', tops=None):
    """The representation 'auto' resolves to: the right-handed one (Ir, IIr or
    IIIr) whose z axis is nearest the rho vector XIAM will use (the model rho
    for kinetics='model', the exact rho for 'exact'); ties go to Ir, then IIr.
    For two rotors it maximizes the smaller of the two |rho_z| / |rho|. Ir for
    a molecule without a rotor. tops: see xiam_block. ValueError for a linear
    molecule."""
    return _resolve(_record(obj), 'auto', kinetics, tops)


def _pair_matrices(rec, sel):
    """(F_model, F_exact): the 2 x 2 F matrices in MHz of the two selected
    rotors with any others frozen, for XIAM's model and for exact kinetics."""
    v = rec.values
    if len(rec.metadata['rotors']) == 2:
        #the coupling keys are those of the pair, in rotor order; reorder to block order
        idx = [k + 1 for k in sel]
        return tuple(np.array([[v[f'coupling.{name}.{min(a, b)}.{max(a, b)}'] for b in idx] for a in idx])
                     for name in ('F_xiam_model', 'F'))
    p = [_prefix(k) for k in sel]
    model = xiam_model_coupling(_rotational_constants(rec), [_lambda(v, q) for q in p], [v[q + 'F0'] for q in p])
    s = lambda a, b: v[f'coupling.I_red.{min(a, b) + 1}.{max(a, b) + 1}']
    return model, amuMHz * np.linalg.inv(np.array([[s(a, b) for b in sel] for a in sel]))


def _rotor_head(meta, v, k, n):
    rotor = meta['rotors'][k]
    return (f'top {n}: rotor atoms {",".join(map(str, rotor["atoms"]))}, '
            f'axis {rotor["axis_definition"]}, I_alpha {v[_prefix(k) + "I_alpha"]:.6f} amu A^2')


def _block(rec, rep, kinetics, tops=None):
    sel = _select(rec, tops)
    if len(sel) == 2:
        return _block_pair(rec, rep, kinetics, sel)
    meta, v = rec.metadata, rec.values
    ax = REP_AXES[rep]
    mapping = ' '.join(f'{c}={AXES[i]}' for c, i in zip('xyz', ax))
    head = [f'rotmoments {meta["version"]} XIAM parameter block: {meta["molecule"]}, {meta["isotopologue"]}',
            f'representation {rep} ({mapping})']
    abc = _rotational_constants(rec)
    if not sel:
        rc = abc[ax]
        bj = (rc[0] + rc[1]) / 2
        body = [_line('BJ', bj / 1e3, 'GHz'), _line('BK', (rc[2] - bj) / 1e3, 'GHz'),
                _line('B-', (rc[0] - rc[1]) / 2e3, 'GHz')]
        return '\n'.join([_header(h) for h in head] + body) + '\n'

    p = _prefix(sel[0])
    head.append(_rotor_head(meta, v, sel[0], 1))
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


def _top_values(rec, k, rep):
    """Per-top numbers of a pair block: F0 in GHz, the angles in rad (the
    *_model ones are what XIAM derives), the exact rho and the rho model angle
    in degrees."""
    v = rec.values
    p = _prefix(k)
    rp = p + f'xiam.{rep}.'
    ax = REP_AXES[rep]
    rho_vec = _exact_rho(v, p)
    _, _, beta, gamma = xiam_angles(_lambda(v, p)[ax], rho_vec[ax])
    return {'F0': v[p + 'F0'] / 1e3, 'delta': np.radians(v[rp + 'delta']), 'epsil': np.radians(v[rp + 'epsilon']),
            'rho_model': np.linalg.norm(_model_rho(rec, p)), 'beta_model': np.radians(v[rp + 'beta']),
            'gamma_model': np.radians(v[rp + 'gamma']), 'rho': np.linalg.norm(rho_vec), 'beta': beta,
            'gamma': gamma, 'angle': v[p + 'rho_model_angle']}


def _block_pair(rec, rep, kinetics, sel):
    """The block of two rotors; top n of the block is rotor sel[n - 1]."""
    meta, v = rec.metadata, rec.values
    ax = REP_AXES[rep]
    mapping = ' '.join(f'{c}={AXES[i]}' for c, i in zip('xyz', ax))
    head = [f'rotmoments {meta["version"]} XIAM parameter block: {meta["molecule"]}, {meta["isotopologue"]}',
            f'representation {rep} ({mapping})']
    head += [_rotor_head(meta, v, k, n) for n, k in enumerate(sel, 1)]
    t = [_top_values(rec, k, rep) for k in sel]
    f_model, f_exact = _pair_matrices(rec, sel)
    body = [_line('BJ', v[f'xiam.{rep}.BJ'] / 1e3, 'GHz'), _line('BK', v[f'xiam.{rep}.BK'] / 1e3, 'GHz'),
            _line('B-', v[f'xiam.{rep}.B_minus'] / 1e3, 'GHz')]
    angles = f'rho model angles {t[0]["angle"]:.4f}, {t[1]["angle"]:.4f} deg'
    warn = []
    if kinetics == 'model':
        head.append(f'XIAM derives: F_1 {_num(f_model[0, 0] / 1e3)} GHz, F_2 {_num(f_model[1, 1] / 1e3)} GHz, '
                    f'F12 {_num(f_model[0, 1] / 1e3)} GHz')
        head.append('XIAM derives: ' + '; '.join(
            f'rho_{n} {_num(x["rho_model"])}, beta_{n} {_num(x["beta_model"])} rad, gamma_{n} {_num(x["gamma_model"])} rad'
            for n, x in enumerate(t, 1)))
        head.append(f'exact kinetics: F_1 {_num(f_exact[0, 0] / 1e3)} GHz, F_2 {_num(f_exact[1, 1] / 1e3)} GHz, '
                    f'F12 {_num(f_exact[0, 1] / 1e3)} GHz, {angles}')
        for n, x in enumerate(t, 1):
            body += [_line(f'F0_{n}', x['F0'], 'GHz'), _line(f'delta_{n}', x['delta'], 'rad'),
                     _line(f'epsil_{n}', x['epsil'], 'rad')]
        #XIAM sets bit 16 of adjf only when delta_1 or epsil_1 is nonzero
        if _num(t[0]['delta']) == _num(t[0]['epsil']) == _num(0.0):
            warn.append('warning: top 1 lies on z; add "adjf 16" to block 2, or XIAM discards delta_2 and epsil_2')
    else:
        head.append('exact kinetics: F_n, rho_n, beta_n, gamma_n and F12 are written; XIAM then derives F0_n, '
                    'delta_n and epsil_n from them')
        for n, x in enumerate(t, 1):
            head.append(f'geometry: F0_{n} {_num(x["F0"])} GHz, delta_{n} {_num(x["delta"])} rad, '
                        f'epsil_{n} {_num(x["epsil"])} rad')
        head.append('XIAM derives different values when a rho model angle is nonzero')
        for n, x in enumerate(t, 1):
            head.append(f'exact kinetics: F_{n} {_num(f_exact[n - 1, n - 1] / 1e3)} GHz, rho_{n} {_num(x["rho"])}, '
                        f'beta_{n} {_num(x["beta"])} rad, gamma_{n} {_num(x["gamma"])} rad')
        head.append(f'exact kinetics: F12 {_num(f_exact[0, 1] / 1e3)} GHz, {angles}')
        for n, x in enumerate(t, 1):
            body += [_line(f'F_{n}', f_exact[n - 1, n - 1] / 1e3, 'GHz'), _line(f'rho_{n}', x['rho'], 'dimensionless'),
                     _line(f'beta_{n}', x['beta'], 'rad'), _line(f'gamma_{n}', x['gamma'], 'rad')]
        body.append(_line('F12', f_exact[0, 1] / 1e3, 'GHz'))
        #a written F12 that prints as zero makes XIAM substitute its own model value
        if _num(f_exact[0, 1] / 1e3) == _num(0.0):
            warn.append('warning: F12 is zero, so XIAM replaces it with its own model value')
    for n, x in enumerate(t, 1):
        if x['angle'] > SYMMETRIC_TOP_TOL:
            warn.append(f'warning: top {n} rho model angle {x["angle"]:.4f} deg exceeds {SYMMETRIC_TOP_TOL} deg '
                        '(not a symmetric top); XIAM assumes C3 tops and its F12 can be wrong')
    head += warn
    head.append('not set: V1n_1, V1n_2 (V3, GHz), Vss, Vcc and all distortion, quadrupole and dipole terms')
    return '\n'.join([_header(h) for h in head] + body) + '\n'


def xiam_block(obj, representation='auto', kinetics='model', tops=None):
    """XIAM block-3 parameter lines for one calculation (newline-terminated).

    obj: a Result, a Record, a table from to_table, or a record read back from
        CSV or JSON.
    representation: 'auto' (see xiam_representation) or one of Ir, IIr, IIIr,
        Il, IIl, IIIl.
    kinetics: 'model' writes F0_n, delta_n and epsil_n and lets XIAM derive F,
        rho, beta, gamma and (for two rotors) F12 with its symmetric-top model;
        'exact' writes the exact F_n, rho_n, beta_n, gamma_n (and F12) of rigid
        rotation about the rotor axes instead.
    tops: for three or more rotors, the pair (i, j) of 1-based rotor numbers
        to write, as top 1 and top 2 in that order, with the other rotors
        frozen. Two rotors are written in their own order.
    A molecule without a rotor gets BJ, BK and B- only. Two tops list the
    derived (model) or written (exact) F_n, F12, rho_n, beta_n and gamma_n in
    header lines, and a warning if top 1 lies on z, where XIAM needs `adjf 16`
    in block 2. Raises ValueError for an unknown option, a linear molecule or
    three or more rotors without tops."""
    rec = _record(obj)
    return _block(rec, _resolve(rec, representation, kinetics, tops), kinetics, tops)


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


def xiam_blocks(objs, representation='auto', kinetics='model', tops=None):
    """One block per calculation, separated by one empty line. 'auto' is
    resolved once, from the first calculation, so the blocks stay comparable.
    objs: a list of Results, Records or tables, or a batch table. tops: as
    for xiam_block. Raises ValueError for an empty list."""
    recs = _records(objs)
    if not recs:
        raise ValueError('no calculations to write')
    rep = _resolve(recs[0], representation, kinetics, tops)
    return '\n'.join(_block(r, rep, kinetics, tops) for r in recs)
