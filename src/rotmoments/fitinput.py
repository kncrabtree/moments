"""Fitting-program input: parameter blocks for XIAM, BELGI and ERHAM (Kisiel's
PROSPE page, http://info.ifpan.edu.pl/~kisiel/prospe.htm).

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

BELGI (one top; BELGI-Cs and BELGI-C1) reads `NAME = value,` lines inside the
&CSTE namelist group. The block holds OA (the A of the RAM tensor), B, C, DAB,
RHORHO = |rho| and F in cm-1 (MHz / 29979.2458, for the CM-1 units line) and,
for BELGI-C1, DACI and DBCI. They come from the exact kinetics of one rotor and
the rotational-constant tensor in a frame whose a axis lies along rho, so that
F (p - rho Pa)^2 + A Pa^2 + ... reproduces the principal-axis Hamiltonian.
DAC, DBC and RHO name different operators in BELGI and are never written.
BELGI-Cs is the model of a molecule with a mirror plane that contains the top
axis, so the automatic choice tests the structure (the isotopologue's
principal-axis coordinates and masses) for that plane, not the size of the
static terms a Cs block drops. Header lines start with `! `, which the namelist reader skips.

ERHAM (one or two tops; P. Groner, J. Chem. Phys. 107, 4483 (1997),
doi:10.1063/1.474810) reads RHO, BETA and ALPHA per top and A, B, C in MHz. They
are the exact rho = I^-1 L of each top in the principal axes (z = a, x = b,
y = c); ERHAM derives I_alpha and F itself. ALPHA lies in [-90, 90] deg and BETA
is signed, because ISCD < 0 silently forces ALPHA = 0. ERHAM decks have no
comment syntax, so the `! ` header lines must be deleted before pasting.
Non-equivalent tops use NC = -1, for which ERHAM reads BETA2 as 180 - beta_2.
Symmetry-equivalent tops give one data line and an (ISCD, NC) pair from which
ERHAM builds top 2.
"""
import re

import numpy as np
import pandas as pd

from .inertia import amuMHz, vec_align
from .results import REPRESENTATIONS as REP_AXES
from .results import rho_direction
from .rotor import xiam_angles, xiam_model_coupling
from .tidy import ATOM_KEY, REPRESENTATIONS, SHARED_FIELDS, Record, _record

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


def _rotational_constants(rec, program='XIAM'):
    """(A, B, C) in MHz; ValueError for a linear molecule."""
    v = rec.values
    abc = np.array([v['A'], v['B'], v['C']])
    if not np.all(np.isfinite(abc)) or abc[0] > 1e12:
        raise ValueError(f'{program} cannot model a linear molecule')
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
        shared = {k: meta[k] for k in ('version', *SHARED_FIELDS) if k in meta}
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


BELGI_VARIANTS = ('cs', 'c1')
BELGI_C1_FRAMES = ('minimal', 'reduced')
#A: 'auto' chooses BELGI-Cs when the largest atom-image mismatch |sigma r_i - r_j| (the mirror image of
#an atom against the nearest atom of the same symbol and mass) is within this value, for a mirror plane that contains the top axis. Unsymmetrized optimizations and quoted
#literature structures deviate by 1e-4 to 1e-3 A; distinct C1 conformers by tenths of an angstrom.
BELGI_MIRROR_TOL = 0.01
CM_MHZ = 29979.2458
#direction-cosine spread within which principal axes count as equally near the plane of the top
_PLANE_TIE = 1e-6
#the axis line of a top that maps onto itself lies in the mirror plane (|lambda.n| = 0) or along its
#normal (|lambda.n| = 1); a distortion within BELGI_MIRROR_TOL moves these by far less than this
_AXIS_IN_PLANE = 0.5
#a candidate normal is refined when its worst atom-image mismatch is within this multiple of BELGI_MIRROR_TOL
_NEAR_MIRROR = 5.0
#direction cosine below which a component does not fix the sign of a normal
_SIGN_TOL = 1e-6


def _belgi_num(x):
    s = f'{x:.15f}'
    return s[1:] if s.startswith('-') and float(s) == 0.0 else s


def _belgi_line(name, value):
    return f'  {name:<6s} = {_belgi_num(value):>22s},'


def _belgi_header(text):
    """A `! ` comment line: ASCII, with the characters that end a namelist
    group or item mapped to '-'."""
    text = ''.join('-' if c in '/&$' else c if ' ' <= c <= '~' else '?' for c in '! ' + text)
    return text[:HEADER_MAX]


def _belgi_rotor(rec, rotor):
    """The 0-based index of the rotor a BELGI block covers."""
    n = len(rec.metadata['rotors'])
    if n == 0:
        raise ValueError('a BELGI block needs a rotor')
    if rotor is None:
        if n > 1:
            raise ValueError(f'a BELGI block covers one rotor; this calculation has {n}: '
                             'select one with rotor=n, a 1-based rotor number')
        return 0
    if isinstance(rotor, bool) or not isinstance(rotor, (int, np.integer)) or not 1 <= rotor <= n:
        raise ValueError(f'rotor must be a rotor number from 1 to {n}, not {rotor!r}')
    return int(rotor) - 1


def _belgi_abc(rec):
    abc = np.array([rec.values[c] for c in 'ABC'])
    if not np.all(np.isfinite(abc)) or abc[0] > 1e12:
        raise ValueError('BELGI cannot model a linear molecule')
    return abc


def _normal_frame(a, n):
    """Columns (a, b, c) of the frame with a along the unit vector a, c along
    n orthogonalized against a, and b = c x a."""
    c = n - (n @ a) * a
    c /= np.linalg.norm(c)
    return np.column_stack([a, np.cross(c, a), c])


def _plane_frame(rho):
    """Columns (a, b, c) of the frame for BELGI-Cs: a along rho (rho_a >= 0)
    and c along the principal axis nearest perpendicular to rho (the normal of
    the symmetry plane of a Cs molecule), orthogonalized against a, with
    b = c x a. Ties go to c, then b, then a. Also returns that principal axis'
    index."""
    a = rho_direction(rho)
    mag = np.abs(a)
    g = next(i for i in (2, 1, 0) if mag[i] <= mag.min() + _PLANE_TIE)
    return _normal_frame(a, np.eye(3)[g]), g


def _mirror_atoms(rec):
    """(kinds, principal-axis coordinates) of the atoms in a record's atom
    keys, kinds being (symbol, mass) pairs, or None when it has none. A batch
    table keeps no per-isotopologue atom metadata, so the symbols come from
    the keys."""
    v = rec.values
    atoms = sorted((int(m.group(2)), m.group(1)) for m in map(ATOM_KEY.match, v)
                   if m is not None and m.group(3) == 'mass')
    if not atoms:
        return None
    pre = [f'atom.{sym}{i}.' for i, sym in atoms]
    X = np.array([[v[p + g] for g in AXES] for p in pre])
    return [(sym, v[p + 'mass']) for (_, sym), p in zip(atoms, pre)], X


def _mirror_plane(rec, k):
    """The mirror plane of the isotopologue that contains the axis line of
    rotor k, as (normal, largest atom-image mismatch in A, principal axis
    index or None), or None when there is none within BELGI_MIRROR_TOL. The
    record must hold atom keys.

    The plane passes through the center of mass. The mismatch of an atom i is
    |sigma r_i - r_j| for the atom j of the same symbol and mass nearest the
    mirror image sigma r_i; the pairing must be one to one and map the top
    onto itself, and the axis must lie in the plane. The test reads only the
    record: principal-axis coordinates and masses of the atoms, the top's
    atoms and lambda.

    Candidate normals are the principal axes, which hold every normal unless
    two moments are degenerate; among those that pass, the one nearest
    perpendicular to rho is returned (ties to c, then b, then a). If none
    passes, the candidates come from the top alone: an exact plane maps an
    off-plane top atom onto another top atom, so the normal is r_i - r_j of
    a pair of like top atoms, and when every top atom lies in the plane it is
    lambda x r_i. Each candidate that nearly passes is refined to the plane that
    best maps every atom onto its partner, and the
    passing plane with the smallest mismatch is returned, its sign fixed by n.c >= 0, else n.b >= 0,
    else n.a > 0."""
    v = rec.values
    kinds, X = _mirror_atoms(rec)
    like = np.array([[ki == kj for kj in kinds] for ki in kinds])
    top = np.zeros(len(X), bool)
    top[rec.metadata['rotors'][k]['atoms']] = True
    lam = _lambda(v, _prefix(k))
    lam = lam / np.linalg.norm(lam)

    def pairing(n):
        Y = X - 2.0 * np.outer(X @ n, n)
        D = np.where(like, np.linalg.norm(Y[:, None, :] - X[None, :, :], axis=2), np.inf)
        j = D.argmin(axis=1)
        return j, D[np.arange(len(j)), j].max()

    def deviation(n, tol=BELGI_MIRROR_TOL):
        if abs(lam @ n) >= _AXIS_IN_PLANE:
            return None
        j, dev = pairing(n)
        if dev > tol or len(set(j)) != len(j) or np.any(top[j] != top):
            return None
        return dev

    def refined(n):
        #A plane that maps atom i onto its partner j has the midpoint m = (r_i + r_j)/2 in the plane and the
        #half difference h = (r_i - r_j)/2 along n (m = r_i, h = 0 for an atom in the plane). The normal that
        #best does so minimizes sum (n.m)^2 - (n.h)^2 with the pairing of the candidate it refines. The
        #axis is left free: a distortion within the tolerance tilts it out of the plane by a similar angle.
        for _ in range(2):
            if deviation(n, _NEAR_MIRROR * BELGI_MIRROR_TOL) is None:
                return None
            Z = X[pairing(n)[0]]
            m, h = (X + Z) / 2, (X - Z) / 2
            n = np.linalg.eigh(m.T @ m - h.T @ h)[1][:, 0]
        return n

    rho = rho_direction(_exact_rho(v, _prefix(k)))
    found = [(g, dev) for g in (2, 1, 0) if (dev := deviation(np.eye(3)[g])) is not None]
    if found:
        mag = min(abs(rho[g]) for g, _ in found)
        g, dev = next((g, dev) for g, dev in found if abs(rho[g]) <= mag + _PLANE_TIE)
        return np.eye(3)[g], dev, g
    ti = np.flatnonzero(top)
    cand = []
    for i in ti:
        for j in ti[ti > i]:
            d = X[i] - X[j]
            r = np.linalg.norm(d)
            if like[i, j] and r > 2.0 * BELGI_MIRROR_TOL:
                cand.append(d / r)
        d = np.cross(lam, X[i])
        r = np.linalg.norm(d)
        if r > 2.0 * BELGI_MIRROR_TOL:
            cand.append(d / r)
    best = None
    for n in cand:
        n = refined(n)
        if n is not None and (dev := deviation(n)) is not None and (best is None or dev < best[1]):
            best = (n, dev)
    if best is None:
        return None
    n = best[0]
    n = n * next(np.sign(n[g]) for g in (2, 1, 0) if abs(n[g]) > _SIGN_TOL or g == 0)
    return n, best[1], None


def _reduce_bc(T):
    """The rotation about a (3 x 3) that makes D_bc of the tensor T vanish.
    Of the two such rotations, a quarter turn apart, the one with B >= C is
    returned (the smaller turn when they tie), so the labels do not swap
    between isotopologues."""
    d = T[1, 1] - T[2, 2]
    phi = 0.5 * np.arctan(2.0 * T[1, 2] / d) if d != 0.0 else (np.copysign(np.pi / 4, T[1, 2]) if T[1, 2] else 0.0)
    def turn(p):
        c, s = np.cos(p), np.sin(p)
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])

    R = turn(phi)
    U = R.T @ T @ R
    return R if U[1, 1] - U[2, 2] >= -1e-9 * np.abs(T).max() else turn(phi + np.pi / 2)


def _belgi_values(rec, k, variant, c1_frame):
    """(variant, values, info) of one rotor: the values in cm-1 by BELGI name,
    and info with the angle of rho to the nearest principal plane (deg), the
    mirror plane (see _mirror_plane), and the Cs frame's normal (its principal
    axis letter, or None) and the D_ac and D_bc (MHz) it drops."""
    if variant != 'auto' and variant not in BELGI_VARIANTS:
        raise ValueError(f'unknown variant {variant!r}; use auto or one of {", ".join(BELGI_VARIANTS)}')
    if c1_frame not in BELGI_C1_FRAMES:
        raise ValueError(f'unknown c1_frame {c1_frame!r}; use one of {", ".join(BELGI_C1_FRAMES)}')
    abc = _belgi_abc(rec)
    p = _prefix(k)
    rho = _exact_rho(rec.values, p)
    norm = np.linalg.norm(rho)
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError('BELGI needs a nonzero rho')
    tensor = lambda R: R.T @ np.diag(abc) @ R
    tested = _mirror_atoms(rec) is not None
    if not tested and variant != 'c1':
        raise ValueError('the mirror-symmetry test needs the atom.* keys, which this record lacks; '
                         'write the block from a Result, or force variant="c1"')
    mirror = _mirror_plane(rec, k) if tested else None
    if mirror is None:
        R, g = _plane_frame(rho)
    else:
        R, g = _normal_frame(rho_direction(rho), mirror[0]), mirror[2]
    T = tensor(R)
    info = {'tested': tested, 'angle': np.degrees(np.arcsin(np.abs(rho_direction(rho)).min())), 'mirror': mirror,
            'normal': None if g is None else AXES[g], 'dropped': (T[0, 2], T[1, 2])}
    resolved = variant
    if variant == 'auto':
        resolved = 'c1' if mirror is None else 'cs'
    if resolved == 'c1':
        R = vec_align([1.0, 0.0, 0.0], rho_direction(rho))
        if c1_frame == 'reduced':
            R = R @ _reduce_bc(tensor(R))
        T = tensor(R)
    out = {'OA': T[0, 0], 'B': T[1, 1], 'C': T[2, 2], 'DAB': T[0, 1]}
    if resolved == 'c1':
        out.update(DACI=T[0, 2], DBCI=T[1, 2])
    out = {name: x / CM_MHZ for name, x in out.items()}
    out['RHORHO'] = norm
    out['F'] = rec.values[p + 'F'] / CM_MHZ
    return resolved, out, info


def _belgi_block(rec, variant, rotor, c1_frame):
    k = _belgi_rotor(rec, rotor)
    meta, v = rec.metadata, rec.values
    p = _prefix(k)
    var, vals, info = _belgi_values(rec, k, variant, c1_frame)
    atoms = ' '.join(map(str, meta['rotors'][k]['atoms']))
    head = [f'rotmoments {meta["version"]} BELGI-{var.capitalize()} parameter block: '
            f'{meta["molecule"]}, {meta["isotopologue"]}',
            'cm-1 (MHz divided by 29979.2458) for the CM-1 units line; paste inside the CSTE namelist group, '
            'after any earlier values of the same names',
            f'top: rotor atoms {atoms}; axis {meta["rotors"][k]["axis_definition"]}; '
            f'I_alpha {v[p + "I_alpha"]:.6f} amu A^2; exact kinetics F {v[p + "F"]:.4f} MHz',
            f'rho {vals["RHORHO"]:.9f}; angle to the nearest principal plane {info["angle"]:.6f} deg']
    mirror = info['mirror']
    if not info['tested']:
        head.append('symmetry: not tested (the record has no atom coordinates)')
    elif mirror is None:
        head.append(f'symmetry: no mirror plane of this isotopologue contains the top axis '
                    f'(atom-image tolerance {BELGI_MIRROR_TOL} A)')
    else:
        where = (f'normal along principal axis {info["normal"]}' if info['normal'] is not None else
                 'normal ({:.6f}, {:.6f}, {:.6f}) in the principal axes'.format(*mirror[0]))
        head.append(f'symmetry: mirror plane containing the top axis, {where}; largest atom-image mismatch '
                    f'{mirror[1]:.1e} A (tolerance {BELGI_MIRROR_TOL} A)')
    nrot = len(meta['rotors'])
    if nrot > 1:
        head.append(f'rotor {k + 1} of {nrot}: the other rotors are frozen in the frame and top-top coupling '
                    'is ignored')
        for j in range(nrot):
            if j != k:
                lo, hi = sorted((k, j))
                head.append(f'coupling F({lo + 1},{hi + 1}) {v[f"coupling.F.{lo + 1}.{hi + 1}"]:.4f} MHz')
    dac, dbc = info['dropped']
    if var == 'cs':
        if mirror is None:
            head.append(f'RAM frame: a along rho; c along principal axis {info["normal"]}, the one nearest '
                        'perpendicular to rho')
        elif info['normal'] is not None:
            head.append(f'RAM frame: a along rho; c along principal axis {info["normal"]}, the normal of the '
                        'mirror plane (the rotmoments RAM frame when that is c)')
        else:
            head.append('RAM frame: a along rho; c along the normal of the mirror plane')
        head.append(f'not written (no static term in BELGI-Cs): D_ac {dac:.6f} MHz and D_bc {dbc:.6f} MHz')
        if mirror is None:
            head.append(f'warning: cs forced although no mirror plane contains the top axis; the dropped '
                        f'D_ac {dac:.6f} MHz and D_bc {dbc:.6f} MHz and the terms BELGI-Cs omits by symmetry '
                        'shift its levels')
    elif c1_frame == 'minimal':
        head.append('RAM frame: a along rho; b and c by the minimal rotation from the principal axes')
        head.append('DAB DACI and DBCI are all written; a fit can determine only two of them')
    else:
        head.append('RAM frame: a along rho; b and c rotated about a so that D_bc is zero')
        head.append('DBCI is written as zero; a fit can determine only two of DAB, DACI and DBCI')
    if v[p + 'rho_model_angle'] > SYMMETRIC_TOP_TOL:
        head.append(f'warning: rho model angle {v[p + "rho_model_angle"]:.4f} deg exceeds {SYMMETRIC_TOP_TOL} deg '
                    '(not a symmetric top); BELGI assumes a C3v top')
    head.append('not set: V3 and all higher-order and distortion terms')
    return '\n'.join([_belgi_header(h) for h in head] + [_belgi_line(n, x) for n, x in vals.items()]) + '\n'


def belgi_variant(obj, rotor=None):
    """The variant ('cs' or 'c1') that belgi_block's 'auto' resolves to: 'cs'
    when the isotopologue, with its own masses, has a mirror plane that
    contains the axis line of the top, with every atom within
    BELGI_MIRROR_TOL angstrom of the mirror image of an atom of its kind;
    'c1' otherwise. Raises ValueError for a record without atom keys. rotor: as for belgi_block."""
    rec = _record(obj)
    return _belgi_values(rec, _belgi_rotor(rec, rotor), 'auto', 'reduced')[0]


def belgi_block(obj, variant='auto', rotor=None, c1_frame='reduced'):
    """BELGI &CSTE parameter lines (OA B C DAB RHORHO F, plus DACI DBCI for
    BELGI-C1) for one rotor of one calculation, newline-terminated, in cm-1.

    obj: a Result, a Record, a table from to_table, or a record read back from
        CSV or JSON.
    variant: 'auto' (see belgi_variant), 'cs' or 'c1'. A Cs block has c along
        the normal of the mirror plane. Forcing cs on a structure without such
        a plane takes c along the principal axis nearest perpendicular to rho
        and adds a warning naming the D_ac and D_bc it drops.
    rotor: the 1-based rotor number (as in the rotorN keys); the other rotors
        are frozen in the frame. May be omitted for one rotor.
    c1_frame: the frame of a C1 block. 'reduced' turns b and c about a so
        that DBCI is zero; 'minimal' is the rotmoments RAM frame (the minimal
        rotation taking a onto rho) and writes all three of DAB, DACI and
        DBCI, of which a fit can determine two. Both give the same levels.
    Header lines name the symmetry test, the frame and the terms not set, and
    a warning follows when the rho model angle shows the top is not a
    symmetric top. Raises ValueError for an unknown option, no rotor, a linear
    molecule, a rotor number out of range, or several rotors without rotor."""
    return _belgi_block(_record(obj), variant, rotor, c1_frame)


def belgi_blocks(objs, variant='auto', rotor=None, c1_frame='reduced'):
    """One BELGI block per calculation, separated by one empty line, each with
    its own variant under 'auto'. objs: as for xiam_blocks. Raises ValueError
    for an empty list."""
    recs = _records(objs)
    if not recs:
        raise ValueError('no calculations to write')
    return '\n'.join(_belgi_block(r, variant, rotor, c1_frame) for r in recs)


#deg: rho this close to the ab plane lets ERHAM's ISCD < 0 (which forces ALPHA = 0) be written
ERHAM_PLANE_TOL = 0.01
#deg, and relative |rho|: two tops are symmetry-equivalent when rho_2 = R rho_1 within these
ERHAM_EQUIV_TOL = 0.01
ERHAM_EQUIV_RHO_TOL = 1e-4
#deg, and relative |rho| and I_alpha: a pair this close to equivalent gets a header note when it is not
ERHAM_NEAR_TOL = 1.0
ERHAM_NEAR_REL = 1e-2
#ISCD values erham_block can write; +-4 only when forced
ERHAM_ISCD = (-4, -2, -1, 1, 2, 3, 4)
#diagonal operations of the principal-axis frame, as the signs they give (a, b, c)
_ERHAM_OPS = {'C2(a)': (1, -1, -1), 'C2(b)': (-1, 1, -1), 'C2(c)': (-1, -1, 1), 'sigma(bc)': (-1, 1, 1),
              'sigma(ac)': (1, -1, 1), 'sigma(ab)': (1, 1, -1), 'i': (-1, -1, -1)}
#(relation, rho in the ab plane) -> (ISCD, NC): top 2 as ERHAM builds it from top 1 equals the exact
#top 2 of rotmoments (frame -> rotor). The +-2 and 3 rows are validated against the exact two-top
#Hamiltonian; the +-4 rows are used only when forced, because ERHAM's printed derived parameters
#for them use a different image of top 1 than its Hamiltonian. ERHAM's Hamiltonian for +-4 uses the
#inversion image -rho_1, which is the C2(c) image only when rho lies in the ab plane: a nonplanar
#C2(c) pair has no equivalent case.
_ERHAM_EQUIV = {('C2(b)', False): (2, -1), ('C2(a)', False): (2, 1), ('sigma(bc)', False): (3, -1),
                ('sigma(ac)', False): (3, 1),
                ('C2(b)', True): (-2, -1), ('sigma(bc)', True): (-2, -1),
                ('C2(a)', True): (-2, 1), ('sigma(ac)', True): (-2, 1),
                ('i', True): (-4, -1), ('C2(c)', True): (-4, -1),
                ('i', False): (4, -1)}
#ERHAM's deck for one top still needs a second top line; this is its documented placeholder
_ATOM_MASS_KEY = re.compile(r'^atom\.([A-Z][a-z]?)(\d+)\.mass$')
_ERHAM_DUMMY_TOP = '1  0.00000001  0  0.00005  0  0.0005  0'


def _erham_fmt(x, d):
    s = f'{x:.{d}f}'
    return f'{0.0:.{d}f}' if float(s) == 0.0 else s


def _wrap180(x):
    """x in degrees wrapped to (-180, 180]."""
    x = (x + 180.0) % 360.0 - 180.0
    return 180.0 if x == -180.0 else x


def _erham_select(rec, tops):
    """The 0-based indices of the rotors an ERHAM block covers, in block order."""
    n = len(rec.metadata['rotors'])
    if n == 0:
        raise ValueError('an ERHAM block needs a rotor')
    if tops is None:
        if n > 2:
            raise ValueError(f'an ERHAM block covers one or two tops; this calculation has {n}: '
                             'select with tops=(i,) or (i, j), 1-based rotor numbers')
        return list(range(n))
    tops = (tops,) if isinstance(tops, (int, np.integer)) and not isinstance(tops, bool) else tuple(tops)
    if len(tops) not in (1, 2) or any(isinstance(t, bool) or not isinstance(t, (int, np.integer)) for t in tops):
        raise ValueError(f'tops must be one or two rotor numbers, not {tops!r}')
    if len(set(tops)) != len(tops) or not all(1 <= t <= n for t in tops):
        raise ValueError(f'tops {tops!r} must be different rotor numbers from 1 to {n}')
    return [int(t) - 1 for t in tops]


def _erham_check_iscd(iscd):
    if iscd == 'auto':
        return
    if isinstance(iscd, bool) or not isinstance(iscd, (int, np.integer)) or int(iscd) not in ERHAM_ISCD:
        raise ValueError(f'unknown iscd {iscd!r}; use auto or one of {", ".join(map(str, ERHAM_ISCD))}')


def _erham_periodicity(rec, sel, periodicity):
    """N of each selected top: the given value, or 3 for a methyl-type top (its atoms after the
    first are three atoms of one element)."""
    if periodicity is not None:
        if isinstance(periodicity, bool) or not isinstance(periodicity, (int, np.integer)) or periodicity < 1:
            raise ValueError(f'periodicity must be a positive integer, not {periodicity!r}')
        return [int(periodicity)] * len(sel)
    out = []
    symbol = {int(m[2]): m[1] for m in (_ATOM_MASS_KEY.match(key) for key in rec.values) if m}
    for k in sel:
        atoms = rec.metadata['rotors'][k]['atoms']
        syms = {symbol[i] for i in atoms[1:]}
        if len(atoms) != 4 or len(syms) != 1:
            raise ValueError(f'rotor {k + 1} is not a methyl-type top: give periodicity (N of the torsional '
                             'potential)')
        out.append(3)
    return out


def _erham_tilt(rho):
    """The angle (deg) between rho and the ab plane."""
    return float(np.degrees(np.arcsin(min(1.0, abs(rho[2]) / np.linalg.norm(rho)))))


def _erham_angles(rho, projected):
    """(|rho|, BETA, ALPHA) with rho = |rho| (cos BETA, sin BETA cos ALPHA, sin BETA sin ALPHA) in
    (a, b, c): ALPHA = atan(rho_c / rho_b) in [-90, 90] deg and BETA signed by rho_b. projected:
    rho is replaced by its ab-plane direction (ALPHA = 0), as ERHAM does for ISCD < 0."""
    r = float(np.linalg.norm(rho))
    u = np.where(np.abs(rho) < 1e-12 * r, 0.0, rho) / r
    if projected:
        return r, float(np.degrees(np.arctan2(u[1], u[0]))), 0.0
    if u[1] == 0.0:
        return r, float(np.degrees(np.arccos(np.clip(u[0], -1, 1)))), 90.0 if u[2] >= 0 else -90.0
    return (r, float(np.degrees(np.arccos(np.clip(u[0], -1, 1))) * np.sign(u[1])),
            float(np.degrees(np.arctan(u[2] / u[1]))))


def _erham_relations(r1, r2, ialpha=None, ns=None):
    """The diagonal operations R of the principal axes with rho_2 = R rho_1 (angle within
    ERHAM_EQUIV_TOL, |rho| within ERHAM_EQUIV_RHO_TOL), in _ERHAM_OPS order. ERHAM builds top 2
    from top 1, so the relation also needs equal I_alpha (same relative tolerance) and equal N
    when those are given."""
    n1, n2 = np.linalg.norm(r1), np.linalg.norm(r2)
    if abs(n1 - n2) > ERHAM_EQUIV_RHO_TOL * max(n1, n2):
        return []
    if ialpha is not None and abs(ialpha[0] - ialpha[1]) > ERHAM_EQUIV_RHO_TOL * max(ialpha):
        return []
    if ns is not None and ns[0] != ns[1]:
        return []
    return [k for k, d in _ERHAM_OPS.items()
            if np.degrees(np.arccos(np.clip(np.dot(np.array(d) * r1, r2) / (n1 * n2), -1, 1))) <= ERHAM_EQUIV_TOL]


def _erham_derived(abc, rhos):
    """What ERHAM prints from RHO, BETA, ALPHA, A, B, C: I_alpha = |I rho| (amu A^2) and the
    F-numbers in MHz: F for one top, F1, F2, F' for two."""
    inertia = amuMHz / np.asarray(abc)
    ang = [inertia * r for r in rhos]
    ia = [float(np.linalg.norm(x)) for x in ang]
    r11 = ia[0] - rhos[0] @ ang[0]
    if len(rhos) == 1:
        return ia, [amuMHz / r11]
    r22 = ia[1] - rhos[1] @ ang[1]
    r12 = -rhos[0] @ ang[1]
    det = r11 * r22 - r12 ** 2
    return ia, [amuMHz * r22 / det, amuMHz * r11 / det, -amuMHz * r12 / det]


def _erham_rhos(rec, sel):
    rhos = [_exact_rho(rec.values, _prefix(k)) for k in sel]
    for k, r in zip(sel, rhos):
        if not np.all(np.isfinite(r)) or np.linalg.norm(r) == 0.0:
            raise ValueError(f'ERHAM needs a nonzero rho; rotor {k + 1} has none')
    return rhos


def _erham_check_projectable(rhos, code):
    """ISCD < 0 keeps only the ab-plane part of rho, which must not vanish."""
    for n, r in enumerate(rhos, 1):
        if np.hypot(r[0], r[1]) <= 1e-9 * np.linalg.norm(r):
            raise ValueError(f'iscd {code} keeps only the ab-plane part of rho, and rho of top {n} lies along c')


def _erham_resolve(rhos, iscd, ialpha=None, ns=None):
    """(ISCD, NC, relation, projected): relation is the symmetry operation of the equivalent-top
    case (None otherwise); projected is True when ISCD < 0 puts rho into the ab plane. ialpha and
    ns (per top) enter the equivalence test as in _erham_relations."""
    planar_rho = all(_erham_tilt(r) <= ERHAM_PLANE_TOL for r in rhos)
    if len(rhos) == 1:
        code = (-1 if planar_rho else 1) if iscd == 'auto' else int(iscd)
        if code not in (-1, 1):
            raise ValueError(f'iscd {code} needs two tops; one top takes -1 or 1')
        return code, -1, None, code < 0
    rel = _erham_relations(*rhos, ialpha, ns)
    if iscd == 'auto':
        for k in rel:
            code_nc = _ERHAM_EQUIV.get((k, planar_rho))
            if code_nc and abs(code_nc[0]) != 4:
                return (*code_nc, k, code_nc[0] < 0)
        code = -1 if planar_rho else 1
        return code, -1, None, code < 0
    code = int(iscd)
    if abs(code) == 1:
        return code, -1, None, code < 0
    for k in rel:
        code_nc = _ERHAM_EQUIV.get((k, code < 0))
        if code_nc and code_nc[0] == code:
            return (*code_nc, k, code < 0)
    raise ValueError(f'iscd {code} needs two symmetry-equivalent tops related by an operation it covers; the '
                     f'selected tops are related by {"/".join(rel) if rel else "none of the principal-axis operations"}')


def _erham_kinetics(rec, sel, periodicity):
    """(I_alpha, N) of the two selected tops for the equivalence test; (None, None) for one top."""
    if len(sel) != 2:
        return None, None
    return [rec.values[_prefix(k) + 'I_alpha'] for k in sel], _erham_periodicity(rec, sel, periodicity)


def _erham_near_relation(rhos, ialpha, ns, planar):
    """(relation, angle in deg) of the auto-eligible equivalent-top relation nearest to
    rho_2 = R rho_1 when the pair is close to equivalent (angle within ERHAM_NEAR_TOL, |rho| and
    I_alpha within ERHAM_NEAR_REL, equal N), else None."""
    n1, n2 = np.linalg.norm(rhos[0]), np.linalg.norm(rhos[1])
    if (abs(n1 - n2) > ERHAM_NEAR_REL * max(n1, n2) or ns[0] != ns[1]
            or abs(ialpha[0] - ialpha[1]) > ERHAM_NEAR_REL * max(ialpha)):
        return None
    best = None
    for k, d in _ERHAM_OPS.items():
        code_nc = _ERHAM_EQUIV.get((k, planar))
        if not code_nc or abs(code_nc[0]) == 4:
            continue
        ang = float(np.degrees(np.arccos(np.clip(np.dot(np.array(d) * rhos[0], rhos[1]) / (n1 * n2), -1, 1))))
        if best is None or ang < best[1]:
            best = (k, ang)
    return best if best and best[1] <= ERHAM_NEAR_TOL else None


def erham_symmetry(obj, tops=None, periodicity=None):
    """(ISCD, NC, relation) that erham_block's iscd='auto' resolves to for the selected tops.
    relation is the principal-axis operation ('C2(a)', 'C2(b)', 'sigma(bc)' or 'sigma(ac)') that
    maps rho_1 onto rho_2 for symmetry-equivalent tops, which ERHAM builds from top 1 alone, and
    None for one top and for non-equivalent tops. Equivalent tops have the rho relation, equal
    I_alpha and equal N. tops, periodicity: as for erham_block. Raises ValueError as erham_block
    does for the selection."""
    rec = _record(obj)
    sel = _erham_select(rec, tops)
    code, nc, rel, _ = _erham_resolve(_erham_rhos(rec, sel), 'auto', *_erham_kinetics(rec, sel, periodicity))
    return code, nc, rel


def _erham_header(text):
    text = ''.join(c if ' ' <= c <= '~' else '?' for c in '! ' + text)
    return text[:HEADER_MAX]


def _erham_line(n, r, b, a, ivalp, label):
    return f'{n}  {_erham_fmt(r, 12)}  1  {_erham_fmt(b, 10)}  1  {_erham_fmt(a, 10)}  {ivalp}   {label}'


def _erham_block(rec, tops, iscd, periodicity):
    _erham_check_iscd(iscd)
    meta, v = rec.metadata, rec.values
    sel = _erham_select(rec, tops)
    abc = _rotational_constants(rec, 'ERHAM')
    ns = _erham_periodicity(rec, sel, periodicity)
    rhos = _erham_rhos(rec, sel)
    code, nc, rel, projected = _erham_resolve(rhos, iscd, *_erham_kinetics(rec, sel, periodicity))
    if projected:
        _erham_check_projectable(rhos, code)
    tilt = [_erham_tilt(r) for r in rhos]
    ivalp = 0 if code < 0 else 1
    two = len(sel) == 2
    equivalent = abs(code) >= 2
    p = [_prefix(k) for k in sel]

    head = [f'rotmoments {meta["version"]} ERHAM parameter lines: {meta["molecule"]}, {meta["isotopologue"]}',
            'not ERHAM input: ERHAM decks have no comment syntax; delete every line that starts with ! '
            'before pasting']
    if not two:
        why = f'one top; rho is {tilt[0]:.6f} deg out of the ab plane'
    elif equivalent:
        why = f'equivalent tops: ERHAM builds top 2 from top 1 as its {rel} image'
    else:
        why = (f'non-equivalent tops; rho is {tilt[0]:.6f} and {tilt[1]:.6f} deg out of the ab plane; NC = -1 '
               'makes ERHAM use 180 - BETA2 for top 2')
    head.append(f'input 2 (line 2 of the deck): ISCD = {code}, NC = {nc}; {why}')
    if two and not equivalent and iscd == 'auto':
        near = _erham_near_relation(rhos, *_erham_kinetics(rec, sel, periodicity),
                                    all(t <= ERHAM_PLANE_TOL for t in tilt))
        if near:
            if near[1] > ERHAM_EQUIV_TOL:
                head.append(f'tops 1 and 2 are within {near[1]:.3g} deg of the {near[0]} relation; equivalent-top '
                            f'ISCD needs {ERHAM_EQUIV_TOL} deg (symmetrize the structure to use it)')
            else:
                head.append(f'tops 1 and 2 follow the {near[0]} relation in direction, but |rho|, I_alpha or N '
                            f'differ more than the {ERHAM_EQUIV_RHO_TOL} relative tolerance of equivalent-top ISCD')
    head.append(f'paste the data lines below as input 3{"a and 3b" if two and not equivalent else "a"} and the '
                'A B C line of input 4; angles refer to the principal axes z = a, x = b, y = c')
    for n, k in enumerate(sel, 1):
        rotor = meta['rotors'][k]
        head.append(f'top {n} is rotor {k + 1}: atoms {",".join(map(str, rotor["atoms"]))}, axis '
                    f'{rotor["axis_definition"]}, N = {ns[n - 1]}; exact rho = RHO (cos BETA, sin BETA cos ALPHA, '
                    'sin BETA sin ALPHA) in (a, b, c)')
    lines = []
    r1, b1, a1 = _erham_angles(rhos[0], projected)
    lines.append(_erham_line(ns[0], r1, b1, a1, ivalp, 'top 1  N RHO IVRHO BETA IVBET ALPHA IVALP'))
    if not two:
        lines.append(_ERHAM_DUMMY_TOP + '   no second top (ERHAM manual section H)')
    elif not equivalent:
        r2, b2, a2 = _erham_angles(rhos[1], projected)
        lines.append(_erham_line(ns[1], r2, _wrap180(180.0 - b2), a2, ivalp, 'top 2  BETA2 = 180 - beta_2'))
        head.append(f'top 2: the BETA of its exact rho is {_erham_fmt(b2, 6)} deg; the line holds 180 minus it')
    lines.append(f'{abc[0]:.6f}  {abc[1]:.6f}  {abc[2]:.6f}')

    #ERHAM works with the ab-plane projection of rho (keeping |rho|) when ISCD < 0
    used = [np.linalg.norm(r) * np.array([r[0], r[1], 0.0]) / np.hypot(r[0], r[1]) if projected else r
            for r in rhos]
    ia, fnum = _erham_derived(abc, used)
    if two:
        exact_f = _pair_matrices(rec, sel)[1]
        names = "F1 F2 F'"
        derived_f = ', '.join(f'{x:.2f}' for x in fnum)
        exact_txt = ', '.join(f'{x:.2f}' for x in (exact_f[0, 0], exact_f[1, 1], exact_f[0, 1]))
    else:
        names, derived_f, exact_txt = 'F', f'{fnum[0]:.2f}', f'{v[p[0] + "F"]:.2f}'
    if abs(code) != 4:
        head.append('ERHAM derives: I_alpha ' + ', '.join(f'{x:.6f}' for x in ia) + f' amu A^2; {names} {derived_f} MHz')
    head.append('rotmoments exact: I_alpha ' + ', '.join(f'{v[q + "I_alpha"]:.6f}' for q in p)
                + f' amu A^2; {names} {exact_txt} MHz')
    nrot = len(meta['rotors'])
    if nrot > len(sel):
        head.append(f'the {nrot - len(sel)} other rotor{"s" if nrot - len(sel) > 1 else ""} of this calculation '
                    f'{"are" if nrot - len(sel) > 1 else "is"} frozen in the frame')
    for k, q in zip(sel, p):
        angle = v[q + 'rho_model_angle']
        if angle > SYMMETRIC_TOP_TOL:
            head.append(f'warning: rotor {k + 1} rho model angle {angle:.4f} deg exceeds {SYMMETRIC_TOP_TOL} deg '
                        '(not a symmetric top on its own axis): the block is exact,')
            masses = {v[f'atom.{m[1]}{m[2]}.mass'] for m in (_ATOM_MASS_KEY.match(key) for key in v)
                      if m and int(m[2]) in meta['rotors'][k]['atoms'][1:]}
            #unequal masses make the minima of the torsional potential inequivalent
            head.append('but ERHAM derives I_alpha and F as if it were one'
                        + (', and assumes equivalent minima' if len(masses) > 1 else ''))
    if projected and not all(t <= ERHAM_PLANE_TOL for t in tilt):
        head.append(f'warning: ISCD {code} forces ALPHA = 0 although rho is ' + ' and '.join(f'{t:.6f}' for t in tilt)
                    + f' deg out of the ab plane (limit {ERHAM_PLANE_TOL}); that component is dropped')
    if abs(code) == 4:
        head.append('warning: ISCD +-4: the derived parameters ERHAM prints use a different image of top 1 than '
                    'its Hamiltonian uses; the levels are right, the printed F is not')
    head.append('input 4: the last line is A B C in MHz; it follows JMIN JMAX FMN FMX THRES')
    head.append('not set: distortion constants, tunneling parameters (eps), dipole components')
    return '\n'.join([_erham_header(h) for h in head] + lines) + '\n'


def erham_block(obj, tops=None, iscd='auto', periodicity=None):
    """ERHAM parameter lines for one calculation, newline-terminated: the data lines of input 3a
    (and 3b), N RHO IVRHO BETA IVBET ALPHA IVALP per top, and the A B C line of input 4.
    Header lines start with `! ` and are not ERHAM input: ERHAM decks have no comment syntax, so
    they must be deleted before the lines are pasted. They state the ISCD and NC for input 2.

    RHO, BETA and ALPHA come from the exact rho vector of each top, rho = RHO (cos BETA,
    sin BETA cos ALPHA, sin BETA sin ALPHA) in the principal axes z = a, x = b, y = c, with ALPHA
    in [-90, 90] deg and BETA signed; ERHAM derives F itself, and A, B, C are the rigid values
    (MHz). RHO and BETA are written as fit parameters, ALPHA only for ISCD > 0 (ISCD < 0 forces
    ALPHA = 0 in ERHAM). Tunneling parameters, distortion and dipoles are the user's.

    obj: a Result, a Record, a table from to_table, or a record read back from CSV or JSON.
    tops: 1-based rotor numbers (as in the rotorN keys), (i,) or (i, j) in block order; the other
        rotors are frozen in the frame. May be omitted for one or two rotors.
    iscd: 'auto' or a value of ERHAM_ISCD. auto: one top gets -1 when rho lies in the ab plane
        (ERHAM_PLANE_TOL) and 1 otherwise; two tops get the symmetry-equivalent case (ISCD -2, 2
        or 3 with NC +-1, one data line) when rho_2 is a principal-axis image of rho_1, else
        non-equivalent tops (-1 or 1, NC = -1, BETA2 = 180 - beta_2 so that ERHAM's species labels
        follow rotmoments' frame-to-rotor convention). Forcing -1 on a nonplanar rho warns;
        forcing an equivalent-top value the tops do not satisfy raises ValueError. +-4 is never
        chosen by auto and warns when forced.
    periodicity: N of the torsional potential for every top; omitted, 3 for a methyl-type top
        (three atoms of one element after the first) and ValueError otherwise.
    Raises ValueError for an unknown option, no rotor, a linear molecule, a bad selection or more
    than two rotors without tops."""
    return _erham_block(_record(obj), tops, iscd, periodicity)


def erham_blocks(objs, tops=None, iscd='auto', periodicity=None):
    """One ERHAM block per calculation, separated by one empty line, with ISCD and NC resolved
    for each isotopologue under 'auto'. objs: as for xiam_blocks. Raises ValueError for an empty
    list."""
    recs = _records(objs)
    if not recs:
        raise ValueError('no calculations to write')
    return '\n'.join(_erham_block(r, tops, iscd, periodicity) for r in recs)
