"""Fitting-program input: parameter blocks for XIAM and BELGI (Kisiel's PROSPE
page, http://info.ifpan.edu.pl/~kisiel/prospe.htm).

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
Header lines start with `! `, which the namelist reader skips.
"""
import numpy as np
import pandas as pd

from .inertia import amuMHz, vec_align
from .results import REPRESENTATIONS as REP_AXES
from .results import rho_direction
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


BELGI_VARIANTS = ('cs', 'c1')
BELGI_C1_FRAMES = ('minimal', 'reduced')
#MHz: 'auto' chooses BELGI-C1 when the D_ac or D_bc that BELGI-Cs cannot represent exceeds this
BELGI_CS_TOL = 1.0
CM_MHZ = 29979.2458
#direction-cosine spread within which principal axes count as equally near the plane of the top
_PLANE_TIE = 1e-6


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


def _plane_frame(rho):
    """Columns (a, b, c) of the frame for BELGI-Cs: a along rho (rho_a >= 0)
    and c along the principal axis nearest perpendicular to rho (the normal of
    the symmetry plane of a Cs molecule), orthogonalized against a, with
    b = c x a. Ties go to c, then b, then a. Also returns that principal axis'
    index."""
    a = rho_direction(rho)
    mag = np.abs(a)
    g = next(i for i in (2, 1, 0) if mag[i] <= mag.min() + _PLANE_TIE)
    c = np.zeros(3)
    c[g] = 1.0
    c -= (c @ a) * a
    c /= np.linalg.norm(c)
    return np.column_stack([a, np.cross(c, a), c]), g


def _reduce_bc(T):
    """The rotation about a (3 x 3) that makes D_bc of the tensor T vanish,
    the smaller of the two such rotations."""
    d = T[1, 1] - T[2, 2]
    phi = 0.5 * np.arctan(2.0 * T[1, 2] / d) if d != 0.0 else np.copysign(np.pi / 4, T[1, 2])
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _belgi_values(rec, k, variant, c1_frame):
    """(variant, values, info) of one rotor: the values in cm-1 by BELGI name,
    info with the angle of rho to the nearest principal plane (deg), the D_ac
    and D_bc (MHz) that BELGI-Cs drops and the principal axis normal to the
    Cs plane frame's plane."""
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
    R, g = _plane_frame(rho)
    T = tensor(R)
    dropped = (T[0, 2], T[1, 2])
    angle = np.degrees(np.arcsin(np.abs(rho_direction(rho)).min()))
    resolved = variant
    if variant == 'auto':
        resolved = 'c1' if max(abs(dropped[0]), abs(dropped[1])) > BELGI_CS_TOL else 'cs'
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
    return resolved, out, {'angle': angle, 'dropped': dropped, 'normal': AXES[g]}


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
        head.append(f'RAM frame: a along rho; c along principal axis {info["normal"]}, the normal of the plane '
                    'of the top (the rotmoments RAM frame when that is c)')
        head.append(f'not written (no static term in BELGI-Cs): D_ac {dac:.6f} MHz and D_bc {dbc:.6f} MHz')
        if variant == 'cs' and max(abs(dac), abs(dbc)) > BELGI_CS_TOL:
            head.append(f'warning: cs forced although D_ac {dac:.6f} MHz and D_bc {dbc:.6f} MHz exceed '
                        f'{BELGI_CS_TOL} MHz; the molecule is not Cs and the dropped terms shift its levels')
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
    """The variant ('cs' or 'c1') that belgi_block's 'auto' resolves to: 'c1'
    when the D_ac or D_bc that BELGI-Cs cannot represent (in the frame with a
    along rho and c along the principal axis normal to the plane of the top)
    exceeds BELGI_CS_TOL MHz. rotor: as for belgi_block."""
    rec = _record(obj)
    return _belgi_values(rec, _belgi_rotor(rec, rotor), 'auto', 'minimal')[0]


def belgi_block(obj, variant='auto', rotor=None, c1_frame='minimal'):
    """BELGI &CSTE parameter lines (OA B C DAB RHORHO F, plus DACI DBCI for
    BELGI-C1) for one rotor of one calculation, newline-terminated, in cm-1.

    obj: a Result, a Record, a table from to_table, or a record read back from
        CSV or JSON.
    variant: 'auto' (see belgi_variant), 'cs' or 'c1'. Forcing cs on a
        molecule whose dropped D_ac, D_bc exceed BELGI_CS_TOL adds a warning.
    rotor: the 1-based rotor number (as in the rotorN keys); the other rotors
        are frozen in the frame. May be omitted for one rotor.
    c1_frame: the frame of a C1 block. 'minimal' is the rotmoments RAM frame
        (the minimal rotation taking a onto rho) and writes all three of DAB,
        DACI and DBCI, of which a fit can determine two; 'reduced' also turns
        b and c about a so that DBCI is zero. Both give the same levels.
    Header lines name the frame and the terms not set, and a warning follows
    when the rho model angle shows the top is not a symmetric top. Raises
    ValueError for an unknown option, no rotor, a linear molecule, a rotor
    number out of range, or several rotors without rotor."""
    return _belgi_block(_record(obj), variant, rotor, c1_frame)


def belgi_blocks(objs, variant='auto', rotor=None, c1_frame='minimal'):
    """One BELGI block per calculation, separated by one empty line, each with
    its own variant under 'auto'. objs: as for xiam_blocks. Raises ValueError
    for an empty list."""
    recs = _records(objs)
    if not recs:
        raise ValueError('no calculations to write')
    return '\n'.join(_belgi_block(r, variant, rotor, c1_frame) for r in recs)
