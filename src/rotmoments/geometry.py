"""Molecular geometries: the Geometry record and its readers.

`read_geometry` and `read_frames` read xyz and allxyz files and program
outputs. Atom identifiers in xyz files follow `elements.parse_atom_token`.
Dummy atoms (X, XX) and ghost atoms (ORCA `Sym : x y z` and the labels GH, GX
and Bq in xyz files, a zero nuclear charge in ORCA's A.U. table) are removed,
so atom indices count only real nuclei and match the `atom.<Sym><i>` keys.
`READERS` maps a format name to its frame reader, the plug point for further
formats.
"""
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .elements import Atom, elements, is_dummy_token, is_ghost_token, parse_atom_token

INPUT_FORMATS = ('auto', 'xyz', 'orca', 'gaussian', 'fchk', 'cfour', 'molden')
UNITS = ('angstrom', 'bohr')
_SNIFF_LINES = 300


class GeometryError(ValueError):
    """An unreadable geometry file; `path` and `line` (1-based) locate it."""

    def __init__(self, message, path=None, line=None):
        self.path = None if path is None else str(path)
        self.line = line
        loc = ''
        if self.path is not None:
            loc = self.path if line is None else f'{self.path}:{line}'
            loc += ': '
        super().__init__(loc + message)


class GeometryWarning(UserWarning):
    """A recoverable oddity in a geometry file."""


@dataclass(frozen=True, eq=False)
class Geometry:
    """Atoms of one frame, in file units.

    `mass_numbers` is None per atom for the most abundant isotope. `dropped`
    lists (file index, token) of the dummies and ghosts removed from the frame.
    `converged_frame` is the index of the frame printed at the last convergence
    marker of a program output, else None.
    """
    symbols: tuple
    mass_numbers: tuple
    coords: np.ndarray
    units: str
    name: str
    path: str
    format: str
    frame: int
    nframes: int
    dropped: tuple = ()
    converged_frame: int = None

    @property
    def natoms(self):
        return len(self.symbols)

    def atoms(self):
        """One `Atom` per atom, with the isotopes the file states."""
        return [Atom(s, m) for s, m in zip(self.symbols, self.mass_numbers)]


def detect_format(path):
    """Format name of `path` from its extension, else from its contents."""
    path = str(path)
    ext = Path(path).suffix.lower()
    if ext in ('.xyz', '.allxyz'):
        return 'xyz'
    if ext == '.molden':
        return 'molden'
    if ext in ('.fchk', '.fch'):
        return _unsupported('fchk', path)
    try:
        with open(path, 'r', errors='replace') as f:
            head = [next(f, '') for _ in range(_SNIFF_LINES)]
    except OSError as e:
        raise GeometryError(f'cannot read file ({e.strerror})', path) from e
    text = ''.join(head)
    found = []
    if '* O   R   C   A *' in text:
        found.append('orca')
    if 'Entering Gaussian System' in text or 'Gaussian, Inc.' in text:
        found.append('gaussian')
    if 'CFOUR Coupled-Cluster techniques for Computational Chemistry' in text:
        found.append('cfour')
    if next((ln.strip().lower() for ln in head if ln.strip()), '') == '[molden format]':
        found.append('molden')
    if any(ln.startswith('Number of atoms') and ln.split()[3:4] == ['I'] for ln in head[1:10]):
        found.append('fchk')
    first = head[0].split()
    if len(first) == 1 and first[0].isdigit():
        found.append('xyz')
    if len(found) == 1:
        return found[0] if found[0] in ('xyz', 'orca', 'cfour', 'molden') else _unsupported(found[0], path)
    what = 'matches several formats' if found else 'matches no known format'
    raise GeometryError(f"cannot tell the format from the extension {ext!r} or the contents "
                        f"({what}); pass the input format explicitly", path)


def _unsupported(fmt, path):
    raise GeometryError(f"{fmt} input is not supported yet", path)


def _atom_line(tokens, path, lineno):
    """Parse one atom line into (symbol, mass number, coords) or a dropped marker.

    Returns ('dropped', token, silent) for dummies and ghosts.
    """
    tok = tokens[0]
    if is_dummy_token(tok):
        return ('dropped', tok, True)
    if is_ghost_token(tok) or (len(tokens) >= 5 and tokens[1] == ':'):
        return ('dropped', tok, False)
    if len(tokens) < 4:
        raise GeometryError("expected 'symbol x y z [mass number]', got "
                            f"{' '.join(tokens)!r}", path, lineno)
    try:
        sym, label_mn = parse_atom_token(tok)
    except ValueError as e:
        raise GeometryError(str(e), path, lineno) from e
    try:
        xyz = [float(t) for t in tokens[1:4]]
    except ValueError as e:
        raise GeometryError("expected 'symbol x y z [mass number]', got "
                            f"{' '.join(tokens)!r}", path, lineno) from e
    col_mn = None
    if len(tokens) == 5:
        try:
            col_mn = int(tokens[4])
        except ValueError as e:
            raise GeometryError(f'mass number {tokens[4]!r} in column 5 is not an integer',
                                path, lineno) from e
    if label_mn is not None and col_mn is not None and label_mn != col_mn:
        raise GeometryError(f'{tok!r} conflicts with mass number {col_mn} in column 5',
                            path, lineno)
    mn = col_mn if col_mn is not None else label_mn
    if mn is not None and mn not in elements[sym]['isotopes']:
        raise GeometryError(f'{sym} has no isotope with mass number {mn}', path, lineno)
    return (sym, mn, xyz)


def _parse_atoms(rows, path):
    """rows: [(file line number, line)] of one frame -> arrays and the dropped list."""
    syms, mns, xyz, dropped = [], [], [], []
    for k, (lineno, line) in enumerate(rows):
        tokens = line.split()
        if not tokens:
            raise GeometryError("expected 'symbol x y z [mass number]', got a blank line",
                                path, lineno)
        out = _atom_line(tokens, path, lineno)
        if out[0] == 'dropped':
            dropped.append((k, out[1], out[2], lineno))
            continue
        syms.append(out[0])
        mns.append(out[1])
        xyz.append(out[2])
    ghosts = [d for d in dropped if not d[2]]
    if ghosts:
        listing = ', '.join(f'{t} (atom {k}, line {ln})' for k, t, _, ln in ghosts)
        warnings.warn(GeometryWarning(
            f'{path}: ghost atoms removed: {listing}; atom indices after them differ '
            'from the file numbering'), stacklevel=4)
    if not syms:
        raise GeometryError('no atoms in the frame', path, rows[0][0] if rows else None)
    coords = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    return tuple(syms), tuple(mns), coords, tuple((k, t) for k, t, _, _ in dropped)


class _Strict(Exception):
    """The file is not a sequence of count-delimited frames."""

    def __init__(self, message, line):
        super().__init__(message)
        self.line = line


def _strict_frames(lines):
    """([(comment, [(lineno, line)])], truncated) for count-delimited frames.

    `truncated` is the (count line number, atoms declared, atom lines present)
    of a last frame cut short by the end of the file, else None. Only a short
    frame after at least one complete frame, with no count line or '>' after
    it, counts as truncated; any other short frame raises _Strict.
    """
    frames = []
    i = 0
    n_lines = len(lines)
    while i < n_lines:
        if lines[i].strip() == '>':
            i += 1
            continue
        tok = lines[i].split()
        if len(tok) != 1 or not tok[0].isdigit():
            raise _Strict(f'expected an atom count, got {lines[i].strip()!r}', i + 1)
        n = int(tok[0])
        if n < 1:
            raise _Strict(f'frame {len(frames)} declares {n} atoms', i + 1)
        have = n_lines - (i + 2)
        if have < n:
            tail = (ln.strip() for ln in lines[i + 2:])
            if frames and not any(t == '>' or t.isdigit() for t in tail):
                return frames, (i + 1, n, max(have, 0))
            raise _Strict(f'frame {len(frames)} declares {n} atoms but {max(have, 0)} '
                          'atom lines follow', i + 1)
        rows = [(i + 3 + k, lines[i + 2 + k]) for k in range(n)]
        frames.append((lines[i + 1], rows))
        i += 2 + n
    if not frames:
        raise _Strict('no frames', 1)
    return frames, None


def _read_xyz_frames(path, units='angstrom', one_based=False):
    try:
        with open(path, 'r') as f:
            text = f.read()
    except OSError as e:
        raise GeometryError(f'cannot read file ({e.strerror})', path) from e
    except UnicodeDecodeError as e:
        raise GeometryError('not a text file', path) from e
    lines = text.splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    stem = Path(path).stem
    try:
        frames, truncated = _strict_frames(lines)
    except _Strict as err:
        first = lines[0].split() if lines else []
        if len(lines) < 3:
            raise GeometryError('no geometry found (expected a count line, a comment line '
                                'and atom lines)', path) from None
        try:
            frames = [(lines[1], [(k + 3, ln) for k, ln in enumerate(lines[2:])])]
            parsed = [_parse_atoms(frames[0][1], path)]
        except GeometryError:
            if len(first) == 1 and first[0].isdigit():
                raise GeometryError(str(err), path, err.line) from None
            raise
        warnings.warn(GeometryWarning(
            f'{path}: the atom count line is missing or disagrees with the atom lines '
            f'({err}); reading line 2 as the name and every later line as an atom'),
            stacklevel=3)
    else:
        parsed = [_parse_atoms(rows, path) for _, rows in frames]
        if truncated is not None:
            line, n, have = truncated
            warnings.warn(GeometryWarning(
                f'{path}:{line}: the last frame declares {n} atoms but only {have} atom lines '
                f'follow; it was skipped, leaving {len(frames)} '
                f'frame{"s" if len(frames) != 1 else ""}'), stacklevel=3)
    nframes = len(frames)
    out = []
    for k, ((comment, _), (syms, mns, coords, dropped)) in enumerate(zip(frames, parsed)):
        name = (comment.strip() or stem) if nframes == 1 else stem
        coords.flags.writeable = False
        out.append(Geometry(syms, mns, coords, units, name, str(path), 'xyz', k, nframes,
                            dropped))
    return out


_ORCA_ANG = 'CARTESIAN COORDINATES (ANGSTROEM)'
_ORCA_AU = 'CARTESIAN COORDINATES (A.U.)'
_ORCA_FINAL = 'FINAL ENERGY EVALUATION AT THE STATIONARY POINT'
_CONVERGED_TOL = 1e-6


def _is_rule(line):
    s = line.strip()
    return bool(s) and set(s) <= {'-'}


def _ruled_table(lines, header, rules=3, path=None):
    """Rows of the dashed-rule table whose header line is lines[header].

    The table is the header, a rule, column-heading lines, a rule, the rows and
    a closing rule (`rules` rules in all: CFOUR's QCOMP tables and Gaussian's
    orientation tables). Returns ([(line number, line)], complete); `complete`
    is False only when the file ends before the closing rule. Anything but a
    rule where the first rule belongs is a GeometryError.
    """
    n_rules = 0
    rows = []
    for i in range(header + 1, len(lines)):
        if _is_rule(lines[i]):
            n_rules += 1
            if n_rules == rules:
                return rows, True
        elif n_rules == 0:
            raise GeometryError(f'expected a dashed rule under {lines[header].strip()!r}, '
                                f'got {lines[i].strip()!r}', path, i + 1)
        elif n_rules == rules - 1:
            rows.append((i + 1, lines[i]))
    return rows, False


def _orca_table(lines, header, path):
    """Rows under the dashed rule below lines[header], up to a blank line.

    Returns ([(line number, line)], complete); `complete` is False only when
    the file ends before the blank line. A missing rule is a GeometryError.
    """
    if header + 1 >= len(lines):
        return [], False
    if not _is_rule(lines[header + 1]):
        raise GeometryError(f'expected a dashed rule under {lines[header].strip()!r}, '
                            f'got {lines[header + 1].strip()!r}', path, header + 2)
    rows = []
    for i in range(header + 2, len(lines)):
        if not lines[i].strip():
            return rows, True
        rows.append((i + 1, lines[i]))
    return rows, False


def _orca_frame(lines, a, au_header, path):
    """(symbols, coords, dropped) of the ANGSTROEM block at lines[a].

    Returns None when the block or the A.U. block after it is cut off by the
    end of the file.

    The A.U. block that follows gives each atom's nuclear charge: ZA is zero for
    ghost and dummy atoms, which the ANGSTROEM block prints like real ones. A
    missing A.U. block is an error unless the file ends first: without it a
    ghost would be read as an atom, and skipping the block would silently
    select an earlier geometry.
    """
    rows, done = _orca_table(lines, a, path)
    if not done:
        return None
    if au_header is None:
        rest = lines[rows[-1][0] if rows else a + 2:]
        if all(not ln.strip() or _is_rule(ln) for ln in rest):
            return None
        raise GeometryError(f'ANGSTROEM block at line {a + 1} is not followed by its '
                            'A.U. block', path, a + 1)
    au_rows, au_done = _orca_table(lines, au_header, path)
    if not au_done:
        return None
    au_rows = au_rows[1:]
    if len(au_rows) != len(rows):
        raise GeometryError(f'ANGSTROEM block at line {a + 1} has {len(rows)} atoms, '
                            f'the following A.U. block has {len(au_rows)}', path, au_header + 1)
    syms, xyz, dropped = [], [], []
    for idx, ((ln, row), (ln_au, row_au)) in enumerate(zip(rows, au_rows)):
        t, t_au = row.split(), row_au.split()
        if len(t) != 4:
            raise GeometryError(f"expected 'symbol x y z', got {row.strip()!r}", path, ln)
        if len(t_au) != 8 or t_au[1] != t[0]:
            raise GeometryError(f'A.U. row {row_au.strip()!r} does not match atom {t[0]!r} '
                                'of the ANGSTROEM block', path, ln_au)
        try:
            za = float(t_au[2])
            x = [float(v) for v in t[1:4]]
        except ValueError as e:
            raise GeometryError(f"expected 'symbol x y z', got {row.strip()!r}", path, ln) from e
        if za == 0:
            dropped.append((idx, t[0]))
            continue
        try:
            sym = parse_atom_token(t[0])[0]
        except ValueError as e:
            raise GeometryError(str(e), path, ln) from e
        syms.append(sym)
        xyz.append(x)
    if not syms:
        raise GeometryError('no atoms in the frame', path, a + 1)
    return tuple(syms), np.asarray(xyz, dtype=np.float64).reshape(-1, 3), \
        tuple(dropped)


def _warn_truncated(path, line, n, one_based, stacklevel):
    """Warn that the geometry block at `line` ends the file unfinished and was
    skipped, leaving `n` complete frames."""
    rng = f'frames are {one_based}-{n - 1 + one_based}' if n else 'no complete frame remains'
    warnings.warn(GeometryWarning(
        f'{path}:{line}: incomplete geometry block at the end of the file was '
        f'skipped; {rng}'), stacklevel=stacklevel)


def _stated_isotope_warning(path, symbols, stated, one_based, program):
    """Warn that a program output assigns isotopes, which are read only from -i.

    `stated` is [(atom index, mass number or mass in u)] for the atoms of the
    output whose isotope is not the most abundant one; an int is a mass number
    and a float a mass that matches no isotope. The message shows the matching
    `-i` specification.
    """
    if not stated:
        return
    parts, spec = [], []
    for k, v in stated:
        sym = symbols[k]
        if isinstance(v, int):
            parts.append(f'{v}{sym} to atom {k + one_based}')
            spec.append(f'{k + one_based}-{v}')
        else:
            parts.append(f'a mass of {v:.5f} u, matching no isotope of {sym}, to atom '
                         f'{k + one_based}')
    msg = (f'{path}: the {program} output assigns {"; ".join(parts)}; rotmoments takes '
           'isotopes only from -i or the input file, so the most abundant isotope is used')
    if spec:
        msg += f'; pass -i {",".join(spec)}'
    warnings.warn(GeometryWarning(msg), stacklevel=4)


def _read_orca_frames(path, units='angstrom', one_based=False):
    """Every geometry block of an ORCA output, isotopes left to the caller.

    Masses printed in the output are average or tabulated masses, not isotope
    assignments, so every atom takes the most abundant isotope.
    """
    try:
        with open(path, 'r', errors='replace') as f:
            lines = f.read().splitlines()
    except OSError as e:
        raise GeometryError(f'cannot read file ({e.strerror})', path) from e
    stem = Path(path).stem
    ang = [i for i, ln in enumerate(lines) if ln.strip() == _ORCA_ANG]
    au = [i for i, ln in enumerate(lines) if ln.strip() == _ORCA_AU]
    marked = [i for i, ln in enumerate(lines) if _ORCA_FINAL in ln]
    frames, starts = [], []
    for k, a in enumerate(ang):
        stop = ang[k + 1] if k + 1 < len(ang) else len(lines)
        following = [x for x in au if a < x < stop]
        frame = _orca_frame(lines, a, following[0] if following else None, path)
        if frame is None:
            if k + 1 < len(ang):
                raise GeometryError(f'ANGSTROEM block at line {a + 1} is malformed or not '
                                    'followed by a complete A.U. block', path, a + 1)
            _warn_truncated(path, a + 1, len(frames), one_based, stacklevel=4)
            break
        frames.append(frame)
        starts.append(a)
    if not frames:
        raise GeometryError(f'no geometry found (looked for {_ORCA_ANG!r})', path)
    text = '\n'.join(lines)
    if 'GEOMETRY OPTIMIZATION CYCLE' in text and 'OPTIMIZATION RUN DONE' not in text:
        warnings.warn(GeometryWarning(f'{path}: the geometry optimization did not finish'),
                      stacklevel=3)
    if 'ORCA TERMINATED NORMALLY' not in text:
        warnings.warn(GeometryWarning(f'{path}: ORCA did not terminate normally'),
                      stacklevel=3)
    converged = None
    if marked:
        later = [k for k, a in enumerate(starts) if a > marked[-1]]
        converged = later[0] if later else None
    out = []
    for k, (syms, coords, dropped) in enumerate(frames):
        coords.flags.writeable = False
        out.append(Geometry(syms, (None,) * len(syms), coords, 'angstrom', stem, str(path),
                            'orca', k, len(frames), dropped, converged))
    return out


_CFOUR_QCOMP = 'Coordinates used in calculation (QCOMP)'
_CFOUR_MASS_HEADER = ['Line', 'Symbol', 'AtNr', 'At.', 'Mass']
_CFOUR_DONE = 'Convergence criterion satisfied.  Optimization completed.'
_CFOUR_GHOST_MIN = 998
_ISOTOPE_MASS_TOL = 1e-3


def _cfour_frame(rows, path):
    """(symbols, coords in bohr, dropped) of one QCOMP table.

    Rows are `ZSYM AtNr x y z`. AtNr 0 is a Z-matrix dummy, 998 and 999 are the
    ghosts GX and GH (no nucleus), and 1-118 is the element; the symbol column
    is not consulted because CFOUR rewrites it in upper case.
    """
    syms, xyz, dropped = [], [], []
    for idx, (ln, row) in enumerate(rows):
        t = row.split()
        try:
            if len(t) != 5:
                raise ValueError
            z = int(t[1])
            x = [float(v) for v in t[2:5]]
        except ValueError:
            raise GeometryError(f"expected 'symbol atomic-number x y z', got {row.strip()!r}",
                                path, ln) from None
        if z == 0 or z >= _CFOUR_GHOST_MIN:
            dropped.append((idx, t[0]))
            continue
        try:
            sym = parse_atom_token(str(z))[0]
        except ValueError as e:
            raise GeometryError(str(e), path, ln) from e
        syms.append(sym)
        xyz.append(x)
    if not syms:
        raise GeometryError('no atoms in the frame', path, rows[0][0] if rows else None)
    return tuple(syms), np.asarray(xyz, dtype=np.float64).reshape(-1, 3), tuple(dropped)


def _cfour_masses(lines):
    """[(atomic number, mass)] of the first `Line Symbol AtNr At. Mass` table, one
    row per Z-matrix line, or None."""
    for i, ln in enumerate(lines):
        if ln.split() == _CFOUR_MASS_HEADER:
            out = []
            for row in lines[i + 1:]:
                t = row.split()
                try:
                    if len(t) != 4:
                        raise ValueError
                    out.append((int(t[2]), float(t[3])))
                except ValueError:
                    break
            return out
    return None


def _nearest_isotope(sym, mass):
    """Mass number of the isotope of `sym` within _ISOTOPE_MASS_TOL u of `mass`, or None."""
    for a, iso in elements[sym]['isotopes'].items():
        if abs(iso['mass'] - mass) < _ISOTOPE_MASS_TOL:
            return a
    return None


def _cfour_stated_isotopes(masses, symbols, zs_rows):
    """[(atom index, mass number or mass)] for the real atoms whose printed mass
    is not the most abundant isotope's. `zs_rows` are the atomic numbers of the
    QCOMP rows; the mass table has one row per Z-matrix line, dummies and
    ghosts included, and is ignored if it describes another molecule."""
    if masses is None or [z for z, _ in masses] != zs_rows:
        return []
    real = [m for z, m in masses if 0 < z < _CFOUR_GHOST_MIN]
    stated = []
    for k, (sym, mass) in enumerate(zip(symbols, real)):
        mn = _nearest_isotope(sym, mass)
        if mn is None:
            stated.append((k, mass))
        elif mn != elements[sym]['default']:
            stated.append((k, mn))
    return stated


def _read_cfour_frames(path, units='angstrom', one_based=False):
    """Every `Coordinates used in calculation (QCOMP)` table of a CFOUR output.

    The table is in bohr, in CFOUR's computational frame; `converged_frame` is
    the last frame before the final optimization-completed line, the geometry
    at which the converged gradient was evaluated. Isotopes printed in the mass
    table are not read (see _stated_isotope_warning).
    """
    try:
        with open(path, 'r', errors='replace') as f:
            lines = f.read().splitlines()
    except OSError as e:
        raise GeometryError(f'cannot read file ({e.strerror})', path) from e
    heads = [i for i, ln in enumerate(lines) if ln.strip() == _CFOUR_QCOMP]
    frames, starts, first_zs = [], [], None
    for k, a in enumerate(heads):
        stop = heads[k + 1] if k + 1 < len(heads) else len(lines)
        rows, complete = _ruled_table(lines[:stop], a, path=path)
        if not complete:
            if k + 1 < len(heads):
                raise GeometryError(f'QCOMP table at line {a + 1} is not closed by a dashed '
                                    'rule', path, a + 1)
            _warn_truncated(path, a + 1, len(frames), one_based, stacklevel=4)
            break
        frames.append(_cfour_frame(rows, path))
        starts.append(a)
        if first_zs is None:
            first_zs = [int(r.split()[1]) for _, r in rows]
    if not frames:
        raise GeometryError(f'no geometry found (looked for {_CFOUR_QCOMP!r})', path)
    text = '\n'.join(lines)
    done = [i for i, ln in enumerate(lines) if _CFOUR_DONE in ln]
    if ('Summary of Optimization Cycle' in text and not done) or '@GEOPT-F' in text:
        warnings.warn(GeometryWarning(f'{path}: the geometry optimization did not finish'),
                      stacklevel=3)
    if 'Job has terminated with error flag' in text or 'The final electronic energy is' not in text:
        warnings.warn(GeometryWarning(f'{path}: CFOUR did not terminate normally'), stacklevel=3)
    _stated_isotope_warning(path, frames[0][0],
                            _cfour_stated_isotopes(_cfour_masses(lines), frames[0][0], first_zs),
                            one_based, 'CFOUR')
    converged = None
    if done:
        before = [k for k, a in enumerate(starts) if a < done[-1]]
        converged = before[-1] if before else None
    title = next((ln.split(':', 1)[1].strip() for ln in lines
                  if ln.strip().startswith('Job Title :')), '')
    name = title or Path(path).stem
    out = []
    for k, (syms, coords, dropped) in enumerate(frames):
        coords.flags.writeable = False
        out.append(Geometry(syms, (None,) * len(syms), coords, 'bohr', name, str(path),
                            'cfour', k, len(frames), dropped, converged))
    return out


READERS = {'xyz': _read_xyz_frames, 'orca': _read_orca_frames,
           'cfour': _read_cfour_frames}
# Program-output formats and the program named in messages about their numbering.
PROGRAM_FORMATS = {'orca': 'ORCA', 'cfour': 'CFOUR', 'molden': "the Molden file",
                   'gaussian': 'Gaussian', 'fchk': 'Gaussian'}


def read_frames(path, input_format=None, units='angstrom', one_based=False):
    """Every frame of `path` as a list of Geometry. `one_based` only sets the
    base of the frame numbers quoted in warnings; `Geometry.frame` stays 0-based."""
    if units not in UNITS:
        raise ValueError(f'units must be one of {UNITS}, got {units!r}')
    if input_format in (None, 'auto'):
        fmt = detect_format(path)
    elif input_format in INPUT_FORMATS:
        fmt = input_format
    else:
        raise ValueError(f'input_format must be one of {INPUT_FORMATS}, got {input_format!r}')
    if units == 'bohr' and fmt != 'xyz':
        raise ValueError(f'--bohr applies only to xyz input; {fmt} files state their units')
    if fmt not in READERS:
        _unsupported(fmt, path)
    return READERS[fmt](path, units, int(bool(one_based)))


def _same_frame(g1, g2):
    """True for the same atoms at the same coordinates. Frames of different
    jobs in one output can hold different molecules."""
    return g1.symbols == g2.symbols and np.allclose(g1.coords, g2.coords, rtol=0,
                                                    atol=_CONVERGED_TOL)


def read_geometry(path, input_format=None, frame=None, units='angstrom', one_based=False):
    """One frame of `path` as a Geometry.

    `frame` is a 0-based index; negative values count from the end. The default
    is the last frame, with a GeometryWarning when an xyz file holds several. For
    a program output the default frame is compared with the frame at the last
    convergence marker, with a GeometryWarning if they differ. A GeometryWarning
    also lists the ghost and dummy atoms removed from the returned ORCA frame
    (`read_frames` leaves them to `Geometry.dropped`). `one_based`
    only sets the base of the frame numbers in messages; `frame` stays 0-based.
    """
    base = int(bool(one_based))
    frames = read_frames(path, input_format, units, one_based)
    n = len(frames)
    if frame is None:
        k = n - 1
        if n > 1 and frames[0].format == 'xyz':
            warnings.warn(GeometryWarning(
                f'{path} has {n} frames; using the last (frame {k + base}). '
                'Select another with the frame argument (--frame on the command line).'), stacklevel=2)
    else:
        k = frame + n if frame < 0 else frame
        if not 0 <= k < n:
            shown = frame + base if frame >= 0 else frame
            raise GeometryError(f'frame {shown} requested but the file has {n} '
                                f'frame{"s" if n != 1 else ""} ({base}-{n - 1 + base})', path)
    geom = frames[k]
    if geom.format in PROGRAM_FORMATS and geom.dropped:
        listing = ', '.join(f'{t} (atom {i})' for i, t in geom.dropped)
        warnings.warn(GeometryWarning(
            f'{path}: ghost and dummy atoms removed from frame {k + base}: {listing}; atom '
            f"indices after them differ from {PROGRAM_FORMATS[geom.format]}'s numbering"),
            stacklevel=2)
    ref = geom.converged_frame
    if frame is None and ref is not None and ref != k and not _same_frame(geom, frames[ref]):
        warnings.warn(GeometryWarning(
            f'{path}: the default frame {k + base} differs from frame {ref + base}, the geometry at '
            'the last convergence marker; select one with the frame argument '
            '(--frame on the command line)'), stacklevel=2)
    return geom
