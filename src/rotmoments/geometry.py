"""Molecular geometries: the Geometry record and its readers.

`read_geometry` and `read_frames` read xyz and allxyz files, the geometries of
ORCA, CFOUR and Gaussian outputs, Gaussian formatted checkpoint files and
Molden files; with `input_format='cclib'` also the outputs of any program the
optional cclib package parses. Atom identifiers in xyz files follow `elements.parse_atom_token`.
Dummy atoms (X, XX) and ghost atoms (ORCA `Sym : x y z` and the labels GH, GX
and Bq in xyz files, a zero nuclear charge in ORCA's A.U. table, CFOUR's
atomic numbers 0, 998 and 999, Gaussian's Z = -1 and 0) are removed, so atom
indices count only real nuclei and match the `atom.<Sym><i>` keys. `READERS`
maps a format name to its frame reader, the plug point for further formats.
"""
import itertools
import logging
import re
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .elements import Atom, elements, is_dummy_token, is_ghost_token, parse_atom_token
from .inertia import bohr as _bohr_m

INPUT_FORMATS = ('auto', 'xyz', 'orca', 'gaussian', 'fchk', 'cfour', 'molden', 'cclib')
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
    marker of a program output, else None. `displaced` marks a CFOUR output of
    a finite-difference job, whose later frames are displaced points around the
    reference in frame 0. `program` names the program known to have written
    the file, else None.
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
    displaced: bool = False
    program: str = None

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
        return 'fchk'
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
        return found[0]
    what = 'matches several formats' if found else 'matches no known format'
    raise GeometryError(f"cannot tell the format from the extension {ext!r} or the contents "
                        f"({what}); pass the input format explicitly "
                        "(--input-format cclib reads further program outputs when cclib is installed)",
                        path)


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
    a closing rule (`rules` = 3, as in Gaussian's orientation tables); with
    `rules` = 2 the column headings come before the header line, as in CFOUR's
    geometry tables, whose header is their last heading line. Returns
    ([(line number, line)], complete); `complete` is False only when the file
    ends before the closing rule. Anything but a rule where the first rule
    belongs is a GeometryError.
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
    Footnote lines that start with `*` (`* core charge reduced due to ECP`) are not rows.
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
        if lines[i].lstrip().startswith('*'):
            continue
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
            za = float(t_au[2].rstrip('*'))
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


_CFOUR_BOHR_HEADER = ['Z-matrix', 'Atomic', 'Coordinates', '(in', 'bohr)']
_CFOUR_REFERENCE = '@SYMMETRY-I, Reference coordinates'
_CFOUR_ZMAT_MASSES = 'read masses from ZMAT file'
_CFOUR_MASS_HEADER = ['Line', 'Symbol', 'AtNr', 'At.', 'Mass']
_CFOUR_DONE = 'Convergence criterion satisfied.  Optimization completed.'
_CFOUR_DISPLACED = ('List of displaced geometries', 'Summary of displaced coordinates')
_GHOST_Z_MIN = 998
_ISOTOPE_MASS_TOL = 1e-3


def _cfour_massless(masses, zs):
    """Row indices of the Z-matrix atoms whose mass in the mass table is 0, else
    an empty set. The table is ignored if it describes another molecule (`zs`
    are the atomic numbers of the geometry rows).

    A `%isotopes` or `%masses` entry of 0 on a real atom gives it no mass:
    CFOUR keeps it in the geometry tables and the Molden [Atoms] section but
    leaves it out of [FR-COORD].
    """
    if masses is None or [z for z, _ in masses] != zs:
        return frozenset()
    return frozenset(i for i, (z, m) in enumerate(masses) if 0 < z < _GHOST_Z_MIN and m == 0.0)


def _cfour_frame(rows, path, masses=None):
    """(symbols, coords in bohr, dropped) of one geometry table.

    Rows are `ZSYM AtNr x y z`. AtNr 0 is a Z-matrix dummy, 998 and 999 are the
    ghosts GX and GH (no nucleus), and 1-118 is the element; the symbol column
    is not consulted because CFOUR rewrites it in upper case. A real atom with
    mass 0 in `masses` (see `_cfour_massless`) is dropped like a ghost.
    """
    syms, xyz, dropped = [], [], []
    massless = _cfour_massless(masses, [int(r.split()[1]) for _, r in rows
                                        if len(r.split()) == 5 and r.split()[1].isdigit()])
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
        if z == 0 or z >= _GHOST_Z_MIN or idx in massless:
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
    geometry rows; the mass table has one row per Z-matrix line, dummies and
    ghosts included, and is ignored if it describes another molecule."""
    if masses is None or [z for z, _ in masses] != zs_rows:
        return []
    real = [m for i, (z, m) in enumerate(masses)
            if 0 < z < _GHOST_Z_MIN and i not in _cfour_massless(masses, zs_rows)]
    stated = []
    for k, (sym, mass) in enumerate(zip(symbols, real)):
        mn = _nearest_isotope(sym, mass)
        if mn is None:
            stated.append((k, mass))
        elif mn != elements[sym]['default']:
            stated.append((k, mn))
    return stated


def _cfour_tables(lines):
    """Indices of the `Z-matrix Atomic Coordinates (in bohr)` header lines.

    CFOUR 2.x prints each geometry under `Coordinates used in calculation
    (QCOMP)` and CFOUR 1.x without that title; both use this header. CFOUR 1.x
    also prints the table under `@SYMMETRY-I, Reference coordinates`, which is
    not a geometry step and is skipped.
    """
    return [i for i, ln in enumerate(lines)
            if ln.split() == _CFOUR_BOHR_HEADER
            and not (i >= 2 and lines[i - 2].strip().startswith(_CFOUR_REFERENCE))]


def _read_cfour_frames(path, units='angstrom', one_based=False):
    """Every geometry table of a CFOUR output (see `_cfour_tables`).

    The table is in bohr, in CFOUR's computational frame; `converged_frame` is
    the last frame before the final optimization-completed line, the geometry
    at which the converged gradient was evaluated. A finite-difference job
    (displaced geometries listed) is flagged `displaced`: its tables are the
    reference followed by the displaced points. Isotopes printed in the mass
    table are not read (see _stated_isotope_warning).
    """
    try:
        with open(path, 'r', errors='replace') as f:
            lines = f.read().splitlines()
    except OSError as e:
        raise GeometryError(f'cannot read file ({e.strerror})', path) from e
    heads = _cfour_tables(lines)
    masses = _cfour_masses(lines)
    frames, starts, first_zs = [], [], None
    for k, a in enumerate(heads):
        stop = heads[k + 1] if k + 1 < len(heads) else len(lines)
        # The column-heading line sits between the header and the rule above the rows.
        rows, complete = _ruled_table(lines[:stop], a + 1, rules=2, path=path)
        if not complete:
            if k + 1 < len(heads):
                raise GeometryError(f'geometry table at line {a + 1} is not closed by a dashed '
                                    'rule', path, a + 1)
            _warn_truncated(path, a + 1, len(frames), one_based, stacklevel=4)
            break
        frames.append(_cfour_frame(rows, path, masses))
        starts.append(a)
        if first_zs is None:
            first_zs = [int(r.split()[1]) for _, r in rows]
    if not frames:
        raise GeometryError("no geometry found (looked for 'Z-matrix Atomic Coordinates "
                            "(in bohr)')", path)
    text = '\n'.join(lines)
    done = [i for i, ln in enumerate(lines) if _CFOUR_DONE in ln]
    if ('Summary of Optimization Cycle' in text and not done) or '@GEOPT-F' in text:
        warnings.warn(GeometryWarning(f'{path}: the geometry optimization did not finish'),
                      stacklevel=3)
    if 'Job has terminated with error flag' in text or 'The final electronic energy is' not in text:
        warnings.warn(GeometryWarning(f'{path}: CFOUR did not terminate normally'), stacklevel=3)
    gone = _cfour_massless(masses, first_zs)
    if gone:
        listing = ', '.join(f'{t} (atom {i})' for i, t in frames[0][2] if i in gone)
        warnings.warn(GeometryWarning(
            f'{path}: CFOUR gives mass 0 to {listing}; it treats a massless atom as absent '
            '(it is left out of the Molden [FR-COORD]), so it is removed'), stacklevel=3)
    _stated_isotope_warning(path, frames[0][0],
                            _cfour_stated_isotopes(masses, frames[0][0], first_zs),
                            one_based, 'CFOUR')
    if masses is None and any(_CFOUR_ZMAT_MASSES in ln for ln in lines):
        warnings.warn(GeometryWarning(
            f'{path}: CFOUR read masses from the ZMAT file but this output does not print '
            'them; rotmoments takes isotopes only from -i or the input file, so the most '
            'abundant isotope is used'), stacklevel=3)
    converged = None
    if done:
        before = [k for k, a in enumerate(starts) if a < done[-1]]
        converged = before[-1] if before else None
    title = next((ln.split(':', 1)[1].strip() for ln in lines
                  if ln.strip().startswith('Job Title :')), '')
    name = title or Path(path).stem
    displaced = any(ln.strip().startswith(_CFOUR_DISPLACED) for ln in lines)
    out = []
    for k, (syms, coords, dropped) in enumerate(frames):
        coords.flags.writeable = False
        out.append(Geometry(syms, (None,) * len(syms), coords, 'bohr', name, str(path),
                            'cfour', k, len(frames), dropped, converged, displaced,
                            'CFOUR'))
    return out


_MOLDEN_DUMMY = frozenset({'x', 'xx'})
_MOLDEN_GHOST = frozenset({'bq', 'gh', 'gx'})
_BOHR_ANGSTROM = _bohr_m * 1e10
# Molden [Atoms] and [FR-COORD] geometries whose interatomic distances differ
# by at most _MOLDEN_AGREE_TOL (A) are one geometry to the print precision of
# the coordinates. Beyond _MOLDEN_DISPLACED_TOL they are not a finite-difference
# displacement of each other: CFOUR's steps move a distance by about 1e-4 A,
# while a unit mix-up moves distances by tenths of an angstrom.
_MASSLESS_MAX = 3
_MOLDEN_AGREE_TOL = 1e-5
_MOLDEN_DISPLACED_TOL = 1e-2


def _molden_sections(lines):
    """[(NAME, argument, [(line number, line)])] for each `[Name] argument` section."""
    out = []
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s.startswith('['):
            close = s.find(']')
            if close > 0:
                out.append((s[1:close].upper(), s[close + 1:].strip(), []))
                continue
        if out and s:
            out[-1][2].append((i + 1, ln))
    return out


def _label_prefix(label):
    n = 0
    while n < len(label) and label[n].isascii() and label[n].isalpha():
        n += 1
    return label[:n]


def _molden_atom(label, z, path, lineno):
    """('dummy' | 'ghost', None) or ('atom', element symbol) for one Molden row.

    `z` is the atomic number column, None where the section has none. The label
    may only decorate the element (C1, Cl12); a label naming a different element
    than Z is a GeometryError, never a real atom of the wrong kind.
    """
    prefix = _label_prefix(label)
    low = prefix.lower()
    if low in _MOLDEN_DUMMY or z == 0:
        return 'dummy', None
    if low in _MOLDEN_GHOST or (z is not None and z >= _GHOST_Z_MIN):
        return 'ghost', None
    try:
        by_label = parse_atom_token(prefix)[0] if prefix else None
    except ValueError:
        by_label = None
    if z is None:
        if by_label is None:
            raise GeometryError(f'unknown atom label {label!r}', path, lineno)
        return 'atom', by_label
    try:
        sym = parse_atom_token(str(z))[0]
    except ValueError as e:
        raise GeometryError(str(e), path, lineno) from e
    if by_label is not None and by_label != sym:
        raise GeometryError(f'label {label!r} names {by_label} but the atomic number is {z} '
                            f'({sym}); an unknown ghost convention or a mislabeled file', path,
                            lineno)
    return 'atom', sym


def _molden_table(rows, path, with_z):
    """(symbols, coords, dropped) of the rows of [Atoms] (`label n Z x y z`) or
    [FR-COORD] (`label x y z`)."""
    width = 6 if with_z else 4
    syms, xyz, dropped = [], [], []
    for idx, (ln, row) in enumerate(rows):
        t = row.split()
        try:
            if len(t) != width:
                raise ValueError
            z = int(t[2]) if with_z else None
            x = [float(v) for v in t[-3:]]
        except ValueError:
            shape = 'label n Z x y z' if with_z else 'label x y z'
            raise GeometryError(f'expected {shape!r}, got {row.strip()!r}', path, ln) from None
        kind, sym = _molden_atom(t[0], z, path, ln)
        if kind != 'atom':
            dropped.append((idx, t[0]))
            continue
        syms.append(sym)
        xyz.append(x)
    return tuple(syms), np.asarray(xyz, dtype=np.float64).reshape(-1, 3), tuple(dropped)


def _is_cfour_molden(lines, names):
    """True for CFOUR's Molden layout: an uppercase `[ATOMS] AU` header, a repeated
    `[Molden Format]` line and no `[Title]` section."""
    formats = sum(1 for ln in lines if ln.strip().lower() == '[molden format]')
    return formats >= 2 and 'TITLE' not in names and any(ln.strip() == '[ATOMS] AU' for ln in lines)


def _read_molden_frames(path, units='angstrom', one_based=False):
    """The [Atoms] geometry of a Molden file and, when present, its [FR-COORD] one.

    [Atoms] is frame 0, in the unit its header gives; [FR-COORD] (bohr) is frame
    1, the default (`read_geometry` checks the two against each other). CFOUR's
    VIB=FINDIF leaves the last displaced geometry in [Atoms] and the reference
    in [FR-COORD]; a CFOUR file without [FR-COORD] may hold a displaced
    geometry too, so it always warns. Everything but these two sections is
    ignored, and there are no isotopes in a Molden file.
    """
    try:
        with open(path, 'r', errors='replace') as f:
            lines = f.read().splitlines()
    except OSError as e:
        raise GeometryError(f'cannot read file ({e.strerror})', path) from e
    sections = _molden_sections(lines)
    names = [s[0] for s in sections]
    if 'GEOMETRIES' in names:
        raise GeometryError('Molden [GEOMETRIES] trajectories are not supported', path)
    if names.count('ATOMS') != 1:
        raise GeometryError(f'expected exactly one [Atoms] section, found {names.count("ATOMS")}',
                            path)
    if names.count('FR-COORD') > 1:
        raise GeometryError('more than one [FR-COORD] section', path)
    _, arg, rows = sections[names.index('ATOMS')]
    unit = arg.strip('()').strip().casefold()
    if unit not in ('au', 'angs', 'angstrom'):
        raise GeometryError(f"[Atoms] unit {arg!r} is not 'AU' or 'Angs'", path)
    tables = [(*_molden_table(rows, path, True), 'bohr' if unit == 'au' else 'angstrom')]
    if not tables[0][0]:
        raise GeometryError('no atoms in [Atoms]', path)
    cfour = _is_cfour_molden(lines, names)
    if 'FR-COORD' in names:
        _, _, fr_rows = sections[names.index('FR-COORD')]
        fr = _molden_table(fr_rows, path, False)
        if fr[0] != tables[0][0] and cfour:
            tables[0] = _drop_massless(tables[0], fr, path)
        if fr[0] != tables[0][0]:
            raise GeometryError(f'[FR-COORD] holds {len(fr[0])} atoms ({" ".join(fr[0])}) but '
                                f'[Atoms] holds {len(tables[0][0])} ({" ".join(tables[0][0])})',
                                path)
        tables.append((*fr, 'bohr'))
    elif cfour:
        warnings.warn(GeometryWarning(
            f'{path}: this CFOUR Molden file has no [FR-COORD] section and may hold a displaced '
            'geometry from a finite-difference job; read the CFOUR output or JMOLplot instead'),
            stacklevel=3)
    stem = Path(path).stem
    out = []
    for k, (syms, coords, dropped, u) in enumerate(tables):
        coords.flags.writeable = False
        out.append(Geometry(syms, (None,) * len(syms), coords, u, stem, str(path), 'molden', k,
                            len(tables), dropped, program='CFOUR' if cfour else None))
    return out


def _drop_massless(atoms, fr, path):
    """The [Atoms] table of a CFOUR Molden file without the massless atoms that
    [FR-COORD] omits, or `atoms` unchanged when no such pairing exists.

    CFOUR leaves an atom of mass 0 out of [FR-COORD] only. The omitted atoms are
    those whose removal leaves the symbols of [FR-COORD] and the interatomic
    distances closest to its own (distances do not depend on the orientation,
    which can differ between the sections). At most _MASSLESS_MAX atoms are
    tried, and the best pairing must agree within _MOLDEN_DISPLACED_TOL.
    """
    syms, xyz, dropped, unit = atoms
    n, m = len(syms), len(fr[0])
    if not 0 < n - m <= _MASSLESS_MAX:
        return atoms
    scale = _BOHR_ANGSTROM if unit == 'bohr' else 1.0
    best = None
    for gone in itertools.combinations(range(n), n - m):
        keep = [i for i in range(n) if i not in gone]
        if tuple(syms[i] for i in keep) != fr[0]:
            continue
        a = Geometry(fr[0], (None,) * m, xyz[keep] * scale, 'angstrom', '', '', 'molden', 0, 1)
        b = Geometry(fr[0], (None,) * m, fr[1] * _BOHR_ANGSTROM, 'angstrom', '', '', 'molden', 0, 1)
        d = _distance_difference(a, b)
        if best is None or d < best[0]:
            best = (d, gone, keep)
    if best is None or best[0] > _MOLDEN_DISPLACED_TOL:
        return atoms
    _, gone, keep = best
    rows = [r for r in range(n + len(dropped)) if r not in {k for k, _ in dropped}]
    labels = ', '.join(f'{syms[i]} (atom {rows[i]})' for i in gone)
    warnings.warn(GeometryWarning(
        f'{path}: [Atoms] holds {n} atoms and [FR-COORD] {m}; CFOUR omits atoms of mass 0 from '
        f'[FR-COORD]. Removed from [Atoms], as the atoms left unpaired when the interatomic '
        f'distances are matched: {labels}'), stacklevel=4)
    dropped = tuple(sorted(tuple(dropped) + tuple((rows[i], syms[i]) for i in gone)))
    return tuple(syms[i] for i in keep), xyz[keep], dropped, unit


def _distance_difference(g1, g2):
    """Largest difference, in angstrom, between the interatomic distances of two
    frames of the same atoms: independent of orientation and unit."""
    def distances(g):
        xyz = g.coords * (_BOHR_ANGSTROM if g.units == 'bohr' else 1.0)
        d = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
        return d[np.triu_indices(len(xyz), 1)]
    a, b = distances(g1), distances(g2)
    return float(np.abs(a - b).max()) if a.size else 0.0


_GAUSS_ORIENT = re.compile(r'^\s*(Input|Standard|Z-Matrix) orientation:\s*$')
_GAUSS_STATIONARY = '-- Stationary point found.'


def _gaussian_table(rows, path):
    """(symbols, coords, dropped) of one orientation table.

    Rows are `center Z [type] x y z`. Z = -1 is a Z-matrix dummy and Z = 0 a Bq
    ghost; both are dropped, recorded by their 0-based row in the table. Z = -2
    is a periodic-system translation vector, which has no molecular geometry.
    """
    syms, xyz, dropped = [], [], []
    for idx, (ln, row) in enumerate(rows):
        t = row.split()
        try:
            if len(t) not in (5, 6):
                raise ValueError
            z = int(t[1])
            x = [float(v) for v in t[-3:]]
        except ValueError:
            raise GeometryError("expected 'center atomic-number [type] x y z', got "
                                f'{row.strip()!r}', path, ln) from None
        if z == -2:
            raise GeometryError('translation vectors (periodic system) are not supported',
                                path, ln)
        if z in (-1, 0):
            dropped.append((idx, 'X' if z == -1 else 'Bq'))
            continue
        try:
            if z < 0:
                raise ValueError(f'atomic number {z} is not an element')
            sym = parse_atom_token(str(z))[0]
        except ValueError as e:
            raise GeometryError(str(e), path, ln) from e
        syms.append(sym)
        xyz.append(x)
    if not syms:
        raise GeometryError('no atoms in the frame', path, rows[0][0] if rows else None)
    return tuple(syms), np.asarray(xyz, dtype=np.float64).reshape(-1, 3), tuple(dropped)


def _gaussian_steps(lines, path):
    """([(start line index, (symbols, coords, dropped))], truncated header or None).

    An Input or Z-Matrix orientation table starts a step; a Standard table
    that follows it before the next step starts supplies the step's
    coordinates (the dummies and ghosts stay those of the first table). A
    Standard table with no table before it starts a step of its own.
    """
    heads = [(i, _GAUSS_ORIENT.match(ln).group(1)) for i, ln in enumerate(lines)
             if _GAUSS_ORIENT.match(ln)]
    steps, truncated = [], None
    for k, (a, kind) in enumerate(heads):
        stop = heads[k + 1][0] if k + 1 < len(heads) else len(lines)
        rows, complete = _ruled_table(lines[:stop], a, path=path)
        if not complete:
            if k + 1 < len(heads):
                raise GeometryError(f'{kind} orientation table at line {a + 1} is not closed '
                                    'by a dashed rule', path, a + 1)
            truncated = a + 1
            break
        syms, coords, dropped = _gaussian_table(rows, path)
        if kind != 'Standard' or not steps or steps[-1][2] == 'Standard':
            steps.append([a, (syms, coords, dropped), kind])
            continue
        start, (paired, _, first_dropped), first_kind = steps[-1]
        if len(syms) != len(paired):
            raise GeometryError(f'the Standard orientation table at line {a + 1} has '
                                f'{len(syms)} atoms but the {first_kind} table before it has '
                                f'{len(paired)} (without dummies and ghosts)', path, a + 1)
        steps[-1] = [start, (syms, coords, first_dropped), 'Standard']
    return [(s, f) for s, f, _ in steps], truncated


# Row labels of the isotope block, whose rows repeat per chunk of atoms
# (`Atom`, then `IAtWgt=` through `AtZNuc=`, a blank line, the next chunk).
_GAUSS_ISOTOPE_ROWS = frozenset({'Atom', 'IAtWgt=', 'AtmWgt=', 'NucSpn=', 'AtZEff=', 'NQMom=',
                                 'NMagM=', 'AtZNuc='})


def _gaussian_stated_isotopes(lines, symbols, dropped):
    """[(atom index, mass number)] for the atoms of the first isotope block's
    `IAtWgt=` rows whose mass number is not the most abundant isotope's. The
    rows of every chunk of the block are joined. The listing is ignored when
    its length matches neither the real atoms nor all table rows."""
    nums, seen = [], False
    for ln in lines:
        s = ln.strip()
        if s.startswith('IAtWgt='):
            seen = True
            nums += [int(v) for v in s.split('=', 1)[1].split()]
        elif seen and s and s.split(None, 1)[0] not in _GAUSS_ISOTOPE_ROWS:
            break
    n = len(symbols)
    if len(nums) == n + len(dropped):
        gone = {i for i, _ in dropped}
        nums = [v for i, v in enumerate(nums) if i not in gone]
    elif len(nums) != n:
        return []
    return [(k, mn) for k, (sym, mn) in enumerate(zip(symbols, nums))
            if mn != elements[sym]['default']]


def _read_gaussian_frames(path, units='angstrom', one_based=False):
    """Every geometry step of a Gaussian log.

    Each step takes its Standard orientation when printed, else its Input or
    Z-Matrix orientation; both give the same rotational constants to the
    six-decimal print. `converged_frame` is the last step that starts before
    the last `Stationary point found` line (Gaussian reprints that geometry
    after it). Isotopes in the `IAtWgt=` listing are not read (see
    _stated_isotope_warning).
    """
    try:
        with open(path, 'r', errors='replace') as f:
            lines = f.read().splitlines()
    except OSError as e:
        raise GeometryError(f'cannot read file ({e.strerror})', path) from e
    steps, truncated = _gaussian_steps(lines, path)
    if truncated is not None:
        _warn_truncated(path, truncated, len(steps), one_based, stacklevel=4)
    if not steps:
        raise GeometryError("no geometry found (looked for 'Input orientation', 'Standard "
                            "orientation', 'Z-Matrix orientation')", path)
    text = '\n'.join(lines)
    ends = [ln.strip() for ln in lines
            if ln.strip().startswith(('Normal termination', 'Error termination'))]
    if 'Optimization stopped' in text or 'Number of steps exceeded' in text:
        warnings.warn(GeometryWarning(f'{path}: the geometry optimization did not finish'),
                      stacklevel=3)
    if not ends or not ends[-1].startswith('Normal termination') or \
            any(e.startswith('Error termination') for e in ends):
        warnings.warn(GeometryWarning(f'{path}: Gaussian did not terminate normally'),
                      stacklevel=3)
    syms0, _, dropped0 = steps[0][1]
    _stated_isotope_warning(path, syms0, _gaussian_stated_isotopes(lines, syms0, dropped0),
                            one_based, 'Gaussian')
    marks = [i for i, ln in enumerate(lines) if _GAUSS_STATIONARY in ln]
    converged = None
    if marks:
        before = [k for k, (a, _) in enumerate(steps) if a < marks[-1]]
        converged = before[-1] if before else None
    stem = Path(path).stem
    out = []
    for k, (_, (syms, coords, dropped)) in enumerate(steps):
        coords.flags.writeable = False
        out.append(Geometry(syms, (None,) * len(syms), coords, 'angstrom', stem, str(path),
                            'gaussian', k, len(steps), dropped, converged))
    return out


def _fchk_section(lines, name):
    """(header line index, header tokens after the name, [(line number, line)] of the
    section's value lines), or None when the section is absent. A section
    starts at a line whose first 40 characters are `name` and ends at the next
    line that begins with a letter."""
    for i, ln in enumerate(lines):
        if ln[:40].strip() == name:
            j = i + 1
            while j < len(lines) and not lines[j][:1].isalpha():
                j += 1
            return i, ln[40:].split(), [(k + 1, lines[k]) for k in range(i + 1, j)]
    return None


def _fchk_values(lines, name, kind, path, expected=None):
    """The values of the array section `name` ('Atomic numbers' is `I N= n`) as
    ints or floats, checked against its declared length and `expected`."""
    sec = _fchk_section(lines, name)
    if sec is None:
        return None
    i, head, rows = sec
    try:
        if len(head) != 3 or head[1] != 'N=':
            raise ValueError
        n = int(head[2])
        vals = [kind(v) for _, ln in rows for v in ln.split()]
    except ValueError:
        raise GeometryError(f'{name!r} is not a well-formed array section', path, i + 1) from None
    if expected is not None and n != expected:
        raise GeometryError(f'{name!r} declares N={n} values but the geometry needs {expected}',
                            path, i + 1)
    if len(vals) != n:
        raise GeometryError(f'{name!r} declares N={n} values, found {len(vals)}', path, i + 1)
    return vals


def _read_fchk_frames(path, units='angstrom', one_based=False):
    """The one geometry of a Gaussian formatted checkpoint file, in bohr.

    The element comes from `Atomic numbers`; a nonpositive value (a ghost or
    dummy) is an error because how an fchk writes those is not known.
    `Integer atomic weights` are not read (see _stated_isotope_warning).
    """
    try:
        with open(path, 'r', errors='replace') as f:
            lines = f.read().splitlines()
    except OSError as e:
        raise GeometryError(f'cannot read file ({e.strerror})', path) from e
    sec = _fchk_section(lines, 'Number of atoms')
    if sec is None:
        raise GeometryError("no geometry found (looked for 'Number of atoms', 'Atomic numbers', "
                            "'Current cartesian coordinates')", path)
    try:
        natoms = int(sec[1][-1])
    except (IndexError, ValueError):
        raise GeometryError("'Number of atoms' has no integer value", path, sec[0] + 1) from None
    zs = _fchk_values(lines, 'Atomic numbers', int, path, natoms)
    xyz = _fchk_values(lines, 'Current cartesian coordinates', float, path, 3 * natoms)
    for name, vals in (('Atomic numbers', zs), ('Current cartesian coordinates', xyz)):
        if vals is None:
            raise GeometryError(f'no geometry found (the {name!r} section is missing)', path)
    syms = []
    for k, z in enumerate(zs):
        if z <= 0:
            raise GeometryError(f'atom {k} has atomic number {z}; ghost and dummy atoms in a '
                                'formatted checkpoint file are not supported', path)
        try:
            syms.append(parse_atom_token(str(z))[0])
        except ValueError as e:
            raise GeometryError(str(e), path) from e
    weights = _fchk_values(lines, 'Integer atomic weights', int, path)
    if weights is not None and len(weights) == natoms:
        _stated_isotope_warning(path, syms, [(k, w) for k, (s, w) in enumerate(zip(syms, weights))
                                             if w != elements[s]['default']], one_based, 'Gaussian')
    coords = np.asarray(xyz, dtype=np.float64).reshape(-1, 3)
    coords.flags.writeable = False
    return [Geometry(tuple(syms), (None,) * natoms, coords, 'bohr', Path(path).stem, str(path),
                     'fchk', 0, 1)]


def _read_cclib_frames(path, units='angstrom', one_based=False):
    """Every `atomcoords` frame that cclib (https://github.com/cclib/cclib,
    doi:10.1002/jcc.21026) parses from `path`, for programs without a native reader.

    cclib stores one geometry per optimization step or scan point, in
    angstrom; its isotope masses are ignored like those of the native readers.
    With `optdone_as_list` cclib's `optdone` holds the `atomcoords` indices of
    the converged geometries (bool otherwise): `converged_frame` is the last
    one, and None without a convergence marker. Atomic numbers <= 0 (ghost and
    dummy atoms) are dropped. `program` is cclib's `metadata['package']`.
    """
    try:
        from cclib.io import ccread
    except ImportError as e:
        raise GeometryError("reading with cclib needs the optional cclib package; install "
                            "it with 'pip install rotmoments[cclib]'", path) from e
    try:
        data = ccread(str(path), optdone_as_list=True, loglevel=logging.CRITICAL)
    except Exception as e:
        raise GeometryError(f'cclib could not parse the file ({type(e).__name__}: {e})',
                            path) from e
    if data is None:
        raise GeometryError('cclib does not recognize the file as the output of a program '
                            'it parses', path)
    coords = getattr(data, 'atomcoords', None)
    nos = getattr(data, 'atomnos', None)
    if coords is None or nos is None or len(coords) == 0:
        raise GeometryError('cclib found no atomic coordinates', path)
    coords = np.asarray(coords, dtype=np.float64)
    keep = [i for i, z in enumerate(nos) if z > 0]
    dropped = tuple((i, 'X') for i, z in enumerate(nos) if z <= 0)
    if not keep:
        raise GeometryError('no atoms in the frame', path)
    try:
        symbols = tuple(parse_atom_token(str(int(nos[i])))[0] for i in keep)
    except ValueError as e:
        raise GeometryError(str(e), path) from e
    done = getattr(data, 'optdone', None)
    done = [k for k in done if 0 <= k < len(coords)] if isinstance(done, (list, tuple)) else []
    converged = done[-1] if done else None
    package = getattr(data, 'metadata', {}).get('package')
    stem = Path(path).stem
    out = []
    for k, xyz in enumerate(coords):
        xyz = np.array(xyz[keep], dtype=np.float64)
        xyz.flags.writeable = False
        out.append(Geometry(symbols, (None,) * len(symbols), xyz, 'angstrom', stem, str(path),
                            'cclib', k, len(coords), dropped, converged, program=package))
    return out


READERS = {'xyz': _read_xyz_frames, 'orca': _read_orca_frames,
           'cfour': _read_cfour_frames, 'molden': _read_molden_frames,
           'gaussian': _read_gaussian_frames, 'fchk': _read_fchk_frames,
           'cclib': _read_cclib_frames}
# Program-output formats and the program named in messages about their numbering.
# Program outputs that mark the converged geometry of a converged job.
_MARKED_FORMATS = ('orca', 'cfour', 'gaussian', 'cclib')
PROGRAM_FORMATS = {'orca': 'ORCA', 'cfour': 'CFOUR', 'molden': "the Molden file",
                   'gaussian': 'Gaussian', 'fchk': 'Gaussian', 'cclib': 'the program'}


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
    return READERS[fmt](path, units, int(bool(one_based)))


def _same_frame(g1, g2):
    """True for the same atoms at the same coordinates. Frames of different
    jobs in one output can hold different molecules."""
    return g1.symbols == g2.symbols and np.allclose(g1.coords, g2.coords, rtol=0,
                                                    atol=_CONVERGED_TOL)


def _check_molden_pair(path, frames, base):
    """Compare a Molden file's [Atoms] and [FR-COORD] geometries before the default
    frame is taken: a GeometryWarning when they differ, a GeometryError when
    they differ by more than a finite-difference step."""
    d = _distance_difference(frames[0], frames[1])
    if d <= _MOLDEN_AGREE_TOL:
        return
    msg = (f'{path}: the [Atoms] and [FR-COORD] geometries differ; their interatomic '
           f'distances differ by up to {d:.2g} A')
    if frames[0].program == 'CFOUR':
        msg += ' (CFOUR VIB=FINDIF leaves the last displaced geometry in [Atoms])'
    if d > _MOLDEN_DISPLACED_TOL:
        raise GeometryError(
            f'{msg}; choose one with the frame argument (--frame on the command line): '
            f'frame {base} is [Atoms], frame {base + 1} is [FR-COORD]')
    warnings.warn(GeometryWarning(f'{msg}; using [FR-COORD] by default'), stacklevel=3)


def read_geometry(path,input_format=None, frame=None, units='angstrom', one_based=False):
    """One frame of `path` as a Geometry.

    `frame` is a 0-based index; negative values count from the end. The default
    is the last frame, with a GeometryWarning when an xyz file holds several, or
    a program output has several and no convergence marker. For a program
    output the default frame is compared with the frame at the last convergence
    marker, with a GeometryWarning if they differ. The default for a CFOUR
    finite-difference output without a convergence marker is frame 0, the
    reference, with a GeometryWarning. A GeometryWarning
    also lists the ghost and dummy atoms removed from the returned ORCA frame
    (`read_frames` leaves them to `Geometry.dropped`). `one_based`
    only sets the base of the frame numbers in messages; `frame` stays 0-based.
    """
    base = int(bool(one_based))
    frames = read_frames(path, input_format, units, one_based)
    n = len(frames)
    if frame is None:
        k = n - 1
        select = 'Select another with the frame argument (--frame on the command line).'
        fmt = frames[0].format
        if n > 1 and fmt == 'xyz':
            warnings.warn(GeometryWarning(
                f'{path} has {n} frames; using the last (frame {k + base}). {select}'),
                stacklevel=2)
        elif n > 1 and fmt in _MARKED_FORMATS and frames[0].converged_frame is None:
            if frames[0].displaced:
                k = 0
                warnings.warn(GeometryWarning(
                    f'{path}: a CFOUR finite-difference job holds {n} geometries, the '
                    f'reference followed by displaced points; using the reference (frame '
                    f'{base}). {select}'), stacklevel=2)
            else:
                what = ' (cclib atomcoords: one per optimization step or scan point)' \
                    if fmt == 'cclib' else ''
                warnings.warn(GeometryWarning(
                    f'{path} has {n} geometry frames{what} and no convergence marker; '
                    f'using the last (frame {k + base}). {select}'), stacklevel=2)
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
    if frame is None and geom.format == 'molden' and n == 2:
        _check_molden_pair(path, frames, base)
    ref = geom.converged_frame
    if frame is None and ref is not None and ref != k and not _same_frame(geom, frames[ref]):
        warnings.warn(GeometryWarning(
            f'{path}: the default frame {k + base} differs from frame {ref + base}, the geometry at '
            'the last convergence marker; select one with the frame argument '
            '(--frame on the command line)'), stacklevel=2)
    return geom
