"""Molecular geometries: the Geometry record and its readers.

`read_geometry` and `read_frames` read xyz and allxyz files. Atom identifiers
follow `elements.parse_atom_token`. Dummy atoms (X, XX) and ORCA ghost atoms
(`Sym : x y z`) are removed, so atom indices count only real nuclei and match
the `atom.<Sym><i>` keys. `READERS` maps a format name to its frame reader, the
plug point for further formats.
"""
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .elements import Atom, elements, is_dummy_token, parse_atom_token

INPUT_FORMATS = ('auto', 'xyz', 'orca', 'gaussian', 'fchk')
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
    if any(ln.startswith('Number of atoms') and ln.split()[3:4] == ['I'] for ln in head[1:10]):
        found.append('fchk')
    first = head[0].split()
    if len(first) == 1 and first[0].isdigit():
        found.append('xyz')
    if len(found) == 1:
        return found[0] if found[0] == 'xyz' else _unsupported(found[0], path)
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
    if len(tokens) >= 5 and tokens[1] == ':':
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
    """[(comment, [(lineno, line)])] for count-delimited frames, else _Strict."""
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
            raise _Strict(f'frame {len(frames)} declares {n} atoms but {max(have, 0)} '
                          'atom lines follow', i + 1)
        rows = [(i + 3 + k, lines[i + 2 + k]) for k in range(n)]
        frames.append((lines[i + 1], rows))
        i += 2 + n
    if not frames:
        raise _Strict('no frames', 1)
    return frames


def _read_xyz_frames(path, units='angstrom'):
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
        frames = _strict_frames(lines)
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
    nframes = len(frames)
    out = []
    for k, ((comment, _), (syms, mns, coords, dropped)) in enumerate(zip(frames, parsed)):
        name = (comment.strip() or stem) if nframes == 1 else stem
        coords.flags.writeable = False
        out.append(Geometry(syms, mns, coords, units, name, str(path), 'xyz', k, nframes,
                            dropped))
    return out


READERS = {'xyz': _read_xyz_frames}


def read_frames(path, input_format=None, units='angstrom'):
    """Every frame of `path` as a list of Geometry."""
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
    return READERS[fmt](path, units)


def read_geometry(path, input_format=None, frame=None, units='angstrom'):
    """One frame of `path` as a Geometry.

    `frame` is a 0-based index; negative values count from the end. The default
    is the last frame, with a GeometryWarning when the file holds several.
    """
    frames = read_frames(path, input_format, units)
    n = len(frames)
    if frame is None:
        k = n - 1
        if n > 1:
            warnings.warn(GeometryWarning(
                f'{path} has {n} frames; using the last (frame {k}). '
                'Select another with the frame argument (--frame on the command line).'), stacklevel=2)
    else:
        k = frame + n if frame < 0 else frame
        if not 0 <= k < n:
            raise GeometryError(f'frame {frame} requested but the file has {n} '
                                f'frame{"s" if n != 1 else ""} (0-{n - 1})', path)
    return frames[k]
