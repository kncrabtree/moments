"""Supported internal-rotor types: connectivity patterns with a nominal symmetry number and an axis rule.

A type is matched on the bond graph and the elements only (never on masses, bond lengths or angles), so
the type, its nominal symmetry number and its axis rule are the same for every isotopologue and every
orientation. A group is listed by `find_rotors` only if it matches a type, and each type is in the table
because the literature analyzes that group as an internal rotor (IAM, PAM, RAM, XIAM, BELGI, ERHAM or a
sixfold-top model). Groups that match no type, such as NH2, aryl groups, CHO, vinyl or ethyl, can still be
given to `compute` with `-r`; their `auto` axis is `unmatched_axis`.
"""
import dataclasses
import itertools
import warnings

import numpy as np

from .symmetry import rotation_error

#the symmetry diagnostic warns when a group's worst rotation-angle error about its axis by 2 pi/sigma is
#at least this (deg); the worst real structure (a tert-butyl group in an MP2 geometry) deviates by 5 deg
SYMMETRY_WARN_ANGLE = 10.0


class RotorSymmetryWarning(UserWarning):
    """A group of a supported type deviates from its nominal symmetry (see SYMMETRY_WARN_ANGLE)."""


@dataclasses.dataclass(frozen=True)
class RotorType:
    """name: the type name; sigma: nominal symmetry number of the group about its axis; axis: the
    definition that `auto` resolves to."""
    name: str
    sigma: int
    axis: str


@dataclasses.dataclass(frozen=True)
class T:
    """A terminal atom (degree 1) of one of the elements."""
    elems: tuple


@dataclasses.dataclass(frozen=True)
class G:
    """An atom of one of the elements bonded, besides its parent, to exactly the substituents subs."""
    elems: tuple
    subs: tuple


def _match(p, atom, parent, sym, adj):
    """The set of atoms matched by pattern p rooted at atom (reached from parent), or None."""
    if sym[atom] not in p.elems:
        return None
    nb = [w for w in adj[atom] if w != parent]
    if isinstance(p, T):
        return {atom} if not nb else None
    if len(nb) != len(p.subs):
        return None
    for perm in itertools.permutations(nb):
        got = {atom}
        for q, w in zip(p.subs, perm):
            m = _match(q, w, atom, sym, adj)
            if m is None:
                break
            got |= m
        else:
            return got
    return None


def _x3(center, x):
    return G((center,), (T((x,)),)*3)


#(name, nominal sigma, auto axis, pattern, literature); the patterns are disjoint, so the first match is
#the only one. Sources by DOI:
#  methyl incl. CH2D, CHD2, CD3: 10.1063/1.555983, 10.1063/1.4864203
#  CF3: 10.1002/cphc.201000223, 10.1063/1.1697269; CCl3: 10.1016/s0022-2860(97)00432-8
#  SiH3: 10.1063/1.1732722, 10.1063/1.1731716; GeH3: 10.1063/1.1681553; SnH3: 10.1063/1.1732258
#  SiF3: 10.1039/f29837901089; NH3+ and BH3 of H3B-NH3: 10.1063/1.444528
#  tert-butyl: 10.1039/f29807600330; SF5: 10.1063/1.5050021; NO2: 10.1063/1.1697269, 10.1016/j.molstruc.2014.04.076
#  OH: 10.1016/j.jms.2022.111630, 10.1016/j.jms.2013.05.006; SH: 10.1016/j.molstruc.2008.10.015;
#  SeH: 10.1016/0022-2852(82)90017-0
PATTERNS = (
    ('methyl', 3, 'principal', _x3('C', 'H')),
    ('trifluoromethyl', 3, 'principal', _x3('C', 'F')),
    ('trichloromethyl', 3, 'principal', _x3('C', 'Cl')),
    ('silyl', 3, 'principal', _x3('Si', 'H')),
    ('germyl', 3, 'principal', _x3('Ge', 'H')),
    ('stannyl', 3, 'principal', _x3('Sn', 'H')),
    ('trifluorosilyl', 3, 'principal', _x3('Si', 'F')),
    ('ammonio', 3, 'principal', _x3('N', 'H')),
    ('boranyl', 3, 'principal', _x3('B', 'H')),
    ('tert-butyl', 3, 'principal', G(('C',), (_x3('C', 'H'),)*3)),
    ('pentafluorosulfanyl', 4, 'principal', G(('S',), (T(('F',)),)*5)),
    ('nitro', 2, 'com-frame', G(('N',), (T(('O',)),)*2)),
    ('hydroxyl', 1, 'com-frame', G(('O',), (T(('H',)),))),
    ('sulfanyl', 1, 'com-frame', G(('S',), (T(('H',)),))),
    ('selanyl', 1, 'com-frame', G(('Se',), (T(('H',)),))),
)
UNMATCHED = 'unmatched'
#types whose attached atom has a lone pair or an empty p orbital that can conjugate with the frame
PI_CAPABLE = ('nitro', 'hydroxyl', 'sulfanyl', 'selanyl')
#types that are not rotors on a carbonyl or thiocarbonyl carbon (acid and thioacid C(=O)-X bonds)
CARBONYL_EXCLUDED = ('hydroxyl', 'sulfanyl', 'selanyl')
_AMINO = G(('N',), (T(('H',)),)*2)


def match_rotor_type(symbols, adj, atoms, attach, frame):
    """The RotorType of the group `atoms` (a set containing attach) bonded to the atom `frame` through
    `attach`, or None. adj: adjacency lists of the whole molecule."""
    atoms = set(atoms)
    for name, sigma, axis, p in PATTERNS:
        if _match(p, attach, frame, symbols, adj) == atoms:
            return RotorType(name, sigma, axis)
    return None


def is_amino(symbols, adj, atoms, attach, frame):
    """True when the group is NH2, which is deliberately not a type."""
    return _match(_AMINO, attach, frame, symbols, adj) == set(atoms)


def unmatched_axis(natoms):
    """The `auto` axis of a group that matches no type: com-frame below 4 atoms, else bond."""
    return 'com-frame' if natoms < 4 else 'bond'


def is_carbonyl(symbols, adj, c):
    """True for C of degree 3 with a terminal O or S: C(=O) or C(=S)."""
    return symbols[c] == 'C' and len(adj[c]) == 3 and any(
        symbols[w] in ('O', 'S') and len(adj[w]) == 1 for w in adj[c])


def adjacency(conn):
    """Adjacency lists of a boolean bond matrix, ignoring the diagonal."""
    return [[int(j) for j in np.flatnonzero(conn[i]) if j != i] for i in range(len(conn))]


def symmetry_diagnostic(coords, symbols, atoms, axis, point, sigma):
    """(worst displacement in A, worst rotation-angle error in deg) of the group about the line when
    it is turned by 2 pi/sigma; (0.0, 0.0) for sigma 1. Informational: it never changes a type or an axis."""
    if sigma < 2:
        return 0.0, 0.0
    return rotation_error(coords, symbols, atoms, axis, point, sigma)


def warn_symmetry(group, sigma, angle):
    """Emit a RotorSymmetryWarning when the angle error reaches SYMMETRY_WARN_ANGLE."""
    if angle >= SYMMETRY_WARN_ANGLE:
        warnings.warn(RotorSymmetryWarning(
            f'{group} deviates {angle:.1f} deg from {sigma}-fold symmetry; check the geometry'), stacklevel=3)
