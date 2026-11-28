"""Search for internal-rotor candidates in a geometry (suggest only).

A candidate is the group on one side of an acyclic single bond. Its fold is its own symmetry
number sigma (CH3 3, SF5 4, NO2 2, OH 1), not the periodicity of the torsional potential,
which also depends on the symmetry of the frame (reported as the estimate V).
"""
import dataclasses
import math
import warnings
from collections import defaultdict

import numpy as np
import numpy.linalg as la

from .elements import Atom
from .geometry import Geometry, read_geometry
from .inertia import calc_I
from .results import compute, covalent_bonds
from .rotor import DependentTorsionsError, rotor_axis_definitions
from .symmetry import ANGULAR_TOL, AXIS_FLOOR, SYM_TOL, symmetry_number

#heavy (non-H) atoms in a top; a larger group across one bond almost always has torsions of its own
MAX_TOP_HEAVY = 6
#a rejection reason longer than this (characters) is cut at its first semicolon in the listing
SHORT_REASON = 100
#two moments about a bond that agree to this relative precision are tied, which keeps the choice of the
#top of two equivalent sides (biphenyl, 2-butyne) independent of the round-off of a rigid motion
TIE_TOL = 1e-6
#two principal moments equal to this relative precision make a symmetric top
SYMMETRIC_TOP_TOL = 1e-6
#allowed valences, lowest first; an atom takes the lowest one >= its degree
VALENCES = {'H': (1,), 'B': (3,), 'C': (4,), 'Si': (4,), 'Ge': (4,), 'N': (3,), 'P': (3, 5), 'As': (3, 5),
            'O': (2,), 'S': (2, 4, 6), 'Se': (2, 4, 6), 'F': (1,), 'Cl': (1, 3, 5, 7), 'Br': (1, 3, 5, 7),
            'I': (1, 3, 5, 7)}
#a symmetry deviation above this (A) is shown in the listing
SYMMETRY_NOTE_DEVIATION = 0.05
#degree at which an atom keeps a lone pair
LONE_PAIR = {'N': 3, 'P': 3, 'O': 2, 'S': 2, 'Se': 2}
#donors of a carbonyl resonance
DONORS = ('N', 'O', 'S')


@dataclasses.dataclass(frozen=True)
class RotorCandidate:
    """One rotor candidate. Atom numbers are 0-based.

    atoms: the attached atom first, then the rest ascending (the order `compute` needs)
    symmetry_number: sigma of the top about its symmetry line (parent masses)
    symmetry_deviation: worst atom displacement (A) of that rotation
    frame_symmetry: sigma of the frame about its own principal axis when that axis is the top axis
        (see `frame_symmetry`), else 1
    periodicity: lcm(sigma, frame_symmetry), an estimate of the periodicity of the torsional potential
    bond: 'single', 'conjugated' or 'undetermined' (valence counting cannot decide)
    axis_definition: what the 'auto' axis resolves to; axis_bond_angle: its angle to the bond (deg)
    i_alpha, F0, F: from `compute` for this top with the isotopologue's masses
    contains, within: list positions (0-based) of nested candidates
    equivalent: (list position, operation) of candidates that a symmetry operation of the molecule
        maps this top onto
    same_torsion_as: list position of an earlier candidate that turns the same torsion
    """
    atoms: tuple
    frame_atom: int
    group: str
    symmetry_number: int
    symmetry_deviation: float
    frame_symmetry: int
    periodicity: int
    bond: str
    axis_definition: str
    axis_bond_angle: float
    i_alpha: float
    F0: float
    F: float
    contains: tuple = ()
    within: tuple = ()
    equivalent: tuple = ()
    same_torsion_as: int = None
    notes: tuple = ()


@dataclasses.dataclass(frozen=True)
class RotorSearch:
    """Result of `find_rotors`.

    candidates: valid tops whose fold is requested, in list order
    other_folds: valid tops hidden by the fold filter
    rejected: (atoms, reason) of tops that would be listed but are not: multiple or resonance
        bond, size cap, failed validation
    combined: positions in `candidates` of the tops that go into one `-r` command together
    folds: the requested folds, None for all
    symbols: the element of every atom
    """
    candidates: tuple
    other_folds: tuple
    rejected: tuple
    combined: tuple
    folds: tuple
    symbols: tuple


def bridges(adj):
    """The bridges (acyclic bonds) of an undirected graph given as adjacency lists (iterative Tarjan)."""
    n = len(adj)
    disc = [-1]*n
    low = [0]*n
    out = []
    t = 0
    for root in range(n):
        if disc[root] >= 0:
            continue
        stack = [(root, -1, iter(adj[root]))]
        disc[root] = low[root] = t
        t += 1
        while stack:
            v, parent, it = stack[-1]
            for w in it:
                if w == parent:
                    continue
                if disc[w] < 0:
                    disc[w] = low[w] = t
                    t += 1
                    stack.append((w, v, iter(adj[w])))
                    break
                low[v] = min(low[v], disc[w])
            else:
                stack.pop()
                if parent >= 0:
                    low[parent] = min(low[parent], low[v])
                    if low[v] > disc[parent]:
                        out.append((min(parent, v), max(parent, v)))
    return sorted(out)


def side_of(adj, start, cut):
    """The atoms reachable from start without crossing the bond start-cut."""
    seen = {start}
    stack = [start]
    while stack:
        v = stack.pop()
        for w in adj[v]:
            if v == start and w == cut:
                continue
            if w not in seen:
                seen.add(w)
                stack.append(w)
    return seen


class BondOrders:
    """Single or multiple bonds from valence counting on the bond graph, with no distances.

    Each atom takes the lowest allowed valence >= its degree; the shortfall is its unsaturation.
    An unsaturated atom with exactly one unsaturated neighbor takes a pi bond to it, repeatedly
    (C=O, vinyl, allene, C#C). Bridges between two atoms that each still need one pi bond are
    decided by Kekule parity.
    """

    def __init__(self, symbols, adj):
        self.symbols = symbols
        self.adj = adj
        n = len(symbols)
        self.unsat = [0]*n
        self.unknown = set()
        for i in range(n):
            vals = VALENCES.get(symbols[i])
            v = next((x for x in vals if x >= len(adj[i])), None) if vals else None
            if v is None:
                self.unknown.add(i)
            else:
                self.unsat[i] = v-len(adj[i])
        self.rem = list(self.unsat)
        odd = self._odd_systems()
        if len(odd) % 2 == 0:
            for comp in odd:
                for i in comp:
                    self.rem[i] = 0
        self.pi = defaultdict(int)
        changed = True
        while changed:
            changed = False
            for i in range(n):
                if self.rem[i] <= 0:
                    continue
                nb = [j for j in adj[i] if self.rem[j] > 0]
                if len(nb) == 1:
                    j = nb[0]
                    k = min(self.rem[i], self.rem[j])
                    self.pi[(min(i, j), max(i, j))] += k
                    self.rem[i] -= k
                    self.rem[j] -= k
                    changed = True

    def _odd_systems(self):
        """The connected groups of unsaturated atoms whose unsaturations sum to an odd number and
        that touch no atom of unknown valence. An odd number of such groups is a radical; an even
        number can only be paired up by charge separation (N-oxide, nitro)."""
        seen = set()
        out = []
        for i in range(len(self.symbols)):
            if self.unsat[i] <= 0 or i in seen:
                continue
            comp, stack = {i}, [i]
            while stack:
                a = stack.pop()
                for w in self.adj[a]:
                    if self.unsat[w] > 0 and w not in comp:
                        comp.add(w)
                        stack.append(w)
            seen |= comp
            if sum(self.unsat[a] for a in comp) % 2 and not any(w in self.unknown for a in comp for w in self.adj[a]):
                out.append(comp)
        return out

    def _pi_capable(self, a):
        return self.unsat[a] > 0 or a in self.unknown or LONE_PAIR.get(self.symbols[a]) == len(self.adj[a])

    def classify(self, u, v, side_u):
        """'multiple', 'resonance', 'conjugated', 'single' or 'undetermined' for the bridge u-v;
        side_u is the set of atoms on u's side.

        resonance: a carbonyl or thiocarbonyl carbon C(=O) or C(=S) bonded to a lone-pair donor N, O or S
        whose other substituents are H or C (amide, ester, acid, thioester); the barrier is thousands
        of cm-1. Other donors, such as P(=O)-OH or N-OH, are classified by valence counting alone.

        Pi systems with an odd number of unpaired electrons come in pairs in a closed-shell molecule
        with charge separation (pyridine N-oxide: the ring and the oxygen); valence counting has no
        Kekule structure for them, so their bonds are 'conjugated', never 'multiple'. A single such
        system is a radical and is paired as usual."""
        key = (min(u, v), max(u, v))
        if self.pi.get(key, 0) > 0:
            return 'multiple'
        unresolved = (u in self.unknown or v in self.unknown or (self.rem[u] > 0 and self.rem[v] > 0))
        if unresolved and u not in self.unknown and v not in self.unknown and self.rem[u] == 1 and self.rem[v] == 1:
            #the bridge carries a pi bond in every Kekule structure iff the unpaired pi electrons on one
            #side are odd in number (atoms with no unsaturated neighbor, e.g. nitro O, cannot pair)
            pairable = [a for a in side_u if self.rem[a] > 0 and any(self.rem[w] > 0 for w in self.adj[a])]
            if not any(self.rem[a] > 1 for a in pairable):
                if sum(self.rem[a] for a in pairable) % 2:
                    return 'multiple'
                unresolved = False
        if unresolved:
            return 'undetermined'
        if (self.unsat[u] > 0 or self.unsat[v] > 0) and self._pi_capable(u) and self._pi_capable(v):
            for a, b in ((u, v), (v, u)):
                if self.symbols[a] == 'C' and self.symbols[b] in DONORS and all(
                        self.symbols[x] in ('H', 'C') for x in self.adj[b] if x != a) and \
                        LONE_PAIR[self.symbols[b]] == len(self.adj[b]):
                    for w in self.adj[a]:
                        if w != b and self.pi.get((min(a, w), max(a, w)), 0) > 0 and self.symbols[w] in ('O', 'S'):
                            return 'resonance'
            return 'conjugated'
        return 'single'


#the frame has a symmetry axis along the torsion axis when its principal axis nearest the top axis is
#within FRAME_AXIS_ANGLE (deg) of it and passes within FRAME_ATTACH_TOL (A) of the frame atom bonded to the
#top; such an axis is a fold of the whole frame, not of its local environment. The benchmark frames
#with the symmetry of the top (phenol, thiophenol, selenophenol, pentafluorophenol, toluene, CH3SF5)
#match to 4.0 degrees and 0.002 A at most; frames without it miss by 0.5 A or more (3,5-dimethylanisole)
#or 20 degrees or more (4-methyl-2-nitrophenol)
FRAME_AXIS_ANGLE = 5.0
FRAME_ATTACH_TOL = 0.1
#frame atoms map onto their images within this displacement (A) under a frame fold: a ring of an
#optimized structure deviates by up to 0.13 A (phenol), while the nearest wrong folds miss by 0.49 A
#(C5 on the four fluorines of an SF5 group) and 2.4 A or more (rings)
FRAME_TOL = 0.3


def frame_symmetry(coords, masses, symbols, frame, top_axis, frame_atom):
    """Symmetry number of the frame atoms about their own principal axis (through their center of
    mass) nearest the top axis, or 1 when that axis is more than FRAME_AXIS_ANGLE from the top axis or
    misses `frame_atom` by more than FRAME_ATTACH_TOL, or when the frame lies on the axis."""
    xf = coords[frame]
    mf = masses[frame]
    c = (mf[:, None]*xf).sum(0)/mf.sum()
    ev, vec = la.eigh(calc_I(xf-c, mf))
    t = top_axis/la.norm(top_axis)
    k = int(np.argmax(np.abs(vec.T @ t)))
    #a degenerate pair of moments leaves its axes arbitrary in their plane: take the one along the top axis
    same = [j for j in range(3) if abs(ev[j]-ev[k]) <= SYMMETRIC_TOP_TOL*max(ev[2], 1e-12)]
    if len(same) > 1:
        proj = vec[:, same] @ (vec[:, same].T @ t)
        axis = proj/la.norm(proj)
    else:
        axis = vec[:, k]
    if math.degrees(math.atan2(la.norm(np.cross(axis, t)), abs(axis @ t))) > FRAME_AXIS_ANGLE:
        return 1
    v = coords[frame_atom]-c
    if la.norm(v-(v @ axis)*axis) > FRAME_ATTACH_TOL:
        return 1
    off = xf-c
    if np.all(la.norm(off-np.outer(off @ axis, axis), axis=1) <= AXIS_FLOOR):
        return 1
    return symmetry_number(coords, symbols, frame, axis, c, angular_tol=0.0, floor=FRAME_TOL)[0]


def _top_first(a, b):
    """True when side a is the top rather than b: the smaller moment about the bond, with moments
    equal to TIE_TOL (relative) tied, then fewer atoms, then the lower attached-atom index."""
    ia, ib = a['i_bond'], b['i_bond']
    if abs(ia-ib) > TIE_TOL*max(ia, ib):
        return ia < ib
    if len(a['atoms']) != len(b['atoms']):
        return len(a['atoms']) < len(b['atoms'])
    return a['attach'] < b['attach']


def _i_about_line(coords, masses, atoms, direction, point):
    idx = list(atoms)
    r = coords[idx]-point
    perp = r-np.outer(r @ direction, direction)
    return float(np.sum(masses[idx]*np.sum(perp**2, axis=1)))


def group_formula(symbols, atoms, attach):
    """Hill-like formula of a group, the attached atom's element first: 'CH3', 'SF5', 'C6H5'."""
    cnt = defaultdict(int)
    for a in atoms:
        cnt[symbols[a]] += 1
    first = symbols[attach]
    rest = sorted((s for s in cnt if s != first), key=lambda s: (s == 'H', s != 'C', s))
    return ''.join(f'{s}{cnt[s] if cnt[s] > 1 else ""}' for s in [first, *rest])


def _runs(numbers):
    """Maximal runs of consecutive integers in an ascending list, as (first, last)."""
    out = []
    for x in numbers:
        if out and x == out[-1][1]+1:
            out[-1][1] = x
        else:
            out.append([x, x])
    return out


def rotor_spec(symbols, atoms, one_based=False):
    """The `-r` argument for a rotor in label style: the attached atom first, then the rest in
    ranges of consecutive atoms of one element, e.g. 'C6,H7-H9'. Numbers count from 1 with
    one_based. `selection.resolve_atoms` reads it back to the same list."""
    base = int(bool(one_based))
    atoms = list(atoms)
    items = [f'{symbols[atoms[0]]}{atoms[0]+base}']
    rest = sorted(atoms[1:])
    group = []
    for a in rest:
        if group and (a != group[-1]+1 or symbols[a] != symbols[group[-1]]):
            items.extend(_range_items(symbols, group, base))
            group = []
        group.append(a)
    if group:
        items.extend(_range_items(symbols, group, base))
    return ','.join(items)


def _range_items(symbols, group, base):
    sym = symbols[group[0]]
    if len(group) <= 2:
        return [f'{sym}{a+base}' for a in group]
    return [f'{sym}{group[0]+base}-{sym}{group[-1]+base}']


def _molecular_operations(coords, symbols):
    """{name: permutation} of the symmetry operations of the whole molecule, about the center of
    mass: the principal-axis C2, mirror and inversion operations and, for a symmetric top, C_n
    (n = 3-6) and the mirrors through the unique axis and one atom."""
    n = len(symbols)
    ops = {'C2(a)': np.diag([1., -1., -1.]), 'C2(b)': np.diag([-1., 1., -1.]), 'C2(c)': np.diag([-1., -1., 1.]),
           'sigma(bc)': np.diag([-1., 1., 1.]), 'sigma(ac)': np.diag([1., -1., 1.]),
           'sigma(ab)': np.diag([1., 1., -1.]), 'i': -np.eye(3)}
    I = calc_I(coords.copy(), np.ones(n))
    ev, evec = la.eigh(I)
    top_axis = None
    for k in range(3):
        others = [ev[j] for j in range(3) if j != k]
        if abs(others[0]-others[1]) <= SYMMETRIC_TOP_TOL*max(ev[2], 1e-12) and abs(ev[k]-others[0]) > SYMMETRIC_TOP_TOL*max(ev[2], 1e-12):
            top_axis = evec[:, k]
    named = {name: M for name, M in ops.items()}
    if top_axis is not None:
        k = top_axis
        for m in range(3, 7):
            th = 2*math.pi/m
            K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
            named[f'C{m}'] = np.eye(3)+math.sin(th)*K+(1-math.cos(th))*(K @ K)
        for i in range(n):
            r = coords[i]-(coords[i] @ k)*k
            if la.norm(r) > SYM_TOL:
                nrm = np.cross(k, r)
                nrm /= la.norm(nrm)
                named[f'sigma_v({symbols[i]}{i})'] = np.eye(3)-2*np.outer(nrm, nrm)
    perms = {}
    for name, M in named.items():
        Y = coords @ M.T
        perm = []
        for i in range(n):
            dd = la.norm(Y[i]-coords, axis=1)
            j = int(np.argmin(dd))
            if dd[j] > SYM_TOL or symbols[j] != symbols[i]:
                break
            perm.append(j)
        else:
            if len(set(perm)) == n:
                perms[name] = perm
    return perms


def _geometry(geometry, frame, input_format):
    if isinstance(geometry, Geometry):
        if frame is not None or input_format is not None:
            raise ValueError('frame and input_format apply only when reading a file; '
                             'a Geometry is already one frame of a file')
        return geometry
    return read_geometry(geometry, input_format, frame)


def _parse_folds(folds):
    if folds is None:
        return None
    if isinstance(folds, int):
        folds = (folds,)
    folds = tuple(int(f) for f in folds)
    if not folds or any(f < 1 for f in folds):
        raise ValueError('folds must be positive integers, or None for all')
    return folds


def find_rotors(geometry, folds=(3,), isotopes=None, frame=None, input_format=None):
    """Search a geometry for internal-rotor candidates and return a `RotorSearch`.

    geometry: a path or a `Geometry` (frame and input_format apply only to a path).
    folds: the symmetry numbers sigma of the tops to list, as a tuple of ints, or None for all.
    isotopes: atom index -> mass number, applied to I_alpha and F only; the search itself
    uses parent masses.

    A candidate is the top on one side of an acyclic bond between atoms that both have a
    neighbor (one top per bond). The top is the side with sigma >= 3 when the other has sigma <= 2,
    otherwise the side with the smaller moment about the bond. Listed are tops with sigma >= 2
    and tops of one heavy atom (OH, SH, pyramidal NH2), at most MAX_TOP_HEAVY heavy atoms, across a
    bond that is neither multiple nor an amide, ester or acid C(=O)-X bond, whose kinetics pass
    the validation of `compute`. Groups of sigma 1 with two or more heavy atoms (CHO, vinyl,
    acetyl, ethyl) are never listed; they can still be given to `compute`.
    """
    folds = _parse_folds(folds)
    geometry = _geometry(geometry, frame, input_format)
    parent = dataclasses.replace(geometry, mass_numbers=(None,)*geometry.natoms)
    res = compute(parent)
    syms = [a.symbol for a in res.atoms]
    n = len(syms)
    X = res.pas_coords
    mp = np.asarray([Atom(s).mass for s in syms])
    vdw = np.asarray([a.vdw for a in res.atoms])
    conn = covalent_bonds(la.norm(X[:, None]-X[None], axis=2), vdw)
    np.fill_diagonal(conn, False)
    adj = [[int(j) for j in np.flatnonzero(conn[i])] for i in range(n)]
    orders = BondOrders(syms, adj)
    heavy = lambda atoms: sum(1 for a in atoms if syms[a] != 'H')

    def describe(atoms, attach, frame_atom):
        """Symmetry line and sigma of a group of atoms hanging from attach."""
        order = [attach]+sorted(set(atoms)-{attach})
        defs = rotor_axis_definitions(X, mp, order, frame_atom)
        axis, point = defs['principal'] if 'principal' in defs else defs['bond']
        sigma, dev = symmetry_number(X, syms, order, axis, point, X[attach]-X[frame_atom])
        return dict(attach=attach, frame_atom=frame_atom, atoms=set(atoms), order=order, axis=axis, point=point,
                    sigma=sigma, deviation=dev)

    found = []
    for u, v in bridges(adj):
        su, sv = side_of(adj, u, v), side_of(adj, v, u)
        if len(su) < 2 or len(sv) < 2:
            continue
        bdir = (X[v]-X[u])/la.norm(X[v]-X[u])
        sides = []
        for at, fr, s in ((u, v, su), (v, u, sv)):
            d = describe(s, at, fr)
            d['i_bond'] = _i_about_line(X, mp, s, bdir, X[u])
            sides.append(d)
        a, b = sides
        if (a['sigma'] >= 3) != (b['sigma'] >= 3):
            top, other = (a, b) if a['sigma'] >= 3 else (b, a)
        else:
            top, other = (a, b) if _top_first(a, b) else (b, a)
        found.append((top, other, orders.classify(u, v, su)))

    rejected = []
    eligible = []
    for top, other, cls in found:
        if not (top['sigma'] >= 2 or heavy(top['atoms']) == 1):
            continue
        atoms = tuple(top['order'])
        wanted = folds is None or top['sigma'] in folds
        reason = None
        if cls == 'multiple':
            reason = 'multiple bond'
        elif cls == 'resonance':
            reason = 'amide, ester or acid C(=O)-X bond'
        elif heavy(top['atoms']) > MAX_TOP_HEAVY:
            reason = f'top of {heavy(top["atoms"])} heavy atoms (more than {MAX_TOP_HEAVY})'
        if reason is None:
            eligible.append((top, other, cls))
        elif wanted:
            rejected.append((atoms, reason))

    valid = []
    for top, other, cls in eligible:
        atoms = top['order']
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                r = compute(geometry, rotor_atoms=atoms, isotopes=isotopes).rotor
        except ValueError as e:
            if folds is None or top['sigma'] in folds:
                rejected.append((tuple(atoms), str(e)))
            continue
        valid.append((top, other, cls, r))
    valid.sort(key=lambda t: (t[0]['attach'], tuple(t[0]['order'])))

    def sigma_frame(top, other):
        """sigma of the frame about its own principal axis nearest the top axis, 1 when there is no such axis."""
        return frame_symmetry(X, mp, syms, sorted(other['atoms']), top['axis'], top['frame_atom'])

    perms = _molecular_operations(X, syms)
    shown = [t for t in valid if folds is None or t[0]['sigma'] in folds]
    shown_ids = {id(t) for t in shown}
    hidden = [t for t in valid if id(t) not in shown_ids]
    atom_sets = [set(t[0]['order']) for t in shown]

    def build(t, k):
        top, other, cls, r = t
        sf = sigma_frame(top, other)
        sigma = top['sigma']
        notes = []
        mn = {a: m for a, m in zip(range(n), geometry.mass_numbers) if m is not None}
        mn.update(isotopes or {})
        iso = [f'{syms[a]}{a}-{mn[a]}' for a in top['order'] if a in mn]
        if iso:
            notes.append(f'isotopes: {",".join(iso)} (the symmetry numbers are those of the parent top)')
        if cls == 'conjugated':
            notes.append('conjugated bond')
        elif cls == 'undetermined':
            notes.append('bond order undetermined')
        ang = 0.0 if r.axis_definition == 'bond' else r.axis_angles['bond']
        contains = tuple(j for j, s in enumerate(atom_sets) if j != k and s < atom_sets[k]) if k is not None else ()
        within = tuple(j for j, s in enumerate(atom_sets) if j != k and s > atom_sets[k]) if k is not None else ()
        equivalent = ()
        if k is not None:
            eq = []
            for j, s in enumerate(atom_sets):
                if j == k:
                    continue
                for name, perm in perms.items():
                    if {perm[a] for a in top['order']} == s:
                        eq.append((j, name))
                        break
            equivalent = tuple(eq)
        return RotorCandidate(atoms=tuple(top['order']), frame_atom=top['frame_atom'],
                              group=group_formula(syms, top['order'], top['attach']), symmetry_number=sigma,
                              symmetry_deviation=float(top['deviation']), frame_symmetry=sf,
                              periodicity=math.lcm(sigma, sf), bond=cls,
                              axis_definition=r.axis_definition, axis_bond_angle=float(ang), i_alpha=float(r.i_alpha),
                              F0=float(r.F0), F=float(r.F), contains=contains, within=within, equivalent=equivalent,
                              notes=tuple(notes))

    cands = [build(t, k) for k, t in enumerate(shown)]
    others = tuple(build(t, None) for t in hidden)

    #combined command: leaf tops first, then the remaining disjoint ones, each kept only if the
    #cumulative set passes `compute` (that also catches two tops on one torsion)
    chosen = []
    same = {}
    for k in sorted(range(len(cands)), key=lambda k: (len(cands[k].contains) > 0, cands[k].atoms[0])):
        c = cands[k]
        if any(set(c.atoms) & set(cands[j].atoms) for j in chosen):
            continue
        trial = chosen+[k]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)
                compute(geometry, rotor_atoms=[list(cands[j].atoms) for j in trial], isotopes=isotopes)
            chosen = trial
        except DependentTorsionsError:
            for j in chosen:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore', UserWarning)
                        compute(geometry, rotor_atoms=[list(cands[j].atoms), list(c.atoms)], isotopes=isotopes)
                except DependentTorsionsError:
                    same[k] = j
                    break
                except ValueError:
                    pass
        except ValueError:
            pass
    cands = [dataclasses.replace(c, same_torsion_as=same.get(k),
                                 notes=c.notes+((f'same torsion as [{same[k]+1}]',) if k in same else ()))
             for k, c in enumerate(cands)]
    chosen.sort(key=lambda k: cands[k].atoms[0])
    return RotorSearch(candidates=tuple(cands), other_folds=others, rejected=tuple(rejected), combined=tuple(chosen),
                       folds=folds, symbols=tuple(syms))


def _fold_words(folds):
    return 'all tops' if folds is None else ' and '.join(f'{f}-fold' for f in folds)+' tops'


def _not_folds(folds):
    """'3-fold', '3- or 4-fold', '3-, 4- or 5-fold': the folds a listing excludes."""
    if len(folds) == 1:
        return f'{folds[0]}-fold'
    return '-, '.join(map(str, folds[:-1]))+f'- or {folds[-1]}-fold'


def combined_command(search, one_based=False):
    """The `-r` options that put the combined tops in one calculation ('' when there are none)."""
    return ' '.join(f'-r {rotor_spec(search.symbols, search.candidates[k].atoms, one_based)}' for k in search.combined)


def short_reason(reason):
    """The first sentence of a rejection reason, cut at its first semicolon when it is longer than
    SHORT_REASON characters."""
    first = reason.split('. ')[0].rstrip('.')
    if len(first) > SHORT_REASON and '; ' in first:
        first = first.split('; ')[0]
    return first


def format_rotor_search(search, name, one_based=False):
    """The `--find-rotors` listing for a `RotorSearch`: a table of candidates with notes, the tops
    hidden by the fold filter, one line for each would-be candidate that was rejected, and the
    combined command."""
    base = int(bool(one_based))
    syms = search.symbols
    rows = [['#', 'group', 'on', '-r spec', 'n', 'V (est.)', 'bond', 'I_alpha/amu A^2', 'F/GHz', 'axis']]
    for k, c in enumerate(search.candidates, 1):
        rows.append([str(k), c.group, f'{syms[c.frame_atom]}{c.frame_atom+base}', rotor_spec(syms, c.atoms, one_based),
                     str(c.symmetry_number), str(c.periodicity), c.bond, f'{c.i_alpha:.3f}', f'{c.F/1e3:.1f}', c.axis_definition])
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    fmt = lambda r: '  '+'  '.join(x.ljust(w) for x, w in zip(r, widths)).rstrip()
    lines = [f'rotor candidates: {name} ({_fold_words(search.folds)}; atoms numbered from {base})']
    if search.candidates:
        lines.append(fmt(rows[0]))
        for k, c in enumerate(search.candidates):
            lines.append(fmt(rows[k+1]))
            notes = list(c.notes)
            if c.contains:
                notes.append('contains '+', '.join(f'[{j+1}]' for j in c.contains))
            if c.within:
                notes.append('within '+', '.join(f'[{j+1}]' for j in c.within))
            if c.equivalent:
                notes.append('equivalent to '+', '.join(f'[{j+1}] by {op}' for j, op in c.equivalent))
            if c.symmetry_deviation > SYMMETRY_NOTE_DEVIATION:
                notes.append(f'symmetry deviation {c.symmetry_deviation:.3f} A (within {ANGULAR_TOL} rad of rotation)')
            lines += [f'      {x}' for x in notes]
    else:
        lines.append('  none')
    if search.other_folds:
        words = ', '.join(f'{c.group} on {syms[c.frame_atom]}{c.frame_atom+base} ({c.symmetry_number}-fold)'
                          for c in search.other_folds)
        need = ','.join(str(f) for f in sorted({c.symmetry_number for c in search.other_folds}))
        lines.append(f'other tops (not {_not_folds(search.folds)}): {words}; use --rotor-folds {need} or all')
    elif search.folds is not None:
        lines.append(f'other tops (not {_not_folds(search.folds)}): none')
    for atoms, reason in sorted(search.rejected, key=lambda r: tuple(r[0])):
        lines.append(f'excluded: {rotor_spec(syms, atoms, one_based)}: {short_reason(reason)}')
    cmd = combined_command(search, one_based)
    if cmd:
        lines.append(f'combined: {cmd}')
    return '\n'.join(lines)
