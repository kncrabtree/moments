"""Rotational symmetry number of a group of atoms about a line."""
import math

import numpy as np
import numpy.linalg as la

#largest atom displacement (A) for which a whole-molecule operation maps an atom onto its image
SYM_TOL = 0.15
#a rotation maps a group onto itself when every atom lands within ANGULAR_TOL (rad of rotation
#about the axis, i.e. displacement over the atom's distance from the axis) of an atom of its
#element: methyls (0.13 A at r = 1.0 A) and a tert-butyl group (a 9 degree twist of a methyl) pass,
#while the nearest wrong fold (C4 on a methyl, 0.53 A at r = 1.0 A) misses by a factor of 3
ANGULAR_TOL = 0.15
#atoms nearer the axis than ANGULAR_TOL*r allows are held to this displacement (A) instead, the
#whole-molecule tolerance: a C2 turn moves an atom by twice its distance from the axis, and the
#para hydrogen of the phenol r_s ring sits 0.051 A off the principal axis of its ring (0.102 A displaced)
AXIS_FLOOR = 0.15
#a fold of 2 or more needs the attached atom on the axis within ATTACH_TOL (A) and the axis within
#BOND_ANGLE_TOL (deg) of the bond to the frame: the torsion axis of a top passes through its
#attachment and follows the bond, whereas a pseudo-C2 axis of a group such as HC(=O)O- or a
#pyramidal NH2 does neither
ATTACH_TOL = 0.15
BOND_ANGLE_TOL = 15.0
#folds tested, largest first
FOLDS_TESTED = (6, 5, 4, 3, 2)


def rotate(x, axis, point, angle):
    """Rotate the points x (N,3) by angle (rad) about the line through point along axis."""
    k = axis/la.norm(axis)
    v = x-point
    c, s = math.cos(angle), math.sin(angle)
    return point+v*c+np.cross(k, v)*s+np.outer(v @ k, k)*(1-c)


def rotation_deviation(coords, symbols, atoms, axis, point, n, angular_tol=ANGULAR_TOL, floor=AXIS_FLOOR):
    """(worst displacement in A, fits) of the best same-element pairing of `atoms` after a rotation
    by 2 pi/n about the line. fits is True when every atom lands within max(angular_tol times its
    distance from the line, floor) of its partner; no such pairing gives (math.inf, False)."""
    idx = list(atoms)
    x = coords[idx]
    y = rotate(x, axis, point, 2*math.pi/n)
    k = axis/la.norm(axis)
    v = x-point
    r_perp = la.norm(v-np.outer(v @ k, k), axis=1)
    worst = 0.0
    fits = True
    used = set()
    for i in range(len(idx)):
        best, bj = math.inf, None
        for j in range(len(idx)):
            if symbols[idx[j]] != symbols[idx[i]] or j in used:
                continue
            d = la.norm(y[i]-x[j])
            if d < best:
                best, bj = d, j
        if bj is None:
            return math.inf, False
        used.add(bj)
        worst = max(worst, best)
        if best > max(angular_tol*r_perp[i], floor):
            fits = False
    return worst, fits


def attachment_on_axis(coords, attach, bond_axis, axis, point):
    """True when the attached atom lies within ATTACH_TOL of the line and the line is within
    BOND_ANGLE_TOL of the bond direction `bond_axis` (frame toward attach)."""
    k = axis/la.norm(axis)
    v = coords[attach]-point
    if la.norm(v-(v @ k)*k) > ATTACH_TOL:
        return False
    b = bond_axis/la.norm(bond_axis)
    return math.degrees(math.atan2(la.norm(np.cross(b, k)), abs(b @ k))) <= BOND_ANGLE_TOL


def symmetry_number(coords, symbols, atoms, axis, point, bond_axis=None, angular_tol=ANGULAR_TOL, floor=AXIS_FLOOR):
    """(sigma, deviation): the largest n in FOLDS_TESTED whose rotation maps the group onto
    itself (see rotation_deviation), and its worst displacement (A); (1, 0.0) when there is none.

    bond_axis: the bond direction (frame toward the first atom) of a top. With it a fold of 2 or
    more is accepted only when `attachment_on_axis` holds; without it the group is tested alone.
    angular_tol and floor set the per-atom tolerance of rotation_deviation."""
    if bond_axis is not None and not attachment_on_axis(coords, atoms[0], bond_axis, axis, point):
        return 1, 0.0
    for n in FOLDS_TESTED:
        dev, fits = rotation_deviation(coords, symbols, atoms, axis, point, n, angular_tol, floor)
        if fits:
            return n, dev
    return 1, 0.0
