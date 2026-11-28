"""Rotations of a group of atoms about a line: the symmetry number of a frame and the deviation of a top."""
import math

import numpy as np
import numpy.linalg as la

#largest atom displacement (A) for which a whole-molecule operation maps an atom onto its image
SYM_TOL = 0.15
#atoms within this distance (A) of the axis are left out of the rotation-angle error: their angle is
#ill defined, and a turn about the axis moves them by less than the geometry's own noise
AXIS_FLOOR = 0.15
#a turn about an axis moves an atom by its angle times its distance from the axis; the angle error is
#reported for atoms farther than this (A)
ANGLE_MIN_RADIUS = 0.3
#folds tested, largest first
FOLDS_TESTED = (6, 5, 4, 3, 2)


def rotate(x, axis, point, angle):
    """Rotate the points x (N,3) by angle (rad) about the line through point along axis."""
    k = axis/la.norm(axis)
    v = x-point
    c, s = math.cos(angle), math.sin(angle)
    return point+v*c+np.cross(k, v)*s+np.outer(v @ k, k)*(1-c)


def _pairing(coords, symbols, atoms, axis, point, n):
    """(displacements, distances from the line) of the best same-element pairing of `atoms` after a
    rotation by 2 pi/n about the line (each atom to its nearest unused image); None when some element
    has no partner."""
    idx = list(atoms)
    x = coords[idx]
    y = rotate(x, axis, point, 2*math.pi/n)
    k = axis/la.norm(axis)
    v = x-point
    r_perp = la.norm(v-np.outer(v @ k, k), axis=1)
    disp = []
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
            return None
        used.add(bj)
        disp.append(best)
    return np.array(disp), r_perp


def rotation_error(coords, symbols, atoms, axis, point, n):
    """(worst displacement in A, worst rotation-angle error in deg) of `atoms` after a rotation by
    2 pi/n about the line. The angle error of an atom is its displacement over its distance from the
    line, for atoms farther than ANGLE_MIN_RADIUS; it is scale-free, so a methyl and a tert-butyl
    group compare directly. (inf, inf) when no same-element pairing exists."""
    p = _pairing(coords, symbols, atoms, axis, point, n)
    if p is None:
        return math.inf, math.inf
    disp, r = p
    far = r > ANGLE_MIN_RADIUS
    angle = float(np.degrees(np.max(disp[far]/r[far]))) if far.any() else 0.0
    return float(disp.max()), angle


def symmetry_number(coords, symbols, atoms, axis, point, tol):
    """The largest n in FOLDS_TESTED whose rotation about the line maps every atom of the group onto an
    atom of its element within `tol` (A); 1 when there is none."""
    for n in FOLDS_TESTED:
        p = _pairing(coords, symbols, atoms, axis, point, n)
        if p is not None and p[0].max() <= tol:
            return n
    return 1
