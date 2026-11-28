"""Rotational symmetry number of a group of atoms about a line."""
import math

import numpy as np
import numpy.linalg as la

#largest atom displacement (A) for which a rotation maps a group onto itself. Methyls
#and a tert-butyl group deviate by up to 0.13 A; the nearest wrong fold (C4 on a
#methyl) misses by 0.53 A
SYM_TOL = 0.15
#folds tested, largest first
FOLDS_TESTED = (6, 5, 4, 3, 2)


def rotate(x, axis, point, angle):
    """Rotate the points x (N,3) by angle (rad) about the line through point along axis."""
    k = axis/la.norm(axis)
    v = x-point
    c, s = math.cos(angle), math.sin(angle)
    return point+v*c+np.cross(k, v)*s+np.outer(v @ k, k)*(1-c)


def rotation_deviation(coords, symbols, atoms, axis, point, n):
    """Largest displacement of the best same-element pairing of `atoms` after a rotation
    by 2 pi/n about the line (math.inf when no such pairing exists)."""
    idx = list(atoms)
    x = coords[idx]
    y = rotate(x, axis, point, 2*math.pi/n)
    worst = 0.0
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
            return math.inf
        used.add(bj)
        worst = max(worst, best)
    return worst


def symmetry_number(coords, symbols, atoms, axis, point, tol=SYM_TOL):
    """(sigma, deviation): the largest n in FOLDS_TESTED whose rotation maps the group onto
    itself within tol, and its worst displacement (A); (1, 0.0) when there is none."""
    for n in FOLDS_TESTED:
        dev = rotation_deviation(coords, symbols, atoms, axis, point, n)
        if dev <= tol:
            return n, dev
    return 1, 0.0
