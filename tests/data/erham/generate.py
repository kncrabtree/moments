"""Generator of the synthetic CH3-O-O-CH3 geometries (JMOL xyz) in this directory: two methyl tops
with large rho vectors and chosen symmetry. Run from any directory: python generate.py
  peroxC1: C1 (non-equivalent tops); peroxCs: Cs, cis, non-equivalent
  peroxC2: C2 along c (gauche); peroxC2b: C2 along b; peroxC2a: C2 along a (Xe on the axis)
  peroxC2v: cis C2v with C2 along b; peroxC2va: cis C2v with C2 along a (Xe on the axis)
  peroxC2h: trans C2h; peroxCi: trans plus an inversion pair of He off the normal (Ci, rho out of
  the ab plane)
  peroxCsE1, peroxCsE2: equivalent tops related by a mirror plane (bc, ac)
Atoms: 0 O1, 1 O2, 2 C1, 3-5 H on C1, 6 C2, 7-9 H on C2. Tops: 2,3,4,5 and 6,7,8,9 (spectators last).
"""
from pathlib import Path

import numpy as np


def place(a, b, c, r, ang, dih):
    """Position d with |d-c| = r, angle(b,c,d) = ang, dihedral(a,b,c,d) = dih (deg)."""
    ang, dih = np.radians(ang), np.radians(dih)
    bc = c - b
    bc /= np.linalg.norm(bc)
    n = np.cross(b - a, bc)
    n /= np.linalg.norm(n)
    m = np.cross(n, bc)
    d2 = np.array([-r * np.cos(ang), r * np.sin(ang) * np.cos(dih), r * np.sin(ang) * np.sin(dih)])
    return c + d2[0] * bc + d2[1] * m + d2[2] * n


def build(roo=1.45, rc=(1.42, 1.42), ang=(105.0, 105.0), dih=119.0, hphase=(180.0, 180.0), rch=1.09):
    O1 = np.array([0.0, 0.0, 0.0])
    O2 = np.array([roo, 0.0, 0.0])
    ref = np.array([0.0, 1.0, 0.0])
    C1 = place(O2 + ref, O2, O1, rc[0], ang[0], 0.0)
    C2 = place(C1, O1, O2, rc[1], ang[1], dih)
    at = [('O', O1), ('O', O2), ('C', C1)]
    for k in range(3):
        at.append(('H', place(O2, O1, C1, rch, 109.47, hphase[0] + 120 * k)))
    at.append(('C', C2))
    for k in range(3):
        at.append(('H', place(O1, O2, C2, rch, 109.47, hphase[1] + 120 * k)))
    return at


def write(path, name, at):
    with open(path, 'w') as f:
        f.write(f'{len(at)}\n{name}\n')
        for s, p in at:
            f.write(f'{s} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}\n')


def with_spectators(at, sym, dists, along):
    """Add spectator atoms (no rotor bonds) at the O-O midpoint + d * u for d in dists, where u is
    'c2' (axis through the O-O midpoint and the C-C midpoint) or 'normal' (normal to the COO plane)."""
    P = {k: p for k, (s, p) in enumerate(at)}
    m = (P[0] + P[1]) / 2
    if along == 'c2':
        u = (P[2] + P[6]) / 2 - m
    else:
        u = np.cross(P[1] - P[0], P[2] - P[0])
    u /= np.linalg.norm(u)
    return at + [(sym, m + d * u) for d in dists]


if __name__ == '__main__':
    here = Path(__file__).parent
    out = lambda name: here / f'{name}.xyz'
    write(out('peroxC2a'), 'synthetic CH3OOCH3 C2 with C2 along a',
          with_spectators(build(dih=119.0), 'Xe', (3.5, -3.5), 'c2'))
    write(out('peroxCsE1'), 'synthetic CH3OOCH3 Cs equivalent (He)',
          with_spectators(build(dih=0.0), 'He', (1.5,), 'normal'))
    write(out('peroxCsE2'), 'synthetic CH3OOCH3 Cs equivalent (Xe)',
          with_spectators(build(dih=0.0), 'Xe', (3.0,), 'normal'))
    write(out('peroxC2va'), 'synthetic CH3OOCH3 C2v with C2 along a',
          with_spectators(build(dih=0.0), 'Xe', (3.5, -3.5), 'c2'))
    write(out('peroxC2'), 'synthetic CH3OOCH3 C2', build())
    write(out('peroxC1'), 'synthetic CH3OOCH3 C1',
          build(rc=(1.41, 1.47), ang=(103.0, 110.0), dih=112.0, hphase=(180.0, 160.0)))
    write(out('peroxCs'), 'synthetic CH3OOCH3 Cs cis non-equivalent',
          build(rc=(1.41, 1.47), ang=(103.0, 112.0), dih=0.0))
    write(out('peroxC2b'), 'synthetic CH3OOCH3 C2 near cis', build(dih=50.0))
    write(out('peroxC2v'), 'synthetic CH3OOCH3 cis C2v', build(dih=0.0))
    write(out('peroxC2h'), 'synthetic CH3OOCH3 trans C2h', build(dih=180.0))
    u = np.array([0.3, 0.6, 0.75]) / np.linalg.norm([0.3, 0.6, 0.75])
    trans = build(dih=180.0)
    mid = (trans[0][1] + trans[1][1]) / 2
    write(out('peroxCi'), 'synthetic CH3OOCH3 Ci with rho out of the ab plane (He)',
          trans + [('He', mid + 1.6 * u), ('He', mid - 1.6 * u)])
