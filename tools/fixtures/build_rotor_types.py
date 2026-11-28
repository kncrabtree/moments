"""Write the idealized molecules of tests/data/rotors/ that exercise the rotor-type table.

Run from anywhere: `python tools/fixtures/build_rotor_types.py`. Every geometry is built from fixed bond
lengths and angles, so the files are reproducible and contain no program output.
"""
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2]/'tests'/'data'/'rotors'
TET = math.radians(109.4712)
X = np.array([1.0, 0, 0])


def write(name, atoms):
    with open(OUT/f'{name}.xyz', 'w') as f:
        f.write(f'{len(atoms)}\n{name} idealized\n')
        for s, x in atoms:
            f.write(f'{s} {x[0]:.10f} {x[1]:.10f} {x[2]:.10f}\n')


def rot_x(v, ang):
    c, s = math.cos(ang), math.sin(ang)
    return np.array([v[0], c*v[1]-s*v[2], s*v[1]+c*v[2]])


def ring(x0, subs, tilt=0.0, n_at=(), r=1.39):
    """Six-ring along +x: ring atom 0 at x0 (attached toward -x), para atom at x0+2r. subs[k] is the
    substituent of ring atom k (k = 1..5) as (symbol, bond length) or None; n_at: ring positions that are N."""
    c = np.array([x0+r, 0, 0])
    out = []
    for k in range(6):
        ang = math.pi+k*math.pi/3
        p = c+rot_x(np.array([r*math.cos(ang), r*math.sin(ang), 0]), tilt)
        out.append(('N' if k in n_at else 'C', p))
    for k in range(1, 6):
        if subs.get(k) is None:
            continue
        s, L = subs[k]
        d = out[k][1]-c
        d /= np.linalg.norm(d)
        out.append((s, out[k][1]+L*d))
    return out


def phenyl_frame():
    """Phenyl ring with H on ring atoms 1-5 and ring atom 0 at the origin, attached toward +x."""
    at = ring(0.0, {k: ('H', 1.08) for k in range(1, 6)})
    return [(s, np.array([-x[0], x[1], x[2]])) for s, x in at]


def tet_group(center, axis, subs, L, twist=0.0, ang=TET):
    """Substituents on center, opposite to -axis (the bond comes from -axis)."""
    axis = np.asarray(axis, float)/np.linalg.norm(axis)
    u = np.cross(axis, [0, 0, 1.0])
    if np.linalg.norm(u) < 1e-6:
        u = np.cross(axis, [0, 1.0, 0])
    u /= np.linalg.norm(u)
    w = np.cross(axis, u)
    out = []
    for k, s in enumerate(subs):
        phi = twist+2*math.pi*k/len(subs)
        d = -math.cos(ang)*axis+math.sin(ang)*(math.cos(phi)*u+math.sin(phi)*w)
        out.append((s, center+L*d))
    return out


def on_phenyl(group):
    return phenyl_frame()+group


def build():
    c = np.array([1.51, 0, 0])
    write('ph-ccl3', on_phenyl([('C', c)]+tet_group(c, X, ['Cl']*3, 1.77)))
    c = np.array([1.87, 0, 0])
    write('ph-sih3', on_phenyl([('Si', c)]+tet_group(c, X, 'HHH', 1.48)))
    c = np.array([1.95, 0, 0])
    write('ph-geh3', on_phenyl([('Ge', c)]+tet_group(c, X, 'HHH', 1.53)))
    c = np.array([1.47, 0, 0])
    write('anilinium', on_phenyl([('N', c)]+tet_group(c, X, 'HHH', 1.03)))
    c = np.array([1.56, 0, 0])
    sixty = math.radians(60)
    write('ph-bf2', on_phenyl([('B', c), ('F', c+1.32*np.array([math.cos(sixty), math.sin(sixty), 0])),
                               ('F', c+1.32*np.array([math.cos(sixty), -math.sin(sixty), 0]))]))
    # SiMe3: three methyls on Si
    c = np.array([1.87, 0, 0])
    grp = [('Si', c)]
    me = tet_group(c, X, 'CCC', 1.87)
    p0 = me[0][1]
    m0 = [('C', p0)]+tet_group(p0, p0-c, 'HHH', 1.09, twist=math.pi/3)
    for k in range(3):
        grp += [(s, c+rot_x(p-c, 2*math.pi*k/3)) for s, p in m0]
    write('ph-sime3', on_phenyl(grp))
    # ammonia borane
    b = np.zeros(3)
    n = np.array([1.66, 0, 0])
    write('ammonia-borane', [('B', b), ('N', n)]+tet_group(b, -X, 'HHH', 1.21)
          +tet_group(n, X, 'HHH', 1.02, twist=math.pi/3))
    # biaryls: the second ring at x = 1.48, tilted 40 degrees
    h5 = {k: ('H', 1.08) for k in range(1, 6)}

    def biaryl(name, subs, n_at=()):
        write(name, phenyl_frame()+ring(1.48, subs, tilt=math.radians(40), n_at=n_at))

    biaryl('pentafluorobiphenyl', {k: ('F', 1.35) for k in range(1, 6)})
    biaryl('4-phenylpyridine', {1: ('H', 1.08), 2: ('H', 1.08), 4: ('H', 1.08), 5: ('H', 1.08)}, n_at=(3,))
    biaryl('2-phenylpyridine', {2: ('H', 1.08), 3: ('H', 1.08), 4: ('H', 1.08), 5: ('H', 1.08)}, n_at=(1,))
    at = phenyl_frame()+ring(1.48, {**h5, 3: ('C', 1.44)}, tilt=math.radians(40))
    cx = [p for s, p in at if s == 'C'][-1]
    write('4-cyanobiphenyl', at+[('N', cx+np.array([1.16, 0, 0]))])
    # toluene with one methyl hydrogen turned by 20 degrees about the C3 axis
    c = np.array([1.50, 0, 0])
    g = tet_group(c, X, 'HHH', 1.09)
    s0, p0 = g[0]
    th = math.radians(20)
    v = p0-c
    g[0] = (s0, c+np.array([v[0], math.cos(th)*v[1]-math.sin(th)*v[2], math.sin(th)*v[1]+math.cos(th)*v[2]]))
    write('toluene-h-off20', on_phenyl([('C', c)]+g))
    # aniline with the HNH plane tilted by tau (deg) from the C-N bond
    for tau in (0, 42):
        nn = np.array([1.40, 0, 0])
        t = math.radians(tau)
        hh = []
        for sgn in (1, -1):
            d = np.array([math.cos(sixty), sgn*math.sin(sixty), 0])
            d = np.array([d[0]*math.cos(t), d[1], d[0]*math.sin(t)])
            hh.append(('H', nn+1.01*d/np.linalg.norm(d)))
        write(f'aniline-tau{tau}', on_phenyl([('N', nn)]+hh))
    # formic acid, planar trans: the OH torsion across a carbonyl carbon
    co = 1.35
    c = np.zeros(3)
    ang = math.radians(125)
    write('formic-acid', [('C', c), ('O', 1.20*np.array([math.cos(ang/2), math.sin(ang/2), 0])),
                          ('O', co*np.array([math.cos(ang/2), -math.sin(ang/2), 0])),
                          ('H', 1.09*np.array([-1.0, 0, 0])),
                          ('H', co*np.array([math.cos(ang/2), -math.sin(ang/2), 0])
                           +0.97*np.array([math.cos(math.radians(10.5)), math.sin(math.radians(10.5)), 0]))])


if __name__ == '__main__':
    build()
