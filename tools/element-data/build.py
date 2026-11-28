"""Build src/rotmoments/data/elements.json from primary sources.

Sources (in sources/, see README.md):
  mass_1.mas20.txt    AME2020 atomic masses (IAEA AMDC)
  nist_srd144_all.txt NIST SRD 144 isotopic compositions (text records)
  legacy_vdw_color.json  vdW radii (CRC 95th ed., via mendeleev) and Jmol colors

Run from anywhere:  python tools/element-data/build.py
"""
import json
import re
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / 'sources'
OUT = HERE.parents[1] / 'src' / 'rotmoments' / 'data' / 'elements.json'


def read_ame(path):
    """{(Z, A): (symbol, mass in u, estimated)} from the AME2020 mass table.

    Fixed-width Fortran format (header of the file):
    a1,i3,i5,i5,i5,1x,a3,a4,1x,f14.6,f12.6,f13.5,1x,f10.5,1x,a2,f13.5,f11.5,1x,i3,1x,f13.6,f12.6
    '#' in place of the decimal point marks an estimated (non-experimental) value.
    """
    lines = path.read_text().splitlines()
    start = next(i for i, l in enumerate(lines) if 'micro-u' in l) + 1
    out = {}
    for l in lines[start:]:
        if not l.strip():
            continue
        z = int(l[9:14])
        a = int(l[14:19])
        el = l[20:23].strip()
        if z == 0:                       # free neutron
            continue
        whole = l[106:109].strip()
        frac = l[110:123].strip()
        est = '#' in frac
        mass = Decimal(whole) + Decimal(frac.replace('#', '.')) / Decimal(10**6)
        out[(z, a)] = (el, float(mass), est)
    return out


def read_nist(path):
    """{(Z, A): isotopic composition as a fraction (Decimal)} for natural isotopes."""
    out = {}
    for rec in path.read_text().strip().split('\n\n'):
        f = dict(line.split(' = ', 1) if ' = ' in line else (line.rstrip(' ='), '')
                 for line in rec.splitlines())
        comp = f.get('Isotopic Composition', '').strip()
        if comp:
            comp = re.sub(r'\(.*\)', '', comp)
            out[(int(f['Atomic Number']), int(f['Mass Number']))] = Decimal(comp)
    return out


def main():
    ame = read_ame(SRC / 'mass_1.mas20.txt')
    nist = read_nist(SRC / 'nist_srd144_all.txt')
    legacy = json.loads((SRC / 'legacy_vdw_color.json').read_text())
    missing = set(nist) - set(ame)
    assert not missing, f'natural isotopes missing from AME2020: {missing}'

    zs = sorted({z for z, _ in ame})
    elements = {}
    for z in zs:
        isos = {a: v for (zz, a), v in ame.items() if zz == z}
        sym = next(iter(isos.values()))[0]
        iso_out = {}
        for a in sorted(isos):
            _, mass, est = isos[a]
            ab = nist.get((z, a))
            iso_out[str(a)] = {
                'mass': mass,
                'abundance': None if ab is None else float(ab * 100),   # percent
                'estimated': est,
            }
        natural = {a: nist[(z, a)] for a in isos if (z, a) in nist}
        default = max(natural, key=natural.get) if natural else None
        lg = legacy[sym]
        elements[sym] = {'Z': z, 'default': default, 'vdw': lg['vdw'],
                         'color': lg['color'], 'isotopes': iso_out}

    meta = {
        'masses': 'AME2020: M. Wang et al., Chin. Phys. C 45, 030003 (2021); '
                  'https://www-nds.iaea.org/amdc/ame2020/mass_1.mas20.txt',
        'abundances': 'NIST SRD 144, Atomic Weights and Isotopic Compositions '
                      '(J. S. Coursey et al.); representative isotopic compositions, in percent',
        'vdw': 'CRC Handbook of Chemistry and Physics, 95th ed. (2014), via mendeleev 0.14 (Angstrom)',
        'color': 'Jmol element colors, via mendeleev 0.14; pink for Ds-Og',
        'estimated': 'true where AME2020 gives an estimated (#) mass',
        'built_by': 'tools/element-data/build.py',
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({'meta': meta, 'elements': elements}, indent=1) + '\n')
    print(f'{len(elements)} elements, {sum(len(e["isotopes"]) for e in elements.values())} isotopes -> {OUT}')


if __name__ == '__main__':
    main()
