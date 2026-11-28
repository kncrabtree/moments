"""Readers for molecular geometries."""
from pathlib import Path

import numpy as np

from .elements import Atom


def readjmol(f,isotopes = None):
    with open(f,'r') as jmol:
        lines = jmol.readlines()
        name = lines[1].strip()
        if name == '':
            name = str(Path(f).with_suffix(''))
        a = lines[2:]
        a = [x for x in a if 'x' != x.split()[0] and 'X' != x.split()[0]]
        syms = np.asarray([x.split()[0] for x in a])
        coords = np.asarray([x.split()[1:4] for x in a],dtype=np.float64)
        mass_numbers = np.asarray([int(x.split()[-1]) if (len(x.split()) == 5) else None for x in a])
        if isotopes is not None:
            for idx,mn in isotopes.items():
                mass_numbers[idx]=mn
        atoms = np.asarray([Atom(sym,mn) for sym,mn in zip(syms,mass_numbers)])
        masses = np.asarray([x.mass for x in atoms])
    return name,atoms,masses,coords
