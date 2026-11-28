"""Isotope masses and abundances, van der Waals radii and Jmol colors.

The data live in data/elements.json, built by tools/element-data/build.py:
masses from AME2020, natural abundances (percent) from NIST SRD 144, vdW
radii from the CRC Handbook (95th ed.) and Jmol colors. See
tools/element-data/README.md for the sources.
"""
import json
from importlib import resources


def _load():
    raw = json.loads(resources.files(__package__).joinpath('data/elements.json').read_text())
    out = {}
    for sym,e in raw['elements'].items():
        e = dict(e)
        e['isotopes'] = {int(a) : v for a,v in e['isotopes'].items()}
        out[sym] = e
    return out, raw['meta']


elements, sources = _load()


class Atom:
    def __init__(self,symbol,mass_number = None):
        self.symbol = symbol
        self.special_isotope = mass_number is not None
        self.element_dict = elements[symbol]
        if self.special_isotope:
            self.mass_number = mass_number
            self.label = f'$^{{{self.mass_number}}}${self.symbol}'
        else:
            self.mass_number = self.element_dict['default']
            self.label = self.symbol
        if self.mass_number is None:
            raise Exception(f'{self.symbol} does not have a most abundant isotope. The mass number must be specified explicitly.')
        try:
            self.mass = self.element_dict['isotopes'][self.mass_number]['mass']
            self.abundance = self.element_dict['isotopes'][self.mass_number]['abundance']
        except KeyError:
            print(f'\nERROR: {self.label} is not a valid isotope.\n')
            raise
        if self.abundance is None:
            self.abundance = 0.0
        else:
            self.abundance/=100.0
        self.color = self.element_dict['color']
        self.vdw = self.element_dict['vdw']
