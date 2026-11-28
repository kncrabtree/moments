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


class IsotopeWarning(UserWarning):
    """A requested isotope that is in the mass table but not found in nature."""


def unabundant_isotopes(symbols, isotopes):
    """Warning texts for the entries of isotopes (atom index -> mass number)
    whose isotope has no natural abundance, in atom order."""
    out = []
    for idx, mn in sorted(isotopes.items()):
        sym = symbols[idx]
        if not elements[sym]['isotopes'][mn]['abundance']:
            out.append(f'{sym}-{mn} has no natural abundance (atom {sym}{idx}); '
                       'check the mass number')
    return out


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


MAX_Z = max(e['Z'] for e in elements.values())
_BY_Z = {e['Z']: sym for sym, e in elements.items()}
_BY_LOWER = {sym.lower(): sym for sym in elements}
_ISOTOPE_HYDROGEN = {'d': 2, 't': 3}
DUMMY_TOKENS = frozenset({'x', 'xx'})
GHOST_TOKENS = frozenset({'gh', 'gx', 'bq'})


def is_dummy_token(token):
    """True for the dummy-atom identifiers X and XX, in any case."""
    return token.lower() in DUMMY_TOKENS


def is_ghost_token(token):
    """True for the ghost-atom labels GH and GX (CFOUR) and Bq (Gaussian, ORCA), in any case."""
    return token.lower() in GHOST_TOKENS


def _is_digit(ch):
    return ch.isascii() and ch.isdigit()


def parse_atom_token(token):
    """Split an xyz atom identifier into (element symbol, mass number or None).

    Accepted: an element symbol in any capitalization, an atomic number
    (1-118), D and T, and a leading mass number (13C, 2H). A trailing number
    (C13, C1) is rejected because programs label atoms with it by index, so it
    cannot be told apart from an isotope. Dummy and ghost labels are not
    handled here (see is_dummy_token, is_ghost_token). Raises ValueError on
    any other token.
    """
    low = token.lower()
    if low in _ISOTOPE_HYDROGEN:
        return 'H', _ISOTOPE_HYDROGEN[low]
    if low in _BY_LOWER:
        return _BY_LOWER[low], None
    if token and all(_is_digit(ch) for ch in token):
        z = int(token)
        if z not in _BY_Z:
            raise ValueError(f"atomic number {z} in {token!r} is outside 1-{MAX_Z}")
        return _BY_Z[z], None
    i = 0
    while i < len(token) and _is_digit(token[i]):
        i += 1
    lead, rest = token[:i], token[i:]
    if lead and rest.lower() in _BY_LOWER:
        sym = _BY_LOWER[rest.lower()]
        a = int(lead)
        valid = sorted(elements[sym]['isotopes'])
        if a not in valid:
            raise ValueError(f"{token!r}: {sym} has no isotope with mass number {a}; "
                             f"valid mass numbers are {valid[0]}-{valid[-1]}")
        return sym, a
    j = len(token)
    while j > 0 and _is_digit(token[j-1]):
        j -= 1
    head, tail = token[:j], token[j:]
    if tail and head.lower() in _BY_LOWER:
        raise ValueError(f"{token!r} is ambiguous (isotope or atom number?). "
                         f"Write {tail}{_BY_LOWER[head.lower()]}, or give the mass number in column 5")
    raise ValueError(f"unknown atom identifier {token!r}")
