"""Atom selection for the command line and for notebooks.

Grammar (spaces around items are ignored)::

    selection := item (',' item)*
    item      := endpoint | endpoint '-' endpoint     inclusive, ascending range
    endpoint  := INT | LABEL                          LABEL := SYMBOL INT, e.g. C5
    iso_spec  := iso_item (',' iso_item)*
    iso_item  := item '-' MASS                        split at the last '-'

Every atom number, bare or inside a label, counts from 0 or, with
`one_based`, from 1. A label asserts the element of every atom it names. The
resolvers return 0-based indices, which are the indices of the output keys.
"""
import re

from .elements import elements


class SelectionError(ValueError):
    """A selection that cannot be resolved. `item` is the offending text."""

    def __init__(self, message, item=None):
        super().__init__(message)
        self.item = item


def normalize_symbol(text):
    """'cl' -> 'Cl'. Raises SelectionError for anything that is not an element
    symbol (D and T included: selections use the element symbol)."""
    t = text.strip()
    sym = t[:1].upper() + t[1:].lower()
    if sym in ('D', 'T'):
        raise SelectionError(f'{text!r}: use H (selection uses element symbols, as the output keys do)', text)
    if sym not in elements:
        raise SelectionError(f'{text!r} is not an element symbol', text)
    return sym


def _base_note(one_based):
    return ('atoms are numbered from 1 because of --one-based' if one_based
            else 'atoms are numbered from 0; add --one-based for 1-based numbers')


def _endpoint(text, item):
    """(element symbol or None, atom number in the active base)"""
    t = text.strip()
    if re.fullmatch(r'\d+', t):
        return None, int(t)
    m = re.fullmatch(r'([A-Za-z]+)(\d+)', t)
    if m is None:
        raise SelectionError(f'{item!r}: cannot read {text!r} as an atom number (4) or label (C4)', item)
    try:
        sym = normalize_symbol(m.group(1))
    except SelectionError as e:
        raise SelectionError(f'{item!r}: {e}', item) from None
    return sym, int(m.group(2))


def _index(number, symbols, one_based, item):
    base = 1 if one_based else 0
    idx = number - base
    n = len(symbols)
    if not 0 <= idx < n:
        raise SelectionError(f'{item!r}: atom {number} is out of range; valid atoms are '
                             f'{base}-{n - 1 + base} ({n} atoms, {_base_note(one_based)})', item)
    return idx


def resolve_item(text, symbols, one_based=False):
    """One item (an atom or an inclusive range) -> list of 0-based indices."""
    item = text.strip()
    if not item:
        raise SelectionError('empty atom selection', text)
    parts = item.split('-')
    if len(parts) > 2:
        raise SelectionError(f'{item!r}: a range has two endpoints, as in 3-6 or H3-H6', item)
    ends = [_endpoint(p, item) for p in parts]
    if len(ends) == 2:
        (s0, n0), (s1, n1) = ends
        if (s0 is None) != (s1 is None):
            raise SelectionError(f'{item!r}: a range takes two numbers or two labels, not a mix; '
                                 'use numbers for ranges across elements', item)
        if s0 != s1:
            raise SelectionError(f'{item!r}: the endpoints of a label range must be the same element', item)
        if n1 < n0:
            raise SelectionError(f'{item!r}: a range must ascend', item)
        sym, numbers = s0, range(n0, n1 + 1)
    else:
        sym, numbers = ends[0][0], [ends[0][1]]
    out = []
    for number in numbers:
        idx = _index(number, symbols, one_based, item)
        if sym is not None and symbols[idx] != sym:
            raise SelectionError(f'{item!r}: atom {number} is {symbols[idx]}, not {sym} '
                                 f'({_base_note(one_based)})', item)
        out.append(idx)
    return out


def resolve_atoms(spec, symbols, one_based=False):
    """'C1,H4-H6' -> [1, 4, 5, 6]. Duplicates are an error."""
    out = []
    for text in spec.split(','):
        out.extend(resolve_item(text, symbols, one_based))
    if len(set(out)) != len(out):
        dup = sorted({i for i in out if out.count(i) > 1})
        raise SelectionError(f'{spec!r}: atom{"s" if len(dup) > 1 else ""} '
                             f'{", ".join(f"{symbols[i]}{i}" for i in dup)} (0-based) listed more than once', spec)
    return out


def resolve_isotopes(spec, symbols, one_based=False):
    """'H12-2,13-15-13' -> [(12, 2), (13, 13), (14, 13), (15, 13)]. A range
    gives one entry per atom, in order; the mass number must exist for the
    element of every atom."""
    out = []
    for text in spec.split(','):
        item = text.strip()
        atoms, sep, mass = item.rpartition('-')
        if not sep or not atoms.strip():
            raise SelectionError(f'{item!r}: expected atoms-massnumber, as in 4-2 or H4-2', item)
        if not re.fullmatch(r'\s*\d+\s*', mass):
            raise SelectionError(f'{item!r}: {mass.strip()!r} is not a mass number', item)
        mn = int(mass)
        for idx in resolve_item(atoms, symbols, one_based):
            valid = elements[symbols[idx]]['isotopes']
            if mn not in valid:
                raise SelectionError(f'{item!r}: {symbols[idx]} has no isotope with mass number {mn} '
                                     f'(valid: {", ".join(str(k) for k in sorted(valid))})', item)
            out.append((idx, mn))
    return out


def resolve_isotope_sets(spec, symbols, one_based=False):
    """'1-13;3-13,2-18' -> [{1: 13}, {3: 13, 2: 18}]: ';' separates isotopologues
    (the last entry wins for a repeated atom)."""
    return [dict(resolve_isotopes(s, symbols, one_based)) for s in spec.split(';')]


def uses_labels(spec):
    """True if the selection or isotope spec contains an element label."""
    return any(c.isalpha() for c in spec)


def atom_label(symbols, idx):
    """The output-key label of an atom: 'H5' for atom 5 (0-based)."""
    return f'{symbols[idx]}{idx}'
