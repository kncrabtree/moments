"""Isotopologue lists for the batch modes (-a, -m, -e, -c, -t).

Each function returns a list of {atom index: mass number} dicts, one per
isotopologue, not including the parent. Atom indices are 0-based; the modes
that take atom lists receive them already resolved (see selection.py).
"""
import itertools

import numpy as np

from .elements import Atom
from .selection import normalize_symbol, resolve_isotope_sets, resolve_isotopes


def auto_single_subs(atoms,spec):
    """Second most abundant isotope of every atom whose element is listed in
    spec (comma-separated symbols, any case)."""
    listed = [normalize_symbol(s) for s in spec.split(',')]
    isotopes = []
    for i,a in enumerate(atoms):
        if a.symbol in listed:
            k = a.element_dict['isotopes'].keys()
            abundances = [ x['abundance'] for x in a.element_dict['isotopes'].values() if x['abundance'] is not None ]
            mns = [ key for key in k if a.element_dict['isotopes'][key]['abundance'] is not None ]
            if len(abundances) < 2:
                raise ValueError(f'{a.symbol} has fewer than 2 naturally occurring isotopes. Try --manual-subs instead.')
            iso_mn = mns[np.argsort(np.asarray(abundances))[-2]]
            isotopes.append({ i : iso_mn})
    return isotopes


def manual_single_subs(subs):
    """subs: [(index, mass number)] -> one isotopologue per entry."""
    return [{i : mn} for i,mn in subs]


def explicit_subs(sets):
    """sets: [{index: mass number}], used as given."""
    return [dict(d) for d in sets]


def combo_subs(subs):
    """Every combination with at most one substitution per atom, ordered by
    number of substitutions. subs: [(index, mass number)]."""
    isotopes = []
    per_atom = {}
    for idx,mn in subs:
        if mn not in per_atom.setdefault(idx,[]):
            per_atom[idx].append(mn)
    for nsub in range(1,len(per_atom)+1):
        for idxs in itertools.combinations(per_atom,nsub):
            for mns in itertools.product(*(per_atom[x] for x in idxs)):
                isotopes.append(dict(zip(idxs,mns)))
    return isotopes


def threshold_subs(atoms,spec):
    """Every isotopologue with whole-molecule natural abundance above spec."""
    isotopes = []
    for i,a in enumerate(atoms):
        k = a.element_dict['isotopes'].keys()
        abundances = [ x['abundance']/100 for x in a.element_dict['isotopes'].values() if x['abundance'] is not None and x['abundance'] > spec*100 ]
        mns = np.asarray([ key for key in k if a.element_dict['isotopes'][key]['abundance'] is not None
                          and a.element_dict['isotopes'][key]['abundance'] > spec*100 ])
        if len(mns) < 2:
            continue

        mns = mns[np.argsort(np.asarray(abundances))][::-1][1:]
        for iso_mn in mns:
            for d in isotopes:
                if i not in d.keys():
                    new_d = d.copy()
                    new_d[i] = iso_mn
                    if np.prod(np.asarray([Atom(a.symbol,new_d[x]).abundance if x in new_d else Atom(a.symbol).abundance for x,a in enumerate(atoms)])) > spec:
                        isotopes.append(new_d)
            if np.prod(np.asarray([Atom(a.symbol,iso_mn).abundance if x==i else Atom(a.symbol).abundance for x,a in enumerate(atoms)])) > spec:
                isotopes.append({ i : iso_mn})
    return isotopes


def batch_isotopes(atoms,autosubs=None,manualsubs=None,explicitsubs=None,combosubs=None,thresholdsubs=None,one_based=False):
    """The isotopologue list of the one mode given, from the command-line
    spec strings. Atom selections (labels, ranges) are resolved against the
    symbols of atoms; raises SelectionError for a bad one."""
    symbols = [a.symbol for a in atoms]
    if autosubs is not None:
        return auto_single_subs(atoms,autosubs)
    if manualsubs is not None:
        return manual_single_subs(resolve_isotopes(manualsubs,symbols,one_based))
    if explicitsubs is not None:
        return explicit_subs(resolve_isotope_sets(explicitsubs,symbols,one_based))
    if combosubs is not None:
        return combo_subs(resolve_isotopes(combosubs,symbols,one_based))
    if thresholdsubs is not None:
        return threshold_subs(atoms,thresholdsubs)
    return []
