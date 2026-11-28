"""Isotopologue lists for the batch modes (-a, -m, -e, -c, -t).

Each function returns a list of {atom index: mass number} dicts, one per
isotopologue, not including the parent.
"""
import itertools

import numpy as np

from .elements import Atom


def parse_subs(spec):
    """'0-13,2-34' -> [(0, 13), (2, 34)]"""
    return [tuple(int(x) for x in l.split('-')) for l in spec.split(',')]


def parse_isotopes(spec):
    """'0-13,2-34' -> {0: 13, 2: 34} (last entry wins for a repeated atom)"""
    return dict(parse_subs(spec))


def auto_single_subs(atoms,spec):
    """Second most abundant isotope of every atom whose element is listed in spec."""
    isotopes = []
    for i,a in enumerate(atoms):
        if a.symbol in [s.strip() for s in spec.split(',')]:
            k = a.element_dict['isotopes'].keys()
            abundances = [ x['abundance'] for x in a.element_dict['isotopes'].values() if x['abundance'] is not None ]
            mns = [ key for key in k if a.element_dict['isotopes'][key]['abundance'] is not None ]
            if len(abundances) < 2:
                raise Exception(f'{a.symbol} has fewer than 2 naturally occurring isotopes. Try --manual-subs instead.')
            iso_mn = mns[np.argsort(np.asarray(abundances))[-2]]
            isotopes.append({ i : iso_mn})
    return isotopes


def manual_single_subs(spec):
    return [{i : mn} for i,mn in parse_subs(spec)]


def explicit_subs(spec):
    return [parse_isotopes(s) for s in spec.split(';')]


def combo_subs(spec):
    """Every combination with at most one substitution per atom, ordered by
    number of substitutions."""
    isotopes = []
    per_atom = {}
    for l in spec.split(','):
        idx,mn = (int(x) for x in l.split('-'))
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


def batch_isotopes(atoms,autosubs=None,manualsubs=None,explicitsubs=None,combosubs=None,thresholdsubs=None):
    if autosubs is not None:
        return auto_single_subs(atoms,autosubs)
    if manualsubs is not None:
        return manual_single_subs(manualsubs)
    if explicitsubs is not None:
        return explicit_subs(explicitsubs)
    if combosubs is not None:
        return combo_subs(combosubs)
    if thresholdsubs is not None:
        return threshold_subs(atoms,thresholdsubs)
    return []
