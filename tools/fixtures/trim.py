#!/usr/bin/env python
"""Trim a quantum-chemistry output to an anonymous fixture.

Usage: trim.py SRC DST --format {orca,cfour,molden,gaussian,fchk} [--blocks I,J,...]

The output holds only allowlisted lines, so nothing else of the source (paths,
host names, user names, job settings) survives:
- the ORCA banner line and `Program Version`;
- the geometry blocks with their cycle, scan-step and convergence marker lines:
  each `CARTESIAN COORDINATES (ANGSTROEM)` table and the `(A.U.)` table that
  follows it;
- `OPTIMIZATION RUN DONE`, the printed `Rotational constants in MHz` lines and
  `ORCA TERMINATED NORMALLY`.

For `--format cfour` the output holds:
- the banner line and the `Job Title :` line;
- the first `Line Symbol AtNr At. Mass` table;
- each geometry table (the `Z-matrix Atomic Coordinates (in bohr)` header, of
  CFOUR 1.x and 2.x; not the table under `@SYMMETRY-I, Reference coordinates`)
  with its dashed rules and the `Coordinates used in calculation (QCOMP)` title
  above it in CFOUR 2.x, and the nearest preceding `Rotational constants (in MHz):` line
  and the line after it;
- the `Summary of Optimization Cycle`, `Convergence criterion satisfied`,
  `@GEOPT-F`, `Job has terminated with error flag`, `The final electronic
  energy is`, `List of displaced geometries` and `Summary of displaced
  coordinates` lines.

For `--format gaussian` the output holds:
- ` Entering Gaussian System` (the source line may carry a Link 0 path) and the
  copyright line ` Gaussian, Inc.  All Rights Reserved.`;
- the route line `#...` with its continuation lines;
- each orientation table (Input, Standard, Z-Matrix) of the kept steps, from
  its header through the third dashed rule;
- the isotope rows (`Atom`, `IAtWgt=`, `AtmWgt=`, `NucSpn=`, `AtZEff=`,
  `NQMom=`, `NMagM=`, `AtZNuc=` and the blank lines between chunks) of every
  run that holds an `IAtWgt=` row;
- the `Optimization completed.`, `Optimization stopped.`, `Number of steps
  exceeded`, `Normal termination of Gaussian` and `Error termination` lines;
- the `Step number`, `Rotational constants (GHZ)` and `-- Stationary point
  found.` lines inside the kept steps (a step runs to the start of the next
  one), so a marker of a dropped step cannot become the converged frame.

`--blocks` indexes the steps, an Input or Z-Matrix table together with the
Standard table that follows it.

For `--format fchk` the output holds a constant title line, the job-type line
(line 2) and the sections `Number of atoms`, `Charge`, `Multiplicity`, `Atomic
numbers`, `Nuclear charges`, `Current cartesian coordinates`, `Integer atomic
weights` and `Real atomic weights` with their values; `--blocks` is not
accepted.

For `--format molden` the output holds every `[Section]` header line and the
rows of `[Title]`, `[Atoms]`, `[FR-COORD]` and `[Pseudo]` only; `--blocks` is
not accepted.

`--blocks` keeps only the geometry blocks (CFOUR: geometry tables) at the given
Python-style indices (negative counts from the end); the default keeps every
block. The script then
asserts that no rooted path, `@`, host name or user name is left.
"""
import argparse
import getpass
import re
import socket
import sys

ANG = 'CARTESIAN COORDINATES (ANGSTROEM)'
AU = 'CARTESIAN COORDINATES (A.U.)'
MARKERS = ('GEOMETRY OPTIMIZATION CYCLE', 'RELAXED SURFACE SCAN STEP',
           'FINAL ENERGY EVALUATION AT THE STATIONARY POINT')
KEEP_LINES = ('*** OPTIMIZATION RUN DONE ***', '****ORCA TERMINATED NORMALLY****')
FORBIDDEN = ('@', 'Host', 'GINC', 'Working dir')


def _table_end(lines, i):
    """End index (exclusive) of the table whose header line is lines[i]."""
    j = i + 1
    while j < len(lines) and lines[j].strip():
        j += 1
    return j


def trim_orca(lines, blocks=None):
    head = [i for i, ln in enumerate(lines) if ln.strip() == ANG]
    au = [i for i, ln in enumerate(lines) if ln.strip() == AU]
    pairs = []
    for k, a in enumerate(head):
        stop = head[k + 1] if k + 1 < len(head) else len(lines)
        follow = [x for x in au if a < x < stop]
        if not follow:
            raise SystemExit(f'ANGSTROEM block at line {a + 1} has no A.U. block')
        pairs.append((a, follow[0]))
    n = len(pairs)
    keep = set(range(n)) if blocks is None else {range(n)[b] for b in blocks}
    out = []
    for i, ln in enumerate(lines):
        if '* O   R   C   A *' in ln:
            out.extend(lines[i - 1:i + 2])
        elif ln.strip().startswith('Program Version'):
            out.append(ln)
    prev_end = 0
    for k, (a, u) in enumerate(pairs):
        if k in keep:
            out.extend(ln for ln in lines[prev_end:a] if any(m in ln for m in MARKERS))
            # Each table spans its dashed rule above the header through the last row.
            out.extend(lines[a - 1:_table_end(lines, a)] + [''])
            out.extend(lines[u - 1:_table_end(lines, u)] + [''])
        prev_end = u
    for ln in lines:
        s = ln.strip()
        if s in KEEP_LINES or s.startswith('Rotational constants in MHz'):
            out.append(ln)
    return out


CFOUR_QCOMP = 'Coordinates used in calculation (QCOMP)'
CFOUR_BOHR_HEADER = ['Z-matrix', 'Atomic', 'Coordinates', '(in', 'bohr)']
CFOUR_REFERENCE = '@SYMMETRY-I, Reference coordinates'
CFOUR_BANNER = 'CFOUR Coupled-Cluster techniques for Computational Chemistry'
CFOUR_LINES = ('Summary of Optimization Cycle', 'Convergence criterion satisfied', '@GEOPT-F',
               'Job has terminated with error flag', 'The final electronic energy is',
               'List of displaced geometries', 'Summary of displaced coordinates')
CFOUR_MASS_ROW = re.compile(r'^\s*\d+\s+\S+\s+-?\d+\s+[\d.]+\s*$')


def _is_rule(line):
    s = line.strip()
    return bool(s) and set(s) == {'-'}


def _ruled_end(lines, i, rules=3):
    """End index (exclusive) of the table whose header is lines[i]: through its third dashed rule."""
    seen = 0
    for j in range(i + 1, len(lines)):
        if _is_rule(lines[j]):
            seen += 1
            if seen == rules:
                return j + 1
    return len(lines)


def trim_cfour(lines, blocks=None):
    heads = [i for i, ln in enumerate(lines)
             if ln.split() == CFOUR_BOHR_HEADER
             and not (i >= 2 and lines[i - 2].strip().startswith(CFOUR_REFERENCE))]
    n = len(heads)
    keep_blocks = set(range(n)) if blocks is None else {range(n)[b] for b in blocks}
    keep = set()
    mass_done = False
    for i, ln in enumerate(lines):
        s = ln.strip()
        if CFOUR_BANNER in ln or s.startswith('Job Title :') or s.startswith(CFOUR_LINES):
            keep.add(i)
        elif s.split() == ['Line', 'Symbol', 'AtNr', 'At.', 'Mass'] and not mass_done:
            mass_done = True
            keep.add(i)
            j = i + 1
            while j < len(lines) and CFOUR_MASS_ROW.match(lines[j]):
                keep.add(j)
                j += 1
    for k, a in enumerate(heads):
        if k not in keep_blocks:
            continue
        # The table is a `Z-matrix Atomic Coordinates (in bohr)` header with its column
        # heading and rules, under a QCOMP title in CFOUR 2.x.
        top = a - 3 if a >= 3 and lines[a - 2].strip() == CFOUR_QCOMP else a - 1
        keep.update(range(top, _ruled_end(lines, a, rules=2)))
        prev = [j for j in range(a) if lines[j].strip().startswith('Rotational constants (in MHz)')]
        if prev:
            keep.update((prev[-1], prev[-1] + 1))
    return [lines[i].rstrip() for i in sorted(keep)]


GAUSS_ORIENT = re.compile(r'^\s*(Input|Standard|Z-Matrix) orientation:\s*$')
GAUSS_LINES = ('Optimization completed', 'Optimization stopped', 'Number of steps exceeded', 'Normal termination of Gaussian',
               'Error termination')
GAUSS_ISOTOPE_ROWS = ('Atom', 'IAtWgt=', 'AtmWgt=', 'NucSpn=', 'AtZEff=', 'NQMom=', 'NMagM=',
                      'AtZNuc=')


def _isotope_row_indices(lines):
    """Indices of the isotope rows: each maximal run of isotope-row lines (blank lines
    inside a run kept) that contains an `IAtWgt=` row. A long molecule's rows come in
    chunks of atoms, so the run keeps its chunk structure."""
    keep, run, blanks = set(), [], []
    for i, ln in enumerate(lines + ['end']):
        first = ln.split(None, 1)[0] if ln.strip() else None
        if first in GAUSS_ISOTOPE_ROWS:
            run += blanks + [i]
            blanks = []
        elif first is None and run:
            blanks.append(i)
        else:
            if any(lines[j].strip().startswith('IAtWgt=') for j in run):
                keep.update(run)
            run, blanks = [], []
    return keep


def trim_gaussian(lines, blocks=None):
    heads = [(i, GAUSS_ORIENT.match(ln).group(1)) for i, ln in enumerate(lines)
             if GAUSS_ORIENT.match(ln)]
    steps = []
    for i, kind in heads:
        if kind != 'Standard' or not steps or steps[-1][1] == 'Standard':
            steps.append([[i], kind])
        else:
            steps[-1][0].append(i)
            steps[-1][1] = 'Standard'
    n = len(steps)
    keep_steps = set(range(n)) if blocks is None else {range(n)[b] for b in blocks}
    keep, windows = set(), []
    for k, (tables, _) in enumerate(steps):
        if k in keep_steps:
            for a in tables:
                keep.update(range(a, _ruled_end(lines, a)))
            end = steps[k + 1][0][0] if k + 1 < n else len(lines)
            windows.append((tables[0], end))
    keep.update(_isotope_row_indices(lines))
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith('#'):
            keep.add(i)
            while i + 1 < len(lines) and not _is_rule(lines[i + 1]):
                i += 1
                keep.add(i)
        elif s.startswith(GAUSS_LINES + ('Entering Gaussian System',)) or \
                'Gaussian, Inc.  All Rights Reserved' in lines[i]:
            keep.add(i)
        elif s.startswith(('Rotational constants (GHZ)', 'Step number',
                           '-- Stationary point found')) and any(a <= i < b for a, b in windows):
            keep.add(i)
        i += 1
    out = []
    for i in sorted(keep):
        s = lines[i].strip()
        out.append(' Entering Gaussian System' if s.startswith('Entering Gaussian System')
                   else lines[i].rstrip())
    return out


FCHK_SECTIONS = ('Number of atoms', 'Charge', 'Multiplicity', 'Atomic numbers', 'Nuclear charges',
                 'Current cartesian coordinates', 'Integer atomic weights', 'Real atomic weights')


def trim_fchk(lines, blocks=None):
    if blocks is not None:
        raise SystemExit('--blocks does not apply to fchk')
    out, on = ['Title Card Required'], False
    out += [ln.rstrip() for ln in lines[1:2]]
    for ln in lines[2:]:
        if ln[:1].isalpha():
            on = ln[:40].strip() in FCHK_SECTIONS
        if on:
            out.append(ln.rstrip())
    return out


MOLDEN_ROWS = ('[TITLE]', '[ATOMS]', '[FR-COORD]', '[PSEUDO]')


def trim_molden(lines, blocks=None):
    if blocks is not None:
        raise SystemExit('--blocks does not apply to molden')
    out, on = [], False
    for ln in lines:
        s = ln.strip()
        if s.startswith('[') and ']' in s:
            on = s[:s.index(']') + 1].upper() in MOLDEN_ROWS
            out.append(ln.rstrip())
        elif on and s:
            out.append(ln.rstrip())
    return out


def check_clean(lines):
    text = '\n'.join(lines)
    bad = [w for w in FORBIDDEN + (getpass.getuser(), socket.gethostname()) if w and w in text]
    if re.search(r'(^|[\s=(])/[A-Za-z0-9_.-]+/', text):
        bad.append('a rooted path')
    if bad:
        raise SystemExit(f'trimmed output still contains: {", ".join(bad)}')


FORMATS = {'orca': trim_orca, 'cfour': trim_cfour, 'molden': trim_molden,
           'gaussian': trim_gaussian, 'fchk': trim_fchk}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('src')
    p.add_argument('dst')
    p.add_argument('--format', required=True, choices=sorted(FORMATS))
    p.add_argument('--blocks', help='comma-separated geometry block indices to keep')
    args = p.parse_args(argv)
    blocks = None if args.blocks is None else [int(b) for b in args.blocks.split(',')]
    with open(args.src, errors='replace') as f:
        lines = f.read().splitlines()
    out = FORMATS[args.format](lines, blocks)
    check_clean(out)
    with open(args.dst, 'w') as f:
        f.write('\n'.join(out) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
