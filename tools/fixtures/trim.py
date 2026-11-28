#!/usr/bin/env python
"""Trim a quantum-chemistry output to an anonymous fixture.

Usage: trim.py SRC DST --format orca [--blocks I,J,...]

The output holds only allowlisted lines, so nothing else of the source (paths,
host names, user names, job settings) survives:
- the ORCA banner line and `Program Version`;
- the geometry blocks with their cycle, scan-step and convergence marker lines:
  each `CARTESIAN COORDINATES (ANGSTROEM)` table and the `(A.U.)` table that
  follows it;
- `OPTIMIZATION RUN DONE`, the printed `Rotational constants in MHz` lines and
  `ORCA TERMINATED NORMALLY`.

`--blocks` keeps only the geometry blocks at the given Python-style indices
(negative counts from the end); the default keeps every block. The script then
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


def check_clean(lines):
    text = '\n'.join(lines)
    bad = [w for w in FORBIDDEN + (getpass.getuser(), socket.gethostname()) if w and w in text]
    if re.search(r'(^|[\s=(])/[A-Za-z0-9_.-]+/', text):
        bad.append('a rooted path')
    if bad:
        raise SystemExit(f'trimmed output still contains: {", ".join(bad)}')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('src')
    p.add_argument('dst')
    p.add_argument('--format', required=True, choices=['orca'])
    p.add_argument('--blocks', help='comma-separated geometry block indices to keep')
    args = p.parse_args(argv)
    blocks = None if args.blocks is None else [int(b) for b in args.blocks.split(',')]
    with open(args.src, errors='replace') as f:
        lines = f.read().splitlines()
    out = trim_orca(lines, blocks)
    check_clean(out)
    with open(args.dst, 'w') as f:
        f.write('\n'.join(out) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
