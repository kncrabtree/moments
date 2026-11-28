"""Printed reports and tables."""
import platform
from importlib import metadata

import numpy as np

from . import __version__
from .tidy import isotopologue_label

#MHz per cm-1
CM1 = 29979.2458

#the XIAM table prints three representations side by side
XIAM_ROWS = [('Ir','IIr','IIIr'),('Il','IIl','IIIl')]


#the Zenodo record that always resolves to the latest release
CITATION = 'https://zenodo.org/badge/latestdoi/674807150'
AUTHOR = 'Kyle N. Crabtree'


def _author():
    """The package author from the installed metadata (AUTHOR in a source tree)."""
    try:
        return metadata.metadata('rotmoments')['Author'] or AUTHOR
    except (metadata.PackageNotFoundError, KeyError):
        return AUTHOR


def print_header(input_file, input_format, frame, nframes, units, name, isotopologue=None, abundance=None,
                 isotopologues=None, command=None, one_based=False):
    """Print the program, author, citation and environment lines, the command as
    invoked (if given) and the input summary. frame is the 0-based frame index
    (shown from 1 with one_based). The isotopologue label and abundance belong
    to a single calculation; a batch gives isotopologues, their number."""
    print(f'rotmoments {__version__}')
    print(f'Author:  {_author()}')
    print(f'Cite:    {CITATION}')
    print(f'Python {platform.python_version()}, numpy {np.__version__}')
    if command is not None:
        print(f'Command: {command}')
    parts = [f'{input_file} ({input_format or "unknown format"})']
    if frame is not None:
        text = f'frame {frame + 1 if one_based else frame}'
        if nframes is not None:
            text += f' of {nframes}'
        parts.append(text + ('' if one_based else ' (numbered from 0)'))
    parts += [f'{units} coordinates', f'molecule {name}']
    if isotopologue is not None:
        parts.append(f'isotopologue {isotopologue}')
    if abundance is not None:
        parts.append(f'natural abundance {abundance:.6g}')
    if isotopologues is not None:
        parts.append(f'{isotopologues} isotopologues')
    print('Input:   ' + '; '.join(parts))
    print('')


def print_result(result, command=None, one_based=False):
    """Print the report for one Result (see results.compute). command is the
    command line shown in the header (None omits it); one_based numbers the
    input frame from 1."""
    print_header(result.input_file, result.input_format, result.input_frame, result.input_nframes,
                 result.input_units, result.name, isotopologue_label(result.atoms), result.abundance,
                 command=command, one_based=one_based)
    a = result.atoms
    rc = result.rotational_constants
    paa,pbb,pcc = result.second_moments
    distance_matrix = result.distance_matrix

    print('Initial coordinates')
    print(f'Atom   Mass        X (A)         Y (A)         Z (A)')
    for aa,cc in zip(a,result.coords):
        print(f'{aa.symbol:<4} {aa.mass: >10.6f} {cc[0]: 13.8f} {cc[1]: 13.8f} {cc[2]: 13.8f}')
    #note that pas_coords is in order (a,b,c)
    print('\nPrincipal Axis Coordinates')
    print(f'Atom   Mass        a (A)         b (A)         c (A)')
    for aa,cc in zip(a,result.pas_coords):
        print(f'{aa.symbol:<4} {aa.mass: >10.6f} {cc[0]: 13.8f} {cc[1]: 13.8f} {cc[2]: 13.8f}')

    print('\nInteratomic Distance Matrix (A)')
    for a1 in range(len(a)//10 + 1):
        print("")
        cols = a[10*a1:10*a1+10]
        colstr = "      "
        for i,x in enumerate(cols):
            colstr += f'{x.symbol+str(10*a1+i): ^7}'
        print(colstr)
        for i,(x,row) in enumerate(zip(a,distance_matrix)):
            rowstr = f"{x.symbol+str(i): <5}"
            for d in row[10*a1:10*a1+10]:
                rowstr += f' {d:6.3f}'
            print(rowstr)

    print('\nPrincipal Axis Rotational Constants')
    print(f'A      {rc[0]: >12.4f} MHz')
    print(f'B      {rc[1]: >12.4f} MHz')
    print(f'C      {rc[2]: >12.4f} MHz')
    print(f'------------------------')
    print(f'A      {rc[0]/CM1: >12.9f} cm-1')
    print(f'B      {rc[1]/CM1: >12.9f} cm-1')
    print(f'C      {rc[2]/CM1: >12.9f} cm-1')

    print('\nSecond moments and Inertial Defect')
    print(f'Paa    {paa: >15.9f} amu A^2')
    print(f'Pbb    {pbb: >15.9f} amu A^2')
    print(f'Pcc    {pcc: >15.9f} amu A^2')
    print(f'Delta  {result.inertial_defect: >15.9f} amu A^2')

    print(f'\nNatural Abundance: {result.abundance: 13.6g}')

    rotors = result.rotors
    for n,rot in enumerate(rotors):
        _print_rotor(result,rot,n+1 if len(rotors) > 1 else None)
    if result.coupling is not None:
        _print_coupling(result)


def _matrix_rows(label,m,fmt):
    print(f'  {label}')
    for row in m:
        print('    '+' '.join(f'{x+0.0: {fmt}}' for x in row))


def _print_coupling(result):
    c = result.coupling
    print(f'\nTorsional coupling ({len(result.rotors)} tops; F with the other tops frozen is in each rotor block)')
    _matrix_rows('I_alpha matrix (amu A^2)',c.i_alpha,'14.6f')
    _matrix_rows('I_red matrix (amu A^2)',c.i_red,'14.6f')
    _matrix_rows('F matrix (MHz)',c.F,'16.4f')
    _matrix_rows('F matrix (cm-1)',c.F/CM1,'16.9f')
    _matrix_rows('XIAM-model F matrix (MHz)',c.F_xiam_model,'16.4f')
    _matrix_rows('XIAM-model F matrix (cm-1)',c.F_xiam_model/CM1,'16.9f')
    print(f'  max deviation of the XIAM-model F {np.max(np.abs(c.F_xiam_model-c.F)): .4f} MHz')


def _print_rotor(result,rot,number=None):
    """Print one rotor's section. number is the 1-based rotor number when the
    Result has several rotors (the BJ, BK and B- rows are then printed only
    for rotor 1, being molecular), else None."""
    a = result.atoms
    atoms = [a[i].symbol+str(i) for i in rot.rotor_atoms]
    if number is None:
        print(f'\nRotor atoms: {atoms}')
    else:
        print(f'\nRotor {number}: atoms {atoms}  (frame atom {a[rot.frame_atom].symbol}{rot.frame_atom}, axis {rot.axis_definition})')

    F0,F = rot.F0,rot.F
    axis,rho = rot.axis,rot.rho
    print('\nRotor Rotational Constant')
    print(f'F0        {F0: >12.4f} MHz')
    print(f'------------------------')
    print(f'F0        {F0/CM1: >12.9f} cm-1')
    print(f'\nI_alpha = {rot.i_alpha:.6f}')
    print(f'\nRotor axis definition: {rot.axis_definition}')
    for k,v in rot.axis_angles.items():
        print(f'  angle to {k+" axis":<16} {v: 8.4f} deg')
    print('\nRotor Axis')
    print(f'lambda_a   {axis[0]: 10.7f}')
    print(f'lambda_b   {axis[1]: 10.7f}')
    print(f'lambda_c   {axis[2]: 10.7f}')

    print('\nrho Axis')
    print(f'rho_a      {rho[0]: 10.7f}')
    print(f'rho_b      {rho[1]: 10.7f}')
    print(f'rho_c      {rho[2]: 10.7f}')
    print(f'|rho|      {rot.rho_magnitude: 10.7f}')
    print(f'r          {rot.r: 10.7f}')
    print(f'angle to XIAM-model rho {rot.rho_model_angle: 10.4f} deg   (F XIAM model {rot.F_xiam_model: >12.4f} MHz)')

    print('\nPAM-RAM rotation matrix')
    for row in rot.ram_rotation:
        row_str = ""
        for col in row:
            row_str += f'{col: 12.9f} '
        print(row_str)

    print('\nRho Axis System Parameters (BELGI, RAM36)')
    print(f'rho       {rot.rho_magnitude: >12.9f}')
    print(f'F         {F: >12.4f} MHz')
    print(f'A_ram     {rot.A_ram: >12.4f} MHz')
    print(f'B_ram     {rot.B_ram: >12.4f} MHz')
    print(f'C_ram     {rot.C_ram: >12.4f} MHz')
    print(f'D_ab      {rot.D_ab: >12.4f} MHz')
    print(f'D_bc      {rot.D_bc: >12.4f} MHz')
    print(f'D_ac      {rot.D_ac: >12.4f} MHz')
    print(f'------------------------')
    print(f'F         {F/CM1: >12.9f} cm-1')
    print(f'A_ram     {rot.A_ram/CM1: >12.9f} cm-1')
    print(f'B_ram     {rot.B_ram/CM1: >12.9f} cm-1')
    print(f'C_ram     {rot.C_ram/CM1: >12.9f} cm-1')
    print(f'D_ab      {rot.D_ab/CM1: >12.9f} cm-1')
    print(f'D_bc      {rot.D_bc/CM1: >12.9f} cm-1')
    print(f'D_ac      {rot.D_ac/CM1: >12.9f} cm-1')

    print('\nCombined Axis System Parameters (XIAM)')
    print(f'F         {F/1000.: >12.7f} GHz')
    print(f'F0        {F0/1000.: >12.7f} GHz')
    print(f'------------------------')
    print(f'F         {F/CM1: >12.9f} cm-1')
    print(f'F0        {F0/CM1: >12.9f} cm-1')
    print(f'------------------------')

    for reps in XIAM_ROWS:
        print(f'        {reps[0]: ^14} {reps[1]: ^14} {reps[2]: ^14} unit')
        strs = ['BJ      ','BK      ','B-      ','delta   ','epsilon ','beta    ','gamma   ']
        strs += strs
        molecular = number in (None,1)
        for rep in reps:
            x = rot.xiam[rep]
            vals = [x.BJ,x.BK,x.B_minus,x.delta,x.epsilon,x.beta,x.gamma]
            for i,v in enumerate(vals):
                if i < 3:
                    strs[i] += f'{v/1000.: >14.7f} '
                    strs[len(vals)+i] += f'{v/CM1: >14.9f} '
                else:
                    strs[i] += f'{v: >14.7f} '
                    strs[len(vals)+i] += f'{v*180/np.pi: >14.5f} '
        for s in strs[0:3] if molecular else []:
            s +='GHz'
            print(s)
        for s in strs[3:7]:
            s +='rad'
            print(s)
        print('------------------------')
        for s in strs[7:10] if molecular else []:
            s +='cm-1'
            print(s)
        for s in strs[10:]:
            s +='deg'
            print(s)
        print('')


#number format of a batch-table value, by unit (default .6g)
BATCH_FORMATS = {'MHz': '.4f', 'amu': '.6f', 'A': '.6f', 'deg': '.5f'}


def print_batch_table(table):
    """Print a batch table (see tidy.batch_table; isotopologues in columns,
    five per block)."""
    labels = list(table.columns[1:])
    for n,l in enumerate(labels):
        print(f'{n+1}:  {l}')

    step = 5
    width = max(20,max(len(k) for k in table.index))
    for i in range(0,len(labels),step):
        cols = labels[i:i+step]
        print("")
        first_str = f'{"key": <{width}}'
        for j in range(len(cols)):
            s = f'Iso {i+j+1}'
            first_str += f'{s: >13} '
        first_str += 'unit'
        print(first_str)
        for key,row in table[cols+['unit']].iterrows():
            fmt = BATCH_FORMATS.get(row['unit'],'.6g')
            this_row = [f'{key: <{width}}']
            this_row += [f' {row[c]: >12{fmt}} ' for c in cols]
            this_row.append(row['unit'])
            print("".join(this_row))
