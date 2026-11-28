"""Printed reports and tables."""
import platform
from importlib import metadata

import numpy as np

from . import __version__
from .render import bond_matrix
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
                 isotopologues=None, command=None, one_based=False, notes=()):
    """Print the program, author, citation and environment lines, the command as
    invoked (if given) and the input summary. frame is the 0-based frame index;
    it is named, with the range of frame numbers, only for a file of several
    frames, counted from 1 with one_based. The isotopologue label and abundance belong
    to a single calculation; a batch gives isotopologues, their number."""
    print(f'rotmoments {__version__}')
    print(f'Author:  {_author()}')
    print(f'Cite:    {CITATION}')
    print(f'Python {platform.python_version()}, numpy {np.__version__}')
    if command is not None:
        print(f'Command: {command}')
    parts = [f'{input_file} ({input_format or "unknown format"})']
    if frame is not None and nframes is not None and nframes > 1:
        base = int(bool(one_based))
        parts.append(f'frame {frame + base} of {base}\u2013{nframes - 1 + base}')
    parts += [f'coordinates in {"A" if units == "angstrom" else units}', f'molecule {name}']
    if isotopologue is not None:
        parts.append(f'isotopologue {isotopologue}')
    if abundance is not None:
        parts.append(f'natural abundance {abundance:.6g}')
    if isotopologues is not None:
        parts.append(f'{isotopologues} isotopologues')
    print('Input:   ' + '; '.join(parts))
    for note in notes:
        print(note)
    print('')


#a matrix is printed in full for at most this many atoms (the bond list is always printed)
MAX_MATRIX_ATOMS = 15


def atom_name(atom, index):
    """Display label of an atom: 'C0', '13C1', 'D4' (the index is the 0-based atom number)."""
    sym = atom.symbol
    if atom.mass_number != atom.element_dict['default']:
        sym = 'DT'[atom.mass_number - 2] if sym == 'H' and atom.mass_number in (2, 3) else f'{atom.mass_number}{sym}'
    return f'{sym}{index}'


def print_result(result, command=None, one_based=False, distances=None, notes=()):
    """Print the report for one Result (see results.compute). command is the
    command line shown in the header (None omits it); one_based numbers the
    input frame from 1; notes are extra lines under the input summary. The bonded distances are always printed; the distance
    matrix is printed for at most MAX_MATRIX_ATOMS atoms, or whenever distances
    is true."""
    print_header(result.input_file, result.input_format, result.input_frame, result.input_nframes,
                 result.input_units, result.name, isotopologue_label(result.atoms), result.abundance,
                 command=command, one_based=one_based, notes=notes)
    _print_structure(result, distances)
    _print_rotational_constants(result)

    rotors = result.rotors
    for n,rot in enumerate(rotors):
        _print_rotor(result,rot,n+1 if len(rotors) > 1 else None)
    if result.coupling is not None:
        _print_coupling(result)


def _print_structure(result,distances):
    a = result.atoms
    names = [atom_name(x,i) for i,x in enumerate(a)]
    print('Atom labels count from 0, as in the output keys; D and T are 2H and 3H.')
    print('\nInput coordinates')
    print('Atom      Mass          X (A)         Y (A)         Z (A)')
    for nm,aa,cc in zip(names,a,result.coords):
        print(f'{nm:<7} {aa.mass: >10.6f} {cc[0]: 13.8f} {cc[1]: 13.8f} {cc[2]: 13.8f}')
    #note that pas_coords is in order (a,b,c)
    print('\nPrincipal axis coordinates')
    print('Atom      Mass          a (A)         b (A)         c (A)')
    for nm,aa,cc in zip(names,a,result.pas_coords):
        print(f'{nm:<7} {aa.mass: >10.6f} {cc[0]: 13.8f} {cc[1]: 13.8f} {cc[2]: 13.8f}')

    dm = result.distance_matrix
    bonds = bond_matrix(a,dm)
    pairs = [(i,j) for i,j in zip(*np.nonzero(np.triu(bonds,1)))]
    print('\nBonds (distance below the larger van der Waals radius; distances in A)')
    if not pairs:
        print('  none')
    for k in range(0,len(pairs),4):
        print('  '+'   '.join(f'{names[i]+"-"+names[j]: <10}{dm[i,j]:7.4f}' for i,j in pairs[k:k+4]))

    if distances or (distances is None and len(a) <= MAX_MATRIX_ATOMS):
        print('\nInteratomic distance matrix (A)')
        for a1 in range(len(a)//10 + 1):
            cols = names[10*a1:10*a1+10]
            if not cols:
                break
            if a1:
                print('')
            print('        '+''.join(f'{x: ^7}' for x in cols))
            for nm,row in zip(names,dm):
                print(f'{nm: <7}'+''.join(f' {d:6.3f}' for d in row[10*a1:10*a1+10]))
    else:
        print(f'\nThe distance matrix of {len(a)} atoms is not printed; add --distances for it.')


def _print_rotational_constants(result):
    rc = result.rotational_constants
    paa,pbb,pcc = result.second_moments
    print('\nPrincipal axis rotational constants, moments of inertia and second moments')
    print('            MHz           cm-1     I (amu A^2)     P (amu A^2)')
    for k,x,i,p in zip('ABC',rc,result.principal_moments,(paa,pbb,pcc)):
        print(f'{k}  {x: >14.4f} {x/CM1: >14.9f} {i: >15.9f} {p: >15.9f}')
    print('P: the second moments P_aa, P_bb, P_cc = (I_b + I_c - I_a)/2, (I_c + I_a - I_b)/2, (I_a + I_b - I_c)/2')
    print(f'Delta  {result.inertial_defect: >15.9f} amu A^2   (I_c - I_b - I_a)')
    print(f"kappa  {result.kappa: >15.9f}   (Ray's asymmetry parameter (2B - A - C)/(A - C))")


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


def _xiam_auto_representation(result):
    """The representation that --xiam resolves to for this Result, or None when it needs a choice
    of rotors (three or more) or does not exist (a linear molecule)."""
    from .fitinput import xiam_representation
    try:
        return xiam_representation(result)
    except ValueError:
        return None


def _print_rotor(result,rot,number=None):
    """Print one rotor's section. number is the 1-based rotor number when the
    Result has several rotors (the BJ, BK and B- rows are then printed only
    for rotor 1, being molecular), else None."""
    a = result.atoms
    atoms = ' '.join(atom_name(a[i],i) for i in rot.rotor_atoms)
    frame = atom_name(a[rot.frame_atom],rot.frame_atom)
    title = 'Rotor' if number is None else f'Rotor {number}'
    print(f'\n{title}: atoms {atoms} (frame atom {frame})')
    if rot.rotor_sigma:
        note = ', not auto-detected' if rot.rotor_type == 'aryl' else ''
        print(f'Rotor type: {rot.rotor_type} (nominal symmetry number {rot.rotor_sigma}, '
              f'auto axis {rot.auto_axis_definition}{note})')
    else:
        print(f'Rotor type: {rot.rotor_type} (auto axis {rot.auto_axis_definition})')

    F0,F = rot.F0,rot.F
    axis,rho = rot.axis,rot.rho
    requested = '' if rot.axis_definition_requested == rot.axis_definition else f' (requested {rot.axis_definition_requested})'
    print(f'\nRotor axis definition: {rot.axis_definition}{requested}')
    for k,v in rot.axis_angles.items():
        print(f'  angle to {k+" axis":<16} {v: 8.4f} deg')
    print('\nRotor axis lambda, from the frame toward the rotor')
    print(f'lambda_a   {axis[0]: 10.7f}')
    print(f'lambda_b   {axis[1]: 10.7f}')
    print(f'lambda_c   {axis[2]: 10.7f}')
    print(f'angle (axis, a)  {rot.axis_angle_a: 8.4f} deg')

    print('\nTorsional kinetics (exact for rigid rotation about the rotor axis)')
    print(f'I_alpha    {rot.i_alpha: >15.9f} amu A^2')
    print(f'I_red      {rot.i_red: >15.9f} amu A^2')
    print(f'r          {rot.r: >15.9f}   (I_red/I_alpha)')
    print('                     MHz           cm-1')
    print(f'F0        {F0: >14.4f} {F0/CM1: >14.9f}')
    print(f'F         {F: >14.4f} {F/CM1: >14.9f}')

    print('\nrho vector (principal axes)')
    print(f'rho_a      {rho[0]: 10.7f}')
    print(f'rho_b      {rho[1]: 10.7f}')
    print(f'rho_c      {rho[2]: 10.7f}')
    print(f'|rho|      {rot.rho_magnitude: 10.7f}')
    print(f'angle to XIAM-model rho {rot.rho_model_angle: 10.4f} deg   (F XIAM model {rot.F_xiam_model: >12.4f} MHz)')

    print('\nRAM frame: a along rho (rho_a >= 0), the minimal rotation from the principal axes.')
    print("R's columns are the RAM axes in principal-axis components: r_RAM = R^T r_PAM, B_RAM = R^T B_PAM R")
    print('R (PAM to RAM)')
    for row in rot.ram_rotation:
        print('  '+' '.join(f'{col: 12.9f}' for col in row))
    print(f'theta_RAM  {rot.theta_ram: 10.5f} deg   (angle between the RAM a axis, which lies along rho, and the principal a axis)')

    print('\nRho axis system parameters (BELGI, RAM36)')
    print(f'rho       {rot.rho_magnitude: >12.9f}')
    print('                     MHz           cm-1')
    for k,x in (('F',F),('A_ram',rot.A_ram),('B_ram',rot.B_ram),('C_ram',rot.C_ram),
                ('D_ab',rot.D_ab),('D_bc',rot.D_bc),('D_ac',rot.D_ac)):
        print(f'{k:<8} {x: >14.4f} {x/CM1: >14.9f}')
    print('--belgi writes the plane-adapted frame (Cs) or the reduced frame (C1), not this frame.')

    print('\nCombined axis system parameters (XIAM)')
    molecular = number in (None,1)
    if molecular:
        rep = _xiam_auto_representation(result)
        if rep is not None:
            print(f'--xiam (auto) writes the {rep} representation, the one whose z axis is nearest rho.')
    print(f'F         {F/1000.: >12.7f} GHz')
    print(f'F0        {F0/1000.: >12.7f} GHz')
    print(f'------------------------')
    print(f'F         {F/CM1: >12.9f} cm-1')
    print(f'F0        {F0/CM1: >12.9f} cm-1')
    print(f'------------------------')

    for k,reps in enumerate(XIAM_ROWS):
        if k:
            print('')
        print(f'        {reps[0]: ^14} {reps[1]: ^14} {reps[2]: ^14} unit')
        strs = ['BJ      ','BK      ','B-      ','delta   ','epsilon ','beta    ','gamma   ']
        strs += strs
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


def print_files_written(paths):
    """Print the list of files written (nothing if there are none)."""
    if paths:
        print('\nFiles written:')
        for p in paths:
            print(f'  {p}')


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
