"""Printed reports and tables."""
import numpy as np

#MHz per cm-1
CM1 = 29979.2458

#the XIAM table prints three representations side by side
XIAM_ROWS = [('Ir','IIr','IIIr'),('Il','IIl','IIIl')]


def print_result(result):
    """Print the report for one Result (see results.compute)."""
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

    if result.rotor is not None:
        _print_rotor(result)


def _print_rotor(result):
    rot = result.rotor
    a = result.atoms
    print(f'\nRotor atoms: {[ a[i].symbol+str(i) for i in rot.rotor_atoms]}')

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
        for s in strs[0:3]:
            s +='GHz'
            print(s)
        for s in strs[3:7]:
            s +='rad'
            print(s)
        print('------------------------')
        for s in strs[7:10]:
            s +='cm-1'
            print(s)
        for s in strs[10:]:
            s +='deg'
            print(s)
        print('')


def print_batch_table(total_df,isotope_labels):
    """Print the batch table (isotopologues in columns, five per block)."""
    for n,l in enumerate(isotope_labels):
        print(f'{n+1}:  {l}')

    step = 5
    for i in range(len(isotope_labels)//step + 1):
        print("")
        cols = isotope_labels[i*step:i*step+step]
        if len(cols) == 0:
            break
        subdf = total_df[isotope_labels[i*step:i*step+step]]
        subdf.insert(0,'param',total_df['param'])
        subdf.insert(len(subdf.columns),'unit',total_df['unit'])
        first_str = 'param     '
        for j in range(len(cols)):
            s = f'Iso {i*step+j+1}'
            first_str += f'{s: >13} '
        first_str += 'unit'
        print(first_str)
        for row in subdf.itertuples():
            this_row = [f'{row.param: <10}']
            if row.unit == 'MHz':
                this_row += list([ f' {x: >12.4f} ' for x in row[2:2+len(cols)] ])
            elif row.unit == 'GHz':
                this_row += list([ f' {x: >12.7f} ' for x in row[2:2+len(cols)] ])
            elif row.unit == 'cm-1':
                this_row += list([ f' {x: >12.9f} ' for x in row[2:2+len(cols)] ])
            elif row.unit == 'amu':
                this_row += list([ f' {x: >12.6f} ' for x in row[2:2+len(cols)] ])
            elif row.unit == 'deg':
                this_row += list([ f' {x: >12.5f} ' for x in row[2:2+len(cols)] ])
            elif row.unit == 'rad':
                this_row += list([ f' {x: >12.7f} ' for x in row[2:2+len(cols)] ])
            elif row.unit == 'amu A^2':
                this_row += list([ f' {x: >12.6g} ' for x in row[2:2+len(cols)] ])
            elif row.unit == 'index':
                this_row += list([ f' {str(x)[1:-1]: >12} ' for x in row[2:2+len(cols)] ])
            elif isinstance(row[2],str):
                this_row += list([ f' {x: >12} ' for x in row[2:2+len(cols)] ])
            else:
                this_row += list([ f' {x: >12.6g} ' for x in row[2:2+len(cols)] ])
            this_row.append(row.unit)
            print("".join(this_row))
