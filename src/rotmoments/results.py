"""moments_calc: rotational and internal-rotation constants for one geometry."""
from pathlib import Path

import numpy as np
import numpy.linalg as la
import pandas as pd

from .elements import Atom
from .inertia import abc, amuMHz, com, distance, vec_align
from .inertia import bohr as bohr_radius
from .io import readjmol
from .plot import plot_molecule, plot_rotor, save_figures
from .rotor import rotor_axis_definitions, rotor_kinetics, vec_angle, xiam_angles


def moments_calc(xyzfile,rotor_atoms=None,isotopes=None,quiet=False,noplots=False,plot3d=False,nooutfile=False,outfile=None,plotfile=None,bohr=False,molname=None,rotor_axis_def='auto'):
    """
    Computes spectroscopic parameters from atomic coordinates
    with up to one internal rotor.
    
    Generates a csv file containing the parameters and figures
    showing molecular geometry and rotor axes.

    Parameters
    ----------
    xyzfile : string
        File containing elements and xyz coordinates
    rotor_atoms : array-like (1D)
        Indices of rotor atoms.
    isotopes : dict
        Dictionary containing nonstandard isotope mass numbers.
        Keys are atom indices, values are desired mass numbers.
    quiet : bool
        If true, text output is not printed
    noplots : bool
        If true, no figures are generated
    plot3d : bool
        If true, generate 3D plots
    nooutfile : bool
        If true, no output csv file is generated
    outfile : string
        If provided, the output csv file will be named [outfile].csv.
    plotfile : string
        If provided, the output plot files will be named [plotfile]-ab.png etc
    bohr : bool
        If true, coordinates in xyzfile are converted from Bohr to Angstrom
    molname : string
        If provided, this is used as the molecule name instead of the second
        line of the input file (or the name of the input file if that line is
        blank)
    rotor_axis_def : string
        Definition of the internal rotation axis (see rotor_axis_definitions):
        'auto' (default): 'principal' for rotors with 4 or more atoms (e.g.
            methyl), 'com-frame' for smaller rotors (e.g. OH, SH)
        'com-frame': through the rotor center of mass and the frame
            atom nearest the first rotor atom
        'principal': the rotor's unique principal axis through its center of
            mass (symmetric-top axis; requires 3 or more rotor atoms)
        'bond': along the bond from the nearest frame atom to the first rotor
            atom
        'centroid': from the first rotor atom to the centroid of the other
            rotor atoms (3+ atoms)
        'normal': normal to the plane of the other rotor atoms, through their
            centroid (4+ atoms)
        The axis line is built with the masses of the most abundant isotopes
        (the torsional motion does not depend on isotopes), and F, rho and
        I_alpha are computed exactly for rigid rotation about that line with
        the isotopologue's masses.

    Returns
    -------
    pandas.DataFrame
        DataFrame containing spectroscopic parameters and atomic masses/coordinates
    list
        List containing the three Figure objects. If noplots is True, list is empty
    list
        List containing the three Axes objects. If noplots is True, list is empty
    """
    
    rows = []
    name,a,m,c = readjmol(xyzfile,isotopes)
    if molname is not None:
        name = molname
    if bohr:
        c *= bohr_radius*1e10

    #compute PAM quantities
    rc,pmoi,pax = abc(c,m)
    
    #Sometimes pax may be left-handed. If so, change handedness
    if la.det(pax) < 0.0:
        pax[:,2]*= -1.0
    
    #columns of pax are the principal axes, so PAS coordinates are c @ pax
    pcoords = (c - com(c,m)) @ pax

    #ensure pcoords is in order a,b,c
    pi = []
    pi.append(np.sum(m*(pcoords[:,1]**2 + pcoords[:,2]**2)))
    pi.append(np.sum(m*(pcoords[:,2]**2 + pcoords[:,0]**2)))
    pi.append(np.sum(m*(pcoords[:,0]**2 + pcoords[:,1]**2)))
    pcoords = pcoords[:,np.argsort(pi)]
    
    #convention: the first atom with a nonzero a (b) coordinate defines the
    #positive a (b) direction; c then follows from right-handedness.
    #A tolerance keeps round-off from deciding the sign when atoms lie on a
    #principal plane or axis.
    pas_tol = 1e-6
    sign_ab = [1.,1.]
    for k in (0,1):
        nz = np.flatnonzero(np.abs(pcoords[:,k]) > pas_tol)
        if len(nz) > 0 and pcoords[nz[0],k] < 0:
            sign_ab[k] = -1.
    flips = np.asarray([sign_ab[0],sign_ab[1],sign_ab[0]*sign_ab[1]])
    pcoords *= flips[None,:]
    pax *= flips[None,:]

    distance_matrix = distance(pcoords[None,:,:],pcoords[:,None,:])
    vdw = np.asarray([x.vdw for x in a])
    bond_distance_matrix = np.maximum(vdw[None,:],vdw[:,None])
    bond_matrix = distance_matrix < bond_distance_matrix
    abundance = np.prod([x.abundance for x in a])


    rows.append(['',name,'',''])
    rows.append(['A',rc[0],'MHz','PAM Rotational Constant'])
    rows.append(['B',rc[1],'MHz','PAM Rotational Constant'])
    rows.append(['C',rc[2],'MHz','PAM Rotational Constant'])
    rows.append(['A',rc[0]/29979.2458,'cm-1','PAM Rotational Constant'])
    rows.append(['B',rc[1]/29979.2458,'cm-1','PAM Rotational Constant'])
    rows.append(['C',rc[2]/29979.2458,'cm-1','PAM Rotational Constant'])
    rows.append(['Paa',(pmoi[1]+pmoi[2]-pmoi[0])/2,'amu A^2','PAM Second Moment'])
    rows.append(['Pbb',(pmoi[2]+pmoi[0]-pmoi[1])/2,'amu A^2','PAM Second Moment'])
    rows.append(['Pcc',(pmoi[0]+pmoi[1]-pmoi[2])/2,'amu A^2','PAM Second Moment'])
    rows.append(['Delta',pmoi[2]-pmoi[1]-pmoi[0],'amu A^2','PAM Inertial Defect'])


    if not quiet:
        print('Initial coordinates')
        print(f'Atom   Mass        X (A)         Y (A)         Z (A)')
        for aa,cc in zip(a,c):
            print(f'{aa.symbol:<4} {aa.mass: >10.6f} {cc[0]: 13.8f} {cc[1]: 13.8f} {cc[2]: 13.8f}')
        #note that pcoords is in order (a,b,c)
        print('\nPrincipal Axis Coordinates')
        print(f'Atom   Mass        a (A)         b (A)         c (A)')
        for aa,cc in zip(a,pcoords):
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
        print(f'A      {rc[0]/29979.2458: >12.9f} cm-1')
        print(f'B      {rc[1]/29979.2458: >12.9f} cm-1')
        print(f'C      {rc[2]/29979.2458: >12.9f} cm-1')

        print('\nSecond moments and Inertial Defect')
        print(f'Paa    {(pmoi[1]+pmoi[2]-pmoi[0])/2: >15.9f} amu A^2')
        print(f'Pbb    {(pmoi[2]+pmoi[0]-pmoi[1])/2: >15.9f} amu A^2')
        print(f'Pcc    {(pmoi[0]+pmoi[1]-pmoi[2])/2: >15.9f} amu A^2')
        print(f'Delta  {pmoi[2]-pmoi[1]-pmoi[0]: >15.9f} amu A^2')

        print(f'\nNatural Abundance: {abundance: 13.6g}')

    if not noplots:
        figs,axes,plotstate = plot_molecule(a,pcoords,bond_matrix,distance_matrix,plot3d)





    if rotor_atoms is not None:
        #reject repeated and out-of-range indices before any use of the rotor atoms
        rotor_counts = {}
        for r in rotor_atoms:
            rotor_counts[int(r)] = rotor_counts.get(int(r),0)+1
        repeated = sorted(r for r,c in rotor_counts.items() if c > 1)
        if repeated:
            raise ValueError(f'Rotor atom indices must be unique; repeated: {repeated}')
        for r in rotor_atoms:
            if int(r) < 0 or int(r) >= len(pcoords):
                raise ValueError(f'Rotor atom index out of range: {int(r)} (the molecule has {len(pcoords)} atoms, '
                                 f'indexed from 0)')

        if not quiet:
            print(f'\nRotor atoms: {[ x.symbol+str(i) for x,i in zip(a[rotor_atoms],rotor_atoms)]}')

        #extract atoms in the rotor
        cha = a[rotor_atoms]
        chm = m[rotor_atoms]
        chc = pcoords[rotor_atoms]
        chc_orig = chc.copy()
        ch_com = com(chc,chm)

        #frame atom nearest the first (attachment) rotor atom
        other_idx = [x for x in range(len(pcoords)) if x not in rotor_atoms]
        #the first rotor atom must be the rotor atom closest to the frame
        frame_dist = [np.min(la.norm(pcoords[other_idx]-pcoords[r],axis=1)) for r in rotor_atoms]
        if int(np.argmin(frame_dist)) != 0:
            closest = rotor_atoms[int(np.argmin(frame_dist))]
            raise ValueError(f'The first rotor atom ({a[rotor_atoms[0]].symbol}{rotor_atoms[0]}) must be the rotor atom '
                             f'bonded to the frame; {a[closest].symbol}{closest} is closer to the frame. '
                             f'Reorder the rotor atoms so that {closest} is first.')
        nearest = other_idx[np.argmin(np.sum((pcoords[rotor_atoms[0]]-pcoords[other_idx])**2,axis=1))]

        #rotor connectivity: rotor atoms must form one bonded group, and the
        #first rotor atom must be bonded to the frame
        #(covalent-bond test: distance < 0.6*(sum of vdW radii); looser than the
        #plotting bond_matrix, which misses e.g. Se-C)
        conn = distance_matrix < 0.6*(vdw[None,:]+vdw[:,None])
        rb = conn[np.ix_(rotor_atoms,rotor_atoms)]
        seen = {0}
        stack = [0]
        while stack:
            k = stack.pop()
            for j in np.flatnonzero(rb[k]):
                if j not in seen:
                    seen.add(j)
                    stack.append(j)
        if len(seen) != len(rotor_atoms):
            loose = [f'{a[rotor_atoms[j]].symbol}{rotor_atoms[j]}' for j in range(len(rotor_atoms)) if j not in seen]
            raise ValueError(f'Rotor atoms {loose} are not bonded to the rest of the rotor.')
        if not conn[rotor_atoms[0],nearest]:
            raise ValueError(f'The first rotor atom ({a[rotor_atoms[0]].symbol}{rotor_atoms[0]}) is not bonded to the frame.')

        #candidate rotor axes, each a (unit direction, point on axis) pair.
        #convention: the axis direction points from the frame toward the rotor.
        #The axis line is a geometric property of the torsional motion, which
        #(Born-Oppenheimer) does not depend on isotopes, so it is always built
        #with the masses of the most abundant isotopes; the isotopologue's own
        #masses enter only through the kinetic parameters below.
        m_parent = np.asarray([Atom(x.symbol).mass for x in a])
        axes_def = rotor_axis_definitions(pcoords,m_parent,rotor_atoms,nearest)
        if rotor_axis_def == 'auto':
            rotor_axis_def = 'principal' if len(rotor_atoms) >= 4 else 'com-frame'
        if rotor_axis_def not in axes_def:
            raise ValueError(f"Rotor axis definition '{rotor_axis_def}' is not available for this rotor "
                             f"(available: {', '.join(axes_def)})")
        rotor_axis, axis_point = axes_def[rotor_axis_def]
        #zero direction cosines that are only round-off (e.g. lambda_c of a
        #planar molecule) so their sign cannot flip D_ac, D_bc or the angles
        rotor_axis = np.where(np.abs(rotor_axis) < 1e-10, 0.0, rotor_axis)
        rotor_axis /= la.norm(rotor_axis)

        #angles between the chosen axis and the other definitions (deg)
        axis_angles = {k : np.degrees(np.arctan2(la.norm(np.cross(v[0],rotor_axis)),abs(v[0]@rotor_axis)))
                       for k,v in axes_def.items() if k != rotor_axis_def}

        #exact rigid-rotation kinetics about the chosen line (see rotor_kinetics)
        i_alpha,L_tors,rho,i_red = rotor_kinetics(pcoords,m,rotor_atoms,rotor_axis,axis_point)
        rho = np.where(np.abs(rho) < 1e-12, 0.0, rho)
        F0 = amuMHz/i_alpha
        r = i_red/i_alpha
        F = amuMHz/i_red

        #symmetric-top (XIAM) model: rho parallel to lambda_g*I_alpha/I_g.
        #Report how far the exact rho is from it.
        rho_sym = rotor_axis*i_alpha/pmoi
        rho_model_angle = np.degrees(vec_angle(rho,rho_sym))
        F_sym = amuMHz/(i_alpha*(1-i_alpha*np.sum(rotor_axis**2/pmoi)))

        rho_norm = rho/np.sqrt(np.sum(rho**2))
        #the RAM a axis is the line along rho; fix its sign (rho_a >= 0) so the
        #RAM frame, which is the minimal rotation taking a onto that axis, does
        #not depend on the sign convention of the rotor axis direction
        if rho_norm[0] < 0:
            rho_norm = -rho_norm
        #rot_vec = np.cross(np.asarray([1,0,0]),rho_norm)
        ram_rot_matrix = vec_align([1,0,0],rho_norm)
        inv_rot_matrix = la.inv(ram_rot_matrix)
        
        # ram_rc = ram_rot.apply(np.eye(3)*rc)
        ram_rc = inv_rot_matrix @ np.eye(3)*rc @ ram_rot_matrix


        rows.append(['Rotor',rotor_atoms,'index','Atoms in rotor'])
        # rows.append(['A (rotor)',crc[0],'MHz','Rotational Constant of Rotor Atoms'])
        # rows.append(['B (rotor)',crc[1],'MHz','Rotational Constant of Rotor Atoms'])
        rows.append(['F0',F0,'MHz','CAM Rotor Rotational Constant'])
        rows.append(['F0',F0/1000.0,'GHz','CAM Rotor Rotational Constant (XIAM)'])
        # rows.append(['A (rotor)',crc[0]/29979.2458,'cm-1','Rotational Constant of Rotor Atoms'])
        # rows.append(['B (rotor)',crc[1]/29979.2458,'cm-1','Rotational Constant of Rotor Atoms'])
        rows.append(['F0',F0/29979.2458,'cm-1','CAM Rotor Rotational Constant'])
        rows.append(['I_alpha',i_alpha,'amu A^2','Rotor Moment of Inertia about the rotor axis'])
        rows.append(['Rotor axis',rotor_axis_def,'','Rotor axis definition'])
        for k,v in axis_angles.items():
            rows.append([f'angle({k})',v,'deg',f'Angle between {rotor_axis_def} and {k} rotor axes'])
        rows.append(['lambda_a',rotor_axis[0],'','Direction Cosine of Rotor'])
        rows.append(['lambda_b',rotor_axis[1],'','Direction Cosine of Rotor'])
        rows.append(['lambda_c',rotor_axis[2],'','Direction Cosine of Rotor'])
        rows.append(['rho_a',rho[0],'','Component of rho Axis'])
        rows.append(['rho_b',rho[1],'','Component of rho Axis'])
        rows.append(['rho_c',rho[2],'','Component of rho Axis'])
        rows.append(['r',r,'','r Parameter for F Calculation' ])
        rows.append(['rho',np.sqrt(np.sum(rho**2)),'','Magnitude of rho Vector'])
        rows.append(['F',F,'MHz','RAM Torsion-Rotational Constant'])
        rows.append(['F (XIAM model)',F_sym,'MHz','F0/r with rho parallel to lambda_g*I_alpha/I_g (as XIAM)'])
        rows.append(['rho model angle',rho_model_angle,'deg','Angle between exact rho and the XIAM-model rho'])
        rows.append(['A_ram',np.abs(ram_rc[0,0]),'MHz','RAM Rotational Constant'])
        rows.append(['B_ram',np.abs(ram_rc[1,1]),'MHz','RAM Rotational Constant'])
        rows.append(['C_ram',np.abs(ram_rc[2,2]),'MHz','RAM Rotational Constant'])
        rows.append(['D_ab',(ram_rc[0,1]+ram_rc[1,0])/2,'MHz','RAM Off-Diagonal Rotational Constant'])
        rows.append(['D_bc',(ram_rc[1,2]+ram_rc[2,1])/2,'MHz','RAM Off-Diagonal Rotational Constant'])
        rows.append(['D_ac',(ram_rc[0,2]+ram_rc[2,0])/2,'MHz','RAM Off-Diagonal Rotational Constant'])
        rows.append(['F',F/29979.2458,'cm-1','RAM Torsion-Rotational Constant'])
        rows.append(['A_ram',np.abs(ram_rc[0,0])/29979.2458,'cm-1','RAM Rotational Constant'])
        rows.append(['B_ram',np.abs(ram_rc[1,1])/29979.2458,'cm-1','RAM Rotational Constant'])
        rows.append(['C_ram',np.abs(ram_rc[2,2])/29979.2458,'cm-1','RAM Rotational Constant'])
        rows.append(['D_ab',(ram_rc[0,1]+ram_rc[1,0])/2/29979.2458,'cm-1','RAM Off-Diagonal Rotational Constant'])
        rows.append(['D_bc',(ram_rc[1,2]+ram_rc[2,1])/2/29979.2458,'cm-1','RAM Off-Diagonal Rotational Constant'])
        rows.append(['D_ac',(ram_rc[0,2]+ram_rc[2,0])/2/29979.2458,'cm-1','RAM Off-Diagonal Rotational Constant'])

        reps = { 'Ir' : [1,2,0], 'IIr' : [2,0,1], 'IIIr' : [0,1,2], 'Il' : [2,1,0], 'IIl' : [0,2,1], 'IIIl' : [1,0,2] }

        for rep,ax in reps.items():
            XYZ_rep = rc[ax]
            BJ = (XYZ_rep[0]+XYZ_rep[1])/2.
            BK = XYZ_rep[2]-BJ
            Bm = (XYZ_rep[0]-XYZ_rep[1])/2.
            rho_rep = rho_sym[ax] #XIAM model rho; [0] = rho_a, 1=b, 2=c
            lambda_rep = rotor_axis[ax] 
            delta,epsilon,beta,gamma = xiam_angles(lambda_rep,rho_rep)

            rows.append([f'BJ{rep}',BJ/1000.,'GHz',f'XIAM (Bx+By)/2 ({rep} representation)'])
            rows.append([f'BK{rep}',BK/1000.,'GHz',f'XIAM Bz-(Bx+By)/2 ({rep} representation)'])
            rows.append([f'B-{rep}',Bm/1000.,'GHz',f'XIAM (Bx-By)/2 ({rep} representation)'])
            rows.append([f'd{rep}',delta,'rad',f'CAM delta angle ({rep} representation)'])
            rows.append([f'e{rep}',epsilon,'rad',f'CAM epsilon angle ({rep} representation)'])
            rows.append([f'b{rep}',beta,'rad',f'CAM beta angle ({rep} representation)'])
            rows.append([f'g{rep}',gamma,'rad',f'CAM gamma angle ({rep} representation)'])
            rows.append([f'BJ{rep}',BJ/29979.2458,'cm-1',f'XIAM (Bx+By)/2 ({rep} representation)'])
            rows.append([f'BK{rep}',BK/29979.2458,'cm-1',f'XIAM Bz-(Bx+By)/2 ({rep} representation)'])
            rows.append([f'B-{rep}',Bm/29979.2458,'cm-1',f'XIAM (Bx-By)/2 ({rep} representation)'])
            rows.append([f'd{rep}',delta*180/np.pi,'deg',f'CAM delta angle ({rep} representation)'])
            rows.append([f'e{rep}',epsilon*180/np.pi,'deg',f'CAM epsilon angle ({rep} representation)'])
            rows.append([f'b{rep}',beta*180/np.pi,'deg',f'CAM beta angle ({rep} representation)'])
            rows.append([f'g{rep}',gamma*180/np.pi,'deg',f'CAM gamma angle ({rep} representation)'])

        if not quiet:
            print('\nRotor Rotational Constant')
            print(f'F0        {F0: >12.4f} MHz')
            print(f'------------------------')
            print(f'F0        {F0/29979.2458: >12.9f} cm-1')
            print(f'\nI_alpha = {i_alpha:.6f}')
            print(f'\nRotor axis definition: {rotor_axis_def}')
            for k,v in axis_angles.items():
                print(f'  angle to {k+" axis":<16} {v: 8.4f} deg')
            print('\nRotor Axis')
            print(f'lambda_a   {rotor_axis[0]: 10.7f}')
            print(f'lambda_b   {rotor_axis[1]: 10.7f}')
            print(f'lambda_c   {rotor_axis[2]: 10.7f}')


            print('\nrho Axis')
            print(f'rho_a      {rho[0]: 10.7f}')
            print(f'rho_b      {rho[1]: 10.7f}')
            print(f'rho_c      {rho[2]: 10.7f}')
            print(f'|rho|      {la.norm(rho,2): 10.7f}')
            print(f'r          {r: 10.7f}')
            print(f'angle to XIAM-model rho {rho_model_angle: 10.4f} deg   (F XIAM model {F_sym: >12.4f} MHz)')
            
            print('\nPAM-RAM rotation matrix')
            rm = ram_rot_matrix
            for row in rm:
                row_str = ""
                for col in row:
                    row_str += f'{col: 12.9f} '
                print(row_str)

            print('\nRho Axis System Parameters (BELGI, RAM36)')
            print(f'rho       {np.sqrt(np.sum(rho**2)): >12.9f}')
            print(f'F         {F: >12.4f} MHz')
            print(f'A_ram     {np.abs(ram_rc[0,0]): >12.4f} MHz')
            print(f'B_ram     {np.abs(ram_rc[1,1]): >12.4f} MHz')
            print(f'C_ram     {np.abs(ram_rc[2,2]): >12.4f} MHz')
            print(f'D_ab      {(ram_rc[0,1]+ram_rc[1,0])/2: >12.4f} MHz')
            print(f'D_bc      {(ram_rc[1,2]+ram_rc[2,1])/2: >12.4f} MHz')
            print(f'D_ac      {(ram_rc[0,2]+ram_rc[2,0])/2: >12.4f} MHz')
            print(f'------------------------')
            print(f'F         {F/29979.2458: >12.9f} cm-1')
            print(f'A_ram     {np.abs(ram_rc[0,0])/29979.2458: >12.9f} cm-1')
            print(f'B_ram     {np.abs(ram_rc[1,1])/29979.2458: >12.9f} cm-1')
            print(f'C_ram     {np.abs(ram_rc[2,2])/29979.2458: >12.9f} cm-1')
            print(f'D_ab      {(ram_rc[0,1]+ram_rc[1,0])/2/29979.2458: >12.9f} cm-1')
            print(f'D_bc      {(ram_rc[1,2]+ram_rc[2,1])/2/29979.2458: >12.9f} cm-1')
            print(f'D_ac      {(ram_rc[0,2]+ram_rc[2,0])/2/29979.2458: >12.9f} cm-1')

            print('\nCombined Axis System Parameters (XIAM)')
            print(f'F         {F/1000.: >12.7f} GHz')
            print(f'F0        {F0/1000.: >12.7f} GHz')
            print(f'------------------------')
            print(f'F         {F/29979.2458: >12.9f} cm-1')
            print(f'F0        {F0/29979.2458: >12.9f} cm-1')
            print(f'------------------------')

            re_reps = [{ 'Ir' : [1,2,0], 'IIr' : [2,0,1], 'IIIr' : [0,1,2]},{'Il' : [2,1,0], 'IIl' : [0,2,1], 'IIIl' : [1,0,2] }]
            for reps in re_reps:
                print(f'        {list(reps.keys())[0]: ^14} {list(reps.keys())[1]: ^14} {list(reps.keys())[2]: ^14} unit')
                strs = ['BJ      ','BK      ','B-      ','delta   ','epsilon ','beta    ','gamma   ']
                strs += strs
                for rep,ax in reps.items():
                    XYZ_rep = rc[ax]
                    BJ = (XYZ_rep[0]+XYZ_rep[1])/2.
                    BK = XYZ_rep[2]-BJ
                    Bm = (XYZ_rep[0]-XYZ_rep[1])/2.
                    rho_rep = rho_sym[ax] #XIAM model rho; [0] = rho_a, 1=b, 2=c
                    lambda_rep = rotor_axis[ax]
                    delta,epsilon,beta,gamma = xiam_angles(lambda_rep,rho_rep)
                    vals = [BJ,BK,Bm,delta,epsilon,beta,gamma]
                    for i,v in enumerate(vals):
                        if (i % len(vals)) < 3:
                            strs[i] += f'{v/1000.: >14.7f} '
                            strs[len(vals)+i] += f'{v/29979.2458: >14.9f} '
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



        if not noplots:
            plot_rotor(axes,plotstate,rho_norm,rotor_axis,axis_point,plot3d)



    for i,x in enumerate(a):
        rows.append([f'{x.symbol}{i}',x.mass,'amu',f'{pcoords[i,0]:.8f},{pcoords[i,1]:.8f},{pcoords[i,2]:.8f}'])

    rows.append(['f_a',abundance,'','Fractional abundance of this isotopologue'])
    df = pd.DataFrame(rows,columns=['param','value','unit','comment'],dtype=object)
    
    if outfile is None:
        outfile = str(Path(xyzfile).with_suffix(''))+"-moments.csv"
    
    if not noplots:
        if plotfile is None:
            plotfile = str(Path(xyzfile).with_suffix(''))
        save_figures(figs,plotfile)
        
    if not nooutfile:
        df.to_csv(outfile,index=False)
    if not noplots:
        return df,figs,axes
    else:
        return df,[],[]
