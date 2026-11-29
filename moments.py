#!/usr/bin/env python

import numpy as np
from matplotlib import pyplot as plt
import pandas as pd
import scipy.constants as spc
import numpy.linalg as la
from scipy.spatial.transform import Rotation as R
import argparse
import itertools
from pathlib import Path


amu = spc.physical_constants['atomic mass constant'][0]
hbar = spc.hbar
amuMHz = hbar/4/np.pi/amu/1e-20*1e-6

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
        

def readjmol(f,isotopes = None):
    with open(f,'r') as jmol:
        lines = jmol.readlines()
        name = lines[1].strip()
        if name == '':
            name = str(Path(f).with_suffix(''))
        a = lines[2:]
        a = [x for x in a if 'x' != x.split()[0] and 'X' != x.split()[0]]
        syms = np.asarray([x.split()[0] for x in a])
        coords = np.asarray([x.split()[1:4] for x in a],dtype=np.float64)
        mass_numbers = np.asarray([int(x.split()[-1]) if (len(x.split()) == 5) else None for x in a])
        if isotopes is not None:
            for idx,mn in isotopes.items():
                mass_numbers[idx]=mn
        atoms = np.asarray([Atom(sym,mn) for sym,mn in zip(syms,mass_numbers)])
        masses = np.asarray([x.mass for x in atoms])
    return name,atoms,masses,coords

def calc_I(coords,masses):
    #ensure we're in COM frame
    coords -= com(coords,masses)
    I = np.zeros((3,3))
    I[0,0] = np.sum((coords[:,1]**2.0+coords[:,2]**2.0)*masses[np.newaxis,:])
    I[1,1] = np.sum((coords[:,0]**2.0+coords[:,2]**2.0)*masses[np.newaxis,:])
    I[2,2] = np.sum((coords[:,0]**2.0+coords[:,1]**2.0)*masses[np.newaxis,:])
    I[0,1] = -np.sum(coords[:,0]*coords[:,1]*masses[np.newaxis,:])
    I[0,2] = -np.sum(coords[:,0]*coords[:,2]*masses[np.newaxis,:])
    I[1,2] = -np.sum(coords[:,1]*coords[:,2]*masses[np.newaxis,:])
    I[1,0] = I[0,1]
    I[2,0] = I[0,2]
    I[2,1] = I[1,2]
    return I

def com(coords,masses):
    return np.sum(np.multiply(masses[:,np.newaxis],coords),axis=0)/np.sum(masses)
    
def rz(a):
    return np.asarray([[np.cos(a),-np.sin(a),0],[np.sin(a),np.cos(a),0],[0,0,1]])
def ry(a):
    return np.asarray([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]])
def rx(a):
    return np.asarray([[1,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]])


def abc(coords,masses):
    I = calc_I(coords,masses)
    pmoi,pax = la.eigh(I)
    with np.errstate(divide='ignore', invalid='ignore'):
        rc = amuMHz/pmoi
    return rc,pmoi,pax

def distance(c1,c2):
    return np.sqrt(np.sum((c1-c2)**2,axis=-1))


def vec_align(vec1,vec2):
    v1 = vec1/la.norm(vec1,2)
    v2 = vec2/la.norm(vec2,2)
    
    cp = np.cross(v1,v2)
    s = la.norm(cp,2)
    c = v1 @ v2
    skewmat = np.asarray([[0,-cp[2],cp[1]],[cp[2],0,-cp[0]],[-cp[1],cp[0],0]])
    smsq = skewmat@skewmat
    
    if np.any(cp):
        return np.eye(3)+skewmat+smsq*((1-c)/(s**2))
    else:
        return np.eye(3)


def vec_angle(u,v):
    """Angle between vectors u and v (rad), accurate over the full range 0 to pi."""
    return np.arctan2(la.norm(np.cross(u,v)),np.dot(u,v))


def xiam_angles(lam,rho,tol=1e-10):
    """
    XIAM/CAM angles for one axis representation.

    lam, rho: rotor axis direction cosines and rho vector in (x,y,z) order.
    Returns (delta, epsilon, beta, gamma) in radians, following XIAM
    (iamadj.f): delta = acos(lam_z), epsilon = sign(lam_y)*acos(lam_x/sqrt(lam_x^2+lam_y^2)),
    i.e. epsilon = atan2(lam_y, lam_x) in (-pi, pi]; beta, gamma likewise for rho.
    Components smaller than tol are treated as zero so that round-off does not
    flip the sign of epsilon/gamma for planar molecules.
    """
    lam = np.where(np.abs(lam) < tol, 0.0, lam)
    rho = np.where(np.abs(rho) < tol*max(1.0,la.norm(rho)), 0.0, rho)
    delta = np.arctan2(np.hypot(lam[0],lam[1]),lam[2])
    epsilon = np.arctan2(lam[1],lam[0])
    beta = np.arctan2(np.hypot(rho[0],rho[1]),rho[2])
    gamma = np.arctan2(rho[1],rho[0])
    return delta,epsilon,beta,gamma


def rotor_axis_definitions(coords,masses,rotor_atoms,frame_atom):
    """
    Candidate internal-rotation axes for a rotor.

    Returns a dict name -> (unit direction, point on axis). All directions
    point from the frame toward the rotor (as for the XIAM internal axis).

    'com-frame' : frame_atom -> rotor center of mass
    'bond'      : frame_atom -> first rotor atom, through the first rotor atom
    'principal' : a principal axis of the rotor atoms through their center of
                  mass (3+ atoms). For 4+ atoms, the unique (symmetric-top)
                  axis; for 3 atoms, which have no unique axis, the principal
                  axis most nearly parallel to 'com-frame' (the C2 axis of a
                  planar AB2 top such as NO2)
    'centroid'  : first rotor atom -> centroid of the other rotor atoms, through
                  the first rotor atom (BELGI MOMENTS convention; 3+ atoms)
    'normal'    : normal to the plane of the other rotor atoms (e.g. the H3
                  plane of a methyl), through their centroid (4+ atoms)
    """
    rc = coords[rotor_atoms]
    rm = masses[rotor_atoms]
    rcom = com(rc,rm)
    out = {}
    v = rcom-coords[frame_atom]
    out['com-frame'] = (v/la.norm(v),rcom)
    v = coords[rotor_atoms[0]]-coords[frame_atom]
    out['bond'] = (v/la.norm(v),coords[rotor_atoms[0]].copy())
    if len(rotor_atoms) >= 3:
        I = calc_I(rc.copy(),rm)
        ev,evec = la.eigh(I)
        if len(rotor_atoms) >= 4:
            #unique axis: the eigenvalue farthest from the other two
            gaps = [abs(ev[i]-ev[(i+1)%3])+abs(ev[i]-ev[(i+2)%3]) for i in range(3)]
            d = evec[:,int(np.argmax(gaps))]
        else:
            d = evec[:,int(np.argmax(np.abs(evec.T @ out['com-frame'][0])))]
        if d @ out['com-frame'][0] < 0:
            d = -d
        out['principal'] = (d,rcom)
        cen = np.mean(rc[1:],axis=0)
        v = cen-rc[0]
        out['centroid'] = (v/la.norm(v),rc[0].copy())
    if len(rotor_atoms) >= 4:
        cen = np.mean(rc[1:],axis=0)
        _,_,vt = la.svd(rc[1:]-cen)
        d = vt[2]
        if d @ out['com-frame'][0] < 0:
            d = -d
        out['normal'] = (d,cen)
    return out


def rotor_kinetics(coords,masses,rotor_atoms,direction,point):
    """
    Exact rigid-rotation kinetic parameters for a rotor turning about a line.

    The rotor atoms rotate about the line (unit `direction` through `point`);
    frame atoms are fixed. The displacement per unit torsion angle is
    u_i = direction x (r_i - point) for rotor atoms and 0 otherwise; the
    center-of-mass drift sum(m u)/M is removed. coords must be principal-axis
    coordinates about the center of mass. Returns (I_alpha, L, rho, I_red):

      I_alpha = sum_i m_i |u_i|^2
      L       = sum_i m_i r_i x u_i        (torsion-generated angular momentum)
      rho     = I^-1 L
      I_red   = I_alpha - L.I^-1.L         (F = hbar^2/(2 I_red))

    For a symmetric top rotating about its symmetry axis through its center
    of mass, L = I_alpha*direction and these reduce to rho_g = lambda_g
    I_alpha/I_g and I_red = r*I_alpha.
    """
    u = np.zeros_like(coords)
    u[rotor_atoms] = np.cross(direction[None,:],coords[rotor_atoms]-point[None,:])
    u -= (masses @ u)/np.sum(masses)
    I = calc_I(coords.copy(),masses)
    i_alpha = np.sum(masses*np.einsum('ij,ij->i',u,u))
    L = np.sum(masses[:,None]*np.cross(coords,u),axis=0)
    rho = la.solve(I,L)
    i_red = i_alpha - L @ rho
    return i_alpha,L,rho,i_red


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
    
    df = pd.DataFrame(columns=['param','value','unit','comment'])
    name,a,m,c = readjmol(xyzfile,isotopes)
    if molname is not None:
        name = molname
    if bohr:
        c *= spc.physical_constants['Bohr radius'][0]*1e10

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


    df.loc[len(df)] = ['',name,'','']
    df.loc[len(df)] = ['A',rc[0],'MHz','PAM Rotational Constant']
    df.loc[len(df)] = ['B',rc[1],'MHz','PAM Rotational Constant']
    df.loc[len(df)] = ['C',rc[2],'MHz','PAM Rotational Constant']
    df.loc[len(df)] = ['A',rc[0]/29979.2458,'cm-1','PAM Rotational Constant']
    df.loc[len(df)] = ['B',rc[1]/29979.2458,'cm-1','PAM Rotational Constant']
    df.loc[len(df)] = ['C',rc[2]/29979.2458,'cm-1','PAM Rotational Constant']
    df.loc[len(df)] = ['Paa',(pmoi[1]+pmoi[2]-pmoi[0])/2,'amu A^2','PAM Second Moment']
    df.loc[len(df)] = ['Pbb',(pmoi[2]+pmoi[0]-pmoi[1])/2,'amu A^2','PAM Second Moment']
    df.loc[len(df)] = ['Pcc',(pmoi[0]+pmoi[1]-pmoi[2])/2,'amu A^2','PAM Second Moment']
    df.loc[len(df)] = ['Delta',pmoi[2]-pmoi[1]-pmoi[0],'amu A^2','PAM Inertial Defect']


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
        mina = np.min(pcoords[:,0])
        minb = np.min(pcoords[:,1])
        minc = np.min(pcoords[:,2])

        if not plot3d:
            a_text = 12-((np.max(pcoords[:,0])-mina)//3)
            b_text = 12-((np.max(pcoords[:,1])-minb)//3)
            c_text = 12-((np.max(pcoords[:,2])-minc)//3)
            fig0,ax0 = plt.subplots(figsize=(6*2,4*2),dpi=300)
            fig1,ax1 = plt.subplots(figsize=(6*2,4*2),dpi=300)
            fig2,ax2 = plt.subplots(figsize=(6*2,4*2),dpi=300)
            axes = [ax0,ax1,ax2]



            for i,(atom,(aa,bb,cc)) in enumerate(zip(a,pcoords[:])):
                ax0.add_patch(plt.Circle((aa,bb),atom.vdw/6,color=atom.color,ec='black',zorder=(cc+minc)+100))
                ax0.annotate(f'{atom.label}{i}',xy=(aa,bb),ha='center',va='center',zorder=(cc+minc)+100,fontsize=max(a_text,b_text))
                ax1.add_patch(plt.Circle((aa,cc),atom.vdw/6,color=atom.color,ec='black',zorder=-(bb+minb)+100))
                ax1.annotate(f'{atom.label}{i}',xy=(aa,cc),ha='center',va='center',zorder=-(bb+minb)+100,fontsize=max(a_text,c_text))
                ax2.add_patch(plt.Circle((bb,cc),atom.vdw/6,color=atom.color,ec='black',zorder=(aa+mina)+100))
                ax2.annotate(f'{atom.label}{i}',xy=(bb,cc),ha='center',va='center',zorder=(aa+mina)+100,fontsize=max(b_text,c_text))
            for i in range(len(a)):
                for j in range(i,len(a)):
                    if bond_matrix[i,j]:
                        aa1 = pcoords[i,0]
                        bb1 = pcoords[i,1]
                        cc1 = pcoords[i,2]
                        aa2 = pcoords[j,0]
                        bb2 = pcoords[j,1]
                        cc2 = pcoords[j,2]
                        ax0.plot([aa1,aa2],[bb1,bb2],color='black',zorder=min(cc1,cc2)+minc+99.9)
                        ax1.plot([aa1,aa2],[cc1,cc2],color='black',zorder=-(max(bb1,bb2)+minb)+99.9)
                        ax2.plot([bb1,bb2],[cc1,cc2],color='black',zorder=min(aa1,aa2)+mina+99.9)

            ax0.set_xlabel('a (A)',loc='right')
            ax0.set_ylabel('b (A)',loc='top')
            ax1.set_xlabel('a (A)',loc='right')
            ax1.set_ylabel('c (A)',loc='top')
            ax2.set_xlabel('b (A)',loc='right')
            ax2.set_ylabel('c (A)',loc='top')

            for ax in axes:
                ax.set_aspect('equal')
                ax.tick_params(axis='both',direction='inout',zorder=-1,grid_color='k',grid_alpha=0.3,grid_linestyle=':',grid_zorder=-1)
                ax.grid()
                ax.spines['left'].set_position('zero')
                ax.spines['left'].set_zorder(-1)
                ax.spines['bottom'].set_position('zero')
                ax.spines['bottom'].set_zorder(-1)
                ax.spines['right'].set_visible(False)
                ax.spines['top'].set_visible(False)
        else:
            a_text = 10-((np.max(pcoords[:,0])-mina)//2)
            b_text = 10-((np.max(pcoords[:,1])-minb)//2)
            c_text = 10-((np.max(pcoords[:,2])-minc)//2)
            fig0 = plt.Figure(figsize=(6*2,4*2),dpi=300)
            fig1 = plt.Figure(figsize=(6*2,4*2),dpi=300)
            fig2 = plt.Figure(figsize=(6*2,4*2),dpi=300)

            ax0 = fig0.add_subplot(projection='3d')
            ax1 = fig1.add_subplot(projection='3d')
            ax2 = fig2.add_subplot(projection='3d')
            axes = [ax0,ax1,ax2]

            u = np.linspace(0,2*np.pi,100)
            v = np.linspace(0,np.pi,100)
            for j,ax in enumerate(axes):
                ax.computed_zorder=False
                for i,(atom,coords) in enumerate(zip(a,pcoords[:])):
                    rotation = R.from_rotvec([90,0,0],degrees=True)
                    if j==1:
                        rotation = R.from_rotvec([0,0,0],degrees=True)
                    elif j == 2:
                        rotation = R.from_rotvec([0,0,-90],degrees=True)
                    (xx,yy,zz) = rotation.apply(coords)
                    x = atom.vdw/6*np.outer(np.cos(u),np.sin(v))+xx
                    y = atom.vdw/6*np.outer(np.sin(u),np.sin(v))+yy
                    z = atom.vdw/6*np.outer(np.ones(np.size(u)),np.cos(v))+zz
                    ax.plot_surface(x,y,z,color=atom.color,zorder=-yy)
                    ax.text(xx,
                            yy,
                            zz,f'{atom.label}{i}',ha='center',va='center',zorder=-yy+atom.vdw/6+0.01,fontsize=min(a_text,min(b_text,c_text)))
                for i in range(len(a)):
                    for k in range(i+1,len(a)):
                        if bond_matrix[i,k]:
                            cc1 = pcoords[i,:]
                            cc2 = pcoords[k,:]
                            bl = distance_matrix[i,k]
                            bond = np.linspace(0,bl,100)
                            radius = 0.05
                            (xx1,yy1,zz1) = rotation.apply(cc1)
                            (xx2,yy2,zz2) = rotation.apply(cc2)
                            tt,z = np.meshgrid(u,bond)
                            x = radius*np.cos(tt)
                            y = radius*np.sin(tt)
                            xyz = np.asarray([np.ravel(x),np.ravel(y),np.ravel(z)])
                            theta = np.arccos((zz2-zz1)/bl)
                            phi = np.arctan2((yy2-yy1),(xx2-xx1))
                            xyz = rz(phi) @ ry(theta) @ xyz
                            x = xyz[0,:].reshape(100,100) + xx1
                            y = xyz[1,:].reshape(100,100) + yy1
                            z = xyz[2,:].reshape(100,100) + zz1
                            if yy1 >= yy2:
                                zorder = yy1 + a[i].vdw/6 + .05
                            else:
                                zorder = yy2 + a[k].vdw/6 + 0.05
                            ax.plot_surface(x,y,z,color='#dddddd',zorder=-zorder)
                ax.set_aspect('equal')
                ax.set_axis_off()
                xmin,xmax = ax.get_xlim()
                ymin,ymax = ax.get_ylim()
                zmin,zmax = ax.get_zlim()
                ax.plot(np.linspace(xmin,xmax,50),np.zeros(50),np.zeros(50),color='#00000088',zorder=-1000,lw=0.5)
                ax.plot(np.zeros(50),np.linspace(ymin,ymax,50),np.zeros(50),color='#00000088',zorder=-1000,lw=0.5)
                ax.plot(np.zeros(50),np.zeros(50),np.linspace(zmin,zmax,50),color='#00000088',zorder=-1000,lw=0.5)
                
                if(j==0):
                    ax.text(xmax,.02*ymax,0.02*zmax,'a')
                    ax.text(.02*xmax,-ymax,-0.02*zmax,'c')
                    ax.text(.02*xmax,.02*ymax,zmax,'b')
                elif(j==1):
                    ax.text(xmax,.02*ymax,0.02*zmax,'a')
                    ax.text(.02*xmax,ymax,0.02*zmax,'b')
                    ax.text(.02*xmax,.02*ymax,zmax,'c')
                elif(j==2):
                    ax.text(xmax,.02*ymax,0.02*zmax,'b')
                    ax.text(.02*xmax,-ymax,0.02*zmax,'a')
                    ax.text(.02*xmax,.02*ymax,zmax,'c')

                ax.set_xlim(xmin/1.25,xmax/1.25)
                ax.set_ylim(ymin/1.25,ymax/1.25)
                ax.set_zlim(zmin/1.25,zmax/1.25)
                ax.view_init(elev=20,roll=0,azim=-80)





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

        if len(rotor_atoms) < 2:
            raise ValueError(f'A rotor needs at least 2 atoms; got {[ x.symbol+str(int(i)) for x,i in zip(a[rotor_atoms],rotor_atoms)]}')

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
        #exactly one bond may join the rotor to the frame: a rotor missing atoms,
        #closed into a ring, or attached twice has no single torsional axis
        frame_bonds = [(int(r),int(f)) for r in rotor_atoms for f in other_idx if conn[r,f]]
        if len(frame_bonds) != 1:
            pairs = ', '.join(f'{a[r].symbol}{r}-{a[f].symbol}{f}' for r,f in frame_bonds)
            raise ValueError(f'The rotor must be bonded to the frame by exactly one bond, from the first rotor atom; '
                             f'found {len(frame_bonds)} (rotor atom-frame atom): {pairs}. '
                             f'Check that the rotor atom list is complete and not part of a ring.')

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

        #a linear (or nearly linear) group has no atom off the axis to turn; a bent C#N or C#CH
        #that an optimization leaves a degree or two off the line has a small but nonzero moment,
        #so the I_alpha floor below cannot catch it. The smallest real top has an atom 0.5 A or
        #more off the axis (the hydroxyl hydrogen)
        rel = pcoords[rotor_atoms]-axis_point
        offset = la.norm(rel-np.outer(rel @ rotor_axis,rotor_axis),axis=1)
        if offset.max() < 0.15:
            raise ValueError(f'Every rotor atom lies within 0.15 A of the rotor axis (largest offset '
                             f'{offset.max():.3f} A); a linear or nearly linear group such as C#N or C#CH '
                             'cannot be an internal rotor.')

        #exact rigid-rotation kinetics about the chosen line (see rotor_kinetics)
        i_alpha,L_tors,rho,i_red = rotor_kinetics(pcoords,m,rotor_atoms,rotor_axis,axis_point)
        rho = np.where(np.abs(rho) < 1e-12, 0.0, rho)
        #a top whose atoms all lie on the axis (C#N, C#CH) has only round-off inertia about it,
        #which the relative I_red test below cannot catch; the smallest real top (the phenol
        #hydroxyl) has about 0.8 amu A^2
        if not i_alpha >= 1e-3:
            raise ValueError(f'The rotor has no moment of inertia about the rotor axis (I_alpha = {i_alpha:.3g} '
                             'amu A^2, below 0.001); a linear group such as C#N or C#CH cannot be an internal rotor.')
        F0 = amuMHz/i_alpha
        r = i_red/i_alpha
        F = amuMHz/i_red
        if r < 1e-3:
            raise ValueError(f'Degenerate rotor kinetics: I_red/I_alpha = {r:.3e} < 1e-3 for rotor atoms '
                             f'{[ x.symbol+str(int(i)) for x,i in zip(a[rotor_atoms],rotor_atoms)]}; '
                             f'the rotor lies along the molecular axis, so the torsion is not defined.')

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
        ram_rot = R.from_matrix(ram_rot_matrix)
        inv_rot = R.from_matrix(inv_rot_matrix)
        
        # ram_rc = ram_rot.apply(np.eye(3)*rc)
        ram_rc = inv_rot_matrix @ np.eye(3)*rc @ ram_rot_matrix


        df.loc[len(df)] = ['Rotor',rotor_atoms,'index','Atoms in rotor']
        # df.loc[len(df)] = ['A (rotor)',crc[0],'MHz','Rotational Constant of Rotor Atoms']
        # df.loc[len(df)] = ['B (rotor)',crc[1],'MHz','Rotational Constant of Rotor Atoms']
        df.loc[len(df)] = ['F0',F0,'MHz','CAM Rotor Rotational Constant']
        df.loc[len(df)] = ['F0',F0/1000.0,'GHz','CAM Rotor Rotational Constant (XIAM)']
        # df.loc[len(df)] = ['A (rotor)',crc[0]/29979.2458,'cm-1','Rotational Constant of Rotor Atoms']
        # df.loc[len(df)] = ['B (rotor)',crc[1]/29979.2458,'cm-1','Rotational Constant of Rotor Atoms']
        df.loc[len(df)] = ['F0',F0/29979.2458,'cm-1','CAM Rotor Rotational Constant']
        df.loc[len(df)] = ['I_alpha',i_alpha,'amu A^2','Rotor Moment of Inertia about the rotor axis']
        df.loc[len(df)] = ['Rotor axis',rotor_axis_def,'','Rotor axis definition']
        for k,v in axis_angles.items():
            df.loc[len(df)] = [f'angle({k})',v,'deg',f'Angle between {rotor_axis_def} and {k} rotor axes']
        df.loc[len(df)] = ['lambda_a',rotor_axis[0],'','Direction Cosine of Rotor']
        df.loc[len(df)] = ['lambda_b',rotor_axis[1],'','Direction Cosine of Rotor']
        df.loc[len(df)] = ['lambda_c',rotor_axis[2],'','Direction Cosine of Rotor']
        df.loc[len(df)] = ['rho_a',rho[0],'','Component of rho Axis']
        df.loc[len(df)] = ['rho_b',rho[1],'','Component of rho Axis']
        df.loc[len(df)] = ['rho_c',rho[2],'','Component of rho Axis']
        df.loc[len(df)] = ['r',r,'','r Parameter for F Calculation' ]
        df.loc[len(df)] = ['rho',np.sqrt(np.sum(rho**2)),'','Magnitude of rho Vector']
        df.loc[len(df)] = ['F',F,'MHz','RAM Torsion-Rotational Constant']
        df.loc[len(df)] = ['F (XIAM model)',F_sym,'MHz','F0/r with rho parallel to lambda_g*I_alpha/I_g (as XIAM)']
        df.loc[len(df)] = ['rho model angle',rho_model_angle,'deg','Angle between exact rho and the XIAM-model rho']
        df.loc[len(df)] = ['A_ram',np.abs(ram_rc[0,0]),'MHz','RAM Rotational Constant']
        df.loc[len(df)] = ['B_ram',np.abs(ram_rc[1,1]),'MHz','RAM Rotational Constant']
        df.loc[len(df)] = ['C_ram',np.abs(ram_rc[2,2]),'MHz','RAM Rotational Constant']
        df.loc[len(df)] = ['D_ab',(ram_rc[0,1]+ram_rc[1,0])/2,'MHz','RAM Off-Diagonal Rotational Constant']
        df.loc[len(df)] = ['D_bc',(ram_rc[1,2]+ram_rc[2,1])/2,'MHz','RAM Off-Diagonal Rotational Constant']
        df.loc[len(df)] = ['D_ac',(ram_rc[0,2]+ram_rc[2,0])/2,'MHz','RAM Off-Diagonal Rotational Constant']
        df.loc[len(df)] = ['F',F/29979.2458,'cm-1','RAM Torsion-Rotational Constant']
        df.loc[len(df)] = ['A_ram',np.abs(ram_rc[0,0])/29979.2458,'cm-1','RAM Rotational Constant']
        df.loc[len(df)] = ['B_ram',np.abs(ram_rc[1,1])/29979.2458,'cm-1','RAM Rotational Constant']
        df.loc[len(df)] = ['C_ram',np.abs(ram_rc[2,2])/29979.2458,'cm-1','RAM Rotational Constant']
        df.loc[len(df)] = ['D_ab',(ram_rc[0,1]+ram_rc[1,0])/2/29979.2458,'cm-1','RAM Off-Diagonal Rotational Constant']
        df.loc[len(df)] = ['D_bc',(ram_rc[1,2]+ram_rc[2,1])/2/29979.2458,'cm-1','RAM Off-Diagonal Rotational Constant']
        df.loc[len(df)] = ['D_ac',(ram_rc[0,2]+ram_rc[2,0])/2/29979.2458,'cm-1','RAM Off-Diagonal Rotational Constant']

        reps = { 'Ir' : [1,2,0], 'IIr' : [2,0,1], 'IIIr' : [0,1,2], 'Il' : [2,1,0], 'IIl' : [0,2,1], 'IIIl' : [1,0,2] }

        for rep,ax in reps.items():
            XYZ_rep = rc[ax]
            BJ = (XYZ_rep[0]+XYZ_rep[1])/2.
            BK = XYZ_rep[2]-BJ
            Bm = (XYZ_rep[0]-XYZ_rep[1])/2.
            rho_rep = rho_sym[ax] #XIAM model rho; [0] = rho_a, 1=b, 2=c
            lambda_rep = rotor_axis[ax] 
            delta,epsilon,beta,gamma = xiam_angles(lambda_rep,rho_rep)

            df.loc[len(df)] = [f'BJ{rep}',BJ/1000.,'GHz',f'XIAM (Bx+By)/2 ({rep} representation)']
            df.loc[len(df)] = [f'BK{rep}',BK/1000.,'GHz',f'XIAM Bz-(Bx+By)/2 ({rep} representation)']
            df.loc[len(df)] = [f'B-{rep}',Bm/1000.,'GHz',f'XIAM (Bx-By)/2 ({rep} representation)']
            df.loc[len(df)] = [f'd{rep}',delta,'rad',f'CAM delta angle ({rep} representation)']
            df.loc[len(df)] = [f'e{rep}',epsilon,'rad',f'CAM epsilon angle ({rep} representation)']
            df.loc[len(df)] = [f'b{rep}',beta,'rad',f'CAM beta angle ({rep} representation)']
            df.loc[len(df)] = [f'g{rep}',gamma,'rad',f'CAM gamma angle ({rep} representation)']
            df.loc[len(df)] = [f'BJ{rep}',BJ/29979.2458,'cm-1',f'XIAM (Bx+By)/2 ({rep} representation)']
            df.loc[len(df)] = [f'BK{rep}',BK/29979.2458,'cm-1',f'XIAM Bz-(Bx+By)/2 ({rep} representation)']
            df.loc[len(df)] = [f'B-{rep}',Bm/29979.2458,'cm-1',f'XIAM (Bx-By)/2 ({rep} representation)']
            df.loc[len(df)] = [f'd{rep}',delta*180/np.pi,'deg',f'CAM delta angle ({rep} representation)']
            df.loc[len(df)] = [f'e{rep}',epsilon*180/np.pi,'deg',f'CAM epsilon angle ({rep} representation)']
            df.loc[len(df)] = [f'b{rep}',beta*180/np.pi,'deg',f'CAM beta angle ({rep} representation)']
            df.loc[len(df)] = [f'g{rep}',gamma*180/np.pi,'deg',f'CAM gamma angle ({rep} representation)']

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
            rm = ram_rot.as_matrix()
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
            mins = [mina,minb,minc]
            if not plot3d:
                for ax,i1,i2,i3 in zip(axes,[0,0,1],[1,2,2],[2,1,0]):
                    xmin,xmax = ax.get_xlim()
                    ymin,ymax = ax.get_ylim()
                    mm = rho_norm[i2]/rho_norm[i1]
                    ax.plot([xmin,xmax],[mm*xmin,mm*xmax],color='red',label=r'$\rho$',zorder=mins[i3]+99.9)
                    mx0 = axis_point[i1]
                    my0 = axis_point[i2]
                    mslope = (rotor_axis[i2]/rotor_axis[i1])
                    ax.plot([xmin,xmax],[mslope*(xmin-mx0)+my0,mslope*(xmax-mx0)+my0],color='blue',zorder=mins[i3]+99.9,label='Rotor axis')
                    ax.set_xlim(xmin,xmax)
                    ax.set_ylim(ymin,ymax)
                    ax.legend(frameon=False,loc='upper left',bbox_to_anchor=(1.0,1.0))
            else:
                for j,ax in enumerate(axes):
                    sf = max(xmax,max(ymax,zmax))
                    rotation = R.from_rotvec([90,0,0],degrees=True)
                    if j==1:
                        rotation = R.from_rotvec([0,0,0],degrees=True)
                    elif j == 2:
                        rotation = R.from_rotvec([0,0,-90],degrees=True)
                    rho_r = rotation.apply(rho_norm)
                    rotor_r = rotation.apply(rotor_axis)
                    rotor_com = rotation.apply(axis_point)
                    xx = np.linspace(-10*sf*rho_r[0],10*sf*rho_r[0],100)
                    yy = np.linspace(-10*sf*rho_r[1],10*sf*rho_r[1],100)
                    zz = np.linspace(-10*sf*rho_r[2],10*sf*rho_r[2],100)
                    ax.plot(xx,yy,zz,color='red',zorder=-1000,label=r'$\rho$')
                    xx = np.linspace(-10*sf*rotor_r[0]+rotor_com[0],10*sf*rotor_r[0]+rotor_com[0],100)
                    yy = np.linspace(-10*sf*rotor_r[1]+rotor_com[1],10*sf*rotor_r[1]+rotor_com[1],100)
                    zz = np.linspace(-10*sf*rotor_r[2]+rotor_com[2],10*sf*rotor_r[2]+rotor_com[2],100)
                    ax.plot(xx,yy,zz,color='blue',zorder=-1000,label=r'Rotor axis')

                    ax.legend(frameon=False,loc='upper left',bbox_to_anchor=(1.0,1.0))



    for i,x in enumerate(a):
        df.loc[len(df)] = [f'{x.symbol}{i}',x.mass,'amu',f'{pcoords[i,0]:.8f},{pcoords[i,1]:.8f},{pcoords[i,2]:.8f}']

    df.loc[len(df)] = ['f_a',abundance,'','Fractional abundance of this isotopologue']
    
    if outfile is None:
        outfile = str(Path(xyzfile).with_suffix(''))+"-moments.csv"
    
    if not noplots:
        if plotfile is None:
            plotfile = str(Path(xyzfile).with_suffix(''))
        fig0.savefig(plotfile+"-ab.png",bbox_inches='tight')
        fig1.savefig(plotfile+"-ac.png",bbox_inches='tight')
        fig2.savefig(plotfile+"-bc.png",bbox_inches='tight')
        
    if not nooutfile:
        df.to_csv(outfile,index=False)
    if not noplots:
        return df,[fig0,fig1,fig2],[ax0,ax1,ax2]
    else:
        return df,[],[]
        
    
    
    
elements = {'H': {'default': 1,
  'vdw': 1.1,
  'isotopes': {1: {'mass': 1.007825031898, 'abundance': 99.9855},
   2: {'mass': 2.014101777844, 'abundance': 0.0145},
   3: {'mass': 3.01604928132, 'abundance': None},
   4: {'mass': 4.026431867, 'abundance': None},
   5: {'mass': 5.035311492, 'abundance': None},
   6: {'mass': 6.044955437, 'abundance': None},
   7: {'mass': 7.052749, 'abundance': None}},
  'color': '#FFFFFF'},
 'He': {'default': 4,
  'vdw': 1.4,
  'isotopes': {3: {'mass': 3.01602932197, 'abundance': 0.0002},
   4: {'mass': 4.00260325413, 'abundance': 99.9998},
   5: {'mass': 5.012057224, 'abundance': None},
   6: {'mass': 6.018885889, 'abundance': None},
   7: {'mass': 7.027990652, 'abundance': None},
   8: {'mass': 8.033934388, 'abundance': None},
   9: {'mass': 9.043946414, 'abundance': None},
   10: {'mass': 10.052815306, 'abundance': None}},
  'color': '#D9FFFF'},
 'Li': {'default': 7,
  'vdw': 1.82,
  'isotopes': {3: {'mass': 3.030775, 'abundance': None},
   4: {'mass': 4.027185561, 'abundance': None},
   5: {'mass': 5.0125378, 'abundance': None},
   6: {'mass': 6.01512288742, 'abundance': 4.85},
   7: {'mass': 7.01600343426, 'abundance': 95.15},
   8: {'mass': 8.022486244, 'abundance': None},
   9: {'mass': 9.026790191, 'abundance': None},
   10: {'mass': 10.035483453, 'abundance': None},
   11: {'mass': 11.043723581, 'abundance': None},
   12: {'mass': 12.052613942, 'abundance': None},
   13: {'mass': 13.061171503, 'abundance': None}},
  'color': '#CC80FF'},
 'Be': {'default': 9,
  'vdw': 1.53,
  'isotopes': {5: {'mass': 5.03987, 'abundance': None},
   6: {'mass': 6.019726409, 'abundance': None},
   7: {'mass': 7.016928714, 'abundance': None},
   8: {'mass': 8.005305102, 'abundance': None},
   9: {'mass': 9.012183062, 'abundance': 100.0},
   10: {'mass': 10.013534692, 'abundance': None},
   11: {'mass': 11.02166108, 'abundance': None},
   12: {'mass': 12.026922082, 'abundance': None},
   13: {'mass': 13.036134506, 'abundance': None},
   14: {'mass': 14.04289292, 'abundance': None},
   15: {'mass': 15.053490215, 'abundance': None},
   16: {'mass': 16.061672036, 'abundance': None}},
  'color': '#C2FF00'},
 'B': {'default': 11,
  'vdw': 1.92,
  'isotopes': {6: {'mass': 6.0508, 'abundance': None},
   7: {'mass': 7.029712, 'abundance': None},
   8: {'mass': 8.024607315, 'abundance': None},
   9: {'mass': 9.013329645, 'abundance': None},
   10: {'mass': 10.012936862, 'abundance': 19.65},
   11: {'mass': 11.009305166, 'abundance': 80.35},
   12: {'mass': 12.014352638, 'abundance': None},
   13: {'mass': 13.017779981, 'abundance': None},
   14: {'mass': 14.02540401, 'abundance': None},
   15: {'mass': 15.031087023, 'abundance': None},
   16: {'mass': 16.039841045, 'abundance': None},
   17: {'mass': 17.046931399, 'abundance': None},
   18: {'mass': 18.055601683, 'abundance': None},
   19: {'mass': 19.064166, 'abundance': None},
   20: {'mass': 20.074505644, 'abundance': None},
   21: {'mass': 21.084147485, 'abundance': None}},
  'color': '#FFB5B5'},
 'C': {'default': 12,
  'vdw': 1.7,
  'isotopes': {8: {'mass': 8.037643039, 'abundance': None},
   9: {'mass': 9.031037202, 'abundance': None},
   10: {'mass': 10.016853217, 'abundance': None},
   11: {'mass': 11.011432597, 'abundance': None},
   12: {'mass': 12.0, 'abundance': 98.94},
   13: {'mass': 13.00335483534, 'abundance': 1.06},
   14: {'mass': 14.00324198862, 'abundance': None},
   15: {'mass': 15.010599256, 'abundance': None},
   16: {'mass': 16.014701255, 'abundance': None},
   17: {'mass': 17.02257865, 'abundance': None},
   18: {'mass': 18.02675193, 'abundance': None},
   19: {'mass': 19.034797594, 'abundance': None},
   20: {'mass': 20.040261732, 'abundance': None},
   21: {'mass': 21.049, 'abundance': None},
   22: {'mass': 22.05755399, 'abundance': None},
   23: {'mass': 23.06889, 'abundance': None}},
  'color': '#909090'},
 'N': {'default': 14,
  'vdw': 1.55,
  'isotopes': {10: {'mass': 10.04165354, 'abundance': None},
   11: {'mass': 11.026157593, 'abundance': None},
   12: {'mass': 12.01861318, 'abundance': None},
   13: {'mass': 13.005738609, 'abundance': None},
   14: {'mass': 14.00307400425, 'abundance': 99.6205},
   15: {'mass': 15.00010889827, 'abundance': 0.3795},
   16: {'mass': 16.006101925, 'abundance': None},
   17: {'mass': 17.008448876, 'abundance': None},
   18: {'mass': 18.014077563, 'abundance': None},
   19: {'mass': 19.017022389, 'abundance': None},
   20: {'mass': 20.023367295, 'abundance': None},
   21: {'mass': 21.027087573, 'abundance': None},
   22: {'mass': 22.034100918, 'abundance': None},
   23: {'mass': 23.039421, 'abundance': None},
   24: {'mass': 24.05039, 'abundance': None},
   25: {'mass': 25.0601, 'abundance': None}},
  'color': '#3050F8'},
 'O': {'default': 16,
  'vdw': 1.52,
  'isotopes': {11: {'mass': 11.051249828, 'abundance': None},
   12: {'mass': 12.034367726, 'abundance': None},
   13: {'mass': 13.024815435, 'abundance': None},
   14: {'mass': 14.008596706, 'abundance': None},
   15: {'mass': 15.003065636, 'abundance': None},
   16: {'mass': 15.99491461926, 'abundance': 99.757},
   17: {'mass': 16.99913175595, 'abundance': 0.03835},
   18: {'mass': 17.99915961214, 'abundance': 0.2045},
   19: {'mass': 19.003577969, 'abundance': None},
   20: {'mass': 20.004075357, 'abundance': None},
   21: {'mass': 21.008654948, 'abundance': None},
   22: {'mass': 22.009965744, 'abundance': None},
   23: {'mass': 23.015696686, 'abundance': None},
   24: {'mass': 24.019861, 'abundance': None},
   25: {'mass': 25.029338919, 'abundance': None},
   26: {'mass': 26.037210155, 'abundance': None},
   27: {'mass': 27.047955, 'abundance': None},
   28: {'mass': 28.05591, 'abundance': None}},
  'color': '#FF0D0D'},
 'F': {'default': 19,
  'vdw': 1.47,
  'isotopes': {13: {'mass': 13.045121, 'abundance': None},
   14: {'mass': 14.034315196, 'abundance': None},
   15: {'mass': 15.017785139, 'abundance': None},
   16: {'mass': 16.011460278, 'abundance': None},
   17: {'mass': 17.002095237, 'abundance': None},
   18: {'mass': 18.000937324, 'abundance': None},
   19: {'mass': 18.99840316207, 'abundance': 100.0},
   20: {'mass': 19.999981252, 'abundance': None},
   21: {'mass': 20.999948893, 'abundance': None},
   22: {'mass': 22.002998812, 'abundance': None},
   23: {'mass': 23.003526875, 'abundance': None},
   24: {'mass': 24.00809937, 'abundance': None},
   25: {'mass': 25.012167727, 'abundance': None},
   26: {'mass': 26.020048065, 'abundance': None},
   27: {'mass': 27.026981897, 'abundance': None},
   28: {'mass': 28.035860448, 'abundance': None},
   29: {'mass': 29.043103, 'abundance': None},
   30: {'mass': 30.052561, 'abundance': None},
   31: {'mass': 31.061023, 'abundance': None}},
  'color': '#90E050'},
 'Ne': {'default': 20,
  'vdw': 1.54,
  'isotopes': {15: {'mass': 15.043172977, 'abundance': None},
   16: {'mass': 16.02575086, 'abundance': None},
   17: {'mass': 17.017713962, 'abundance': None},
   18: {'mass': 18.005708696, 'abundance': None},
   19: {'mass': 19.001880906, 'abundance': None},
   20: {'mass': 19.99244017525, 'abundance': 90.48},
   21: {'mass': 20.993846685, 'abundance': 0.27},
   22: {'mass': 21.991385113, 'abundance': 9.25},
   23: {'mass': 22.994466905, 'abundance': None},
   24: {'mass': 23.993610649, 'abundance': None},
   25: {'mass': 24.997814797, 'abundance': None},
   26: {'mass': 26.000516496, 'abundance': None},
   27: {'mass': 27.007569462, 'abundance': None},
   28: {'mass': 28.012130767, 'abundance': None},
   29: {'mass': 29.019753, 'abundance': None},
   30: {'mass': 30.024992235, 'abundance': None},
   31: {'mass': 31.033474816, 'abundance': None},
   32: {'mass': 32.03972, 'abundance': None},
   33: {'mass': 33.049523, 'abundance': None},
   34: {'mass': 34.056728, 'abundance': None}},
  'color': '#B3E3F5'},
 'Na': {'default': 23,
  'vdw': 2.27,
  'isotopes': {17: {'mass': 17.037273, 'abundance': None},
   18: {'mass': 18.026879388, 'abundance': None},
   19: {'mass': 19.013880264, 'abundance': None},
   20: {'mass': 20.007354301, 'abundance': None},
   21: {'mass': 20.997654459, 'abundance': None},
   22: {'mass': 21.994437547, 'abundance': None},
   23: {'mass': 22.98976928195, 'abundance': 100.0},
   24: {'mass': 23.990963012, 'abundance': None},
   25: {'mass': 24.989953974, 'abundance': None},
   26: {'mass': 25.992634649, 'abundance': None},
   27: {'mass': 26.994076408, 'abundance': None},
   28: {'mass': 27.998939, 'abundance': None},
   29: {'mass': 29.002877091, 'abundance': None},
   30: {'mass': 30.009097931, 'abundance': None},
   31: {'mass': 31.013146654, 'abundance': None},
   32: {'mass': 32.020011024, 'abundance': None},
   33: {'mass': 33.025529, 'abundance': None},
   34: {'mass': 34.03401, 'abundance': None},
   35: {'mass': 35.040614, 'abundance': None},
   36: {'mass': 36.049279, 'abundance': None},
   37: {'mass': 37.057042, 'abundance': None},
   38: {'mass': 38.066458, 'abundance': None},
   39: {'mass': 39.075123, 'abundance': None}},
  'color': '#AB5CF2'},
 'Mg': {'default': 24,
  'vdw': 1.73,
  'isotopes': {19: {'mass': 19.03417992, 'abundance': None},
   20: {'mass': 20.018763075, 'abundance': None},
   21: {'mass': 21.011705764, 'abundance': None},
   22: {'mass': 21.999570597, 'abundance': None},
   23: {'mass': 22.994123768, 'abundance': None},
   24: {'mass': 23.985041689, 'abundance': 78.965},
   25: {'mass': 24.985836966, 'abundance': 10.011},
   26: {'mass': 25.982592972, 'abundance': 11.025},
   27: {'mass': 26.984340647, 'abundance': None},
   28: {'mass': 27.983875426, 'abundance': None},
   29: {'mass': 28.988607163, 'abundance': None},
   30: {'mass': 29.990465454, 'abundance': None},
   31: {'mass': 30.996648232, 'abundance': None},
   32: {'mass': 31.999110138, 'abundance': None},
   33: {'mass': 33.005327862, 'abundance': None},
   34: {'mass': 34.008935455, 'abundance': None},
   35: {'mass': 35.01679, 'abundance': None},
   36: {'mass': 36.021879, 'abundance': None},
   37: {'mass': 37.030286265, 'abundance': None},
   38: {'mass': 38.03658, 'abundance': None},
   39: {'mass': 39.045921, 'abundance': None},
   40: {'mass': 40.053194, 'abundance': None},
   41: {'mass': 41.062373, 'abundance': None}},
  'color': '#8AFF00'},
 'Al': {'default': 27,
  'vdw': 1.84,
  'isotopes': {21: {'mass': 21.029082, 'abundance': None},
   22: {'mass': 22.01954, 'abundance': None},
   23: {'mass': 23.007244351, 'abundance': None},
   24: {'mass': 23.999947598, 'abundance': None},
   25: {'mass': 24.990428308, 'abundance': None},
   26: {'mass': 25.986891876, 'abundance': None},
   27: {'mass': 26.981538408, 'abundance': 100.0},
   28: {'mass': 27.981910009, 'abundance': None},
   29: {'mass': 28.980453164, 'abundance': None},
   30: {'mass': 29.982969171, 'abundance': None},
   31: {'mass': 30.983949754, 'abundance': None},
   32: {'mass': 31.988084338, 'abundance': None},
   33: {'mass': 32.990877685, 'abundance': None},
   34: {'mass': 33.996781924, 'abundance': None},
   35: {'mass': 34.999759816, 'abundance': None},
   36: {'mass': 36.006388, 'abundance': None},
   37: {'mass': 37.010531, 'abundance': None},
   38: {'mass': 38.017681, 'abundance': None},
   39: {'mass': 39.02307, 'abundance': None},
   40: {'mass': 40.03094, 'abundance': None},
   41: {'mass': 41.037134, 'abundance': None},
   42: {'mass': 42.045078, 'abundance': None},
   43: {'mass': 43.05182, 'abundance': None}},
  'color': '#BFA6A6'},
 'Si': {'default': 28,
  'vdw': 2.1,
  'isotopes': {22: {'mass': 22.036114, 'abundance': None},
   23: {'mass': 23.025711, 'abundance': None},
   24: {'mass': 24.01153543, 'abundance': None},
   25: {'mass': 25.004108798, 'abundance': None},
   26: {'mass': 25.992333818, 'abundance': None},
   27: {'mass': 26.986704687, 'abundance': None},
   28: {'mass': 27.97692653442, 'abundance': 92.2545},
   29: {'mass': 28.97649466434, 'abundance': 4.672},
   30: {'mass': 29.973770137, 'abundance': 3.0735},
   31: {'mass': 30.975363196, 'abundance': None},
   32: {'mass': 31.974151538, 'abundance': None},
   33: {'mass': 32.977976964, 'abundance': None},
   34: {'mass': 33.978538045, 'abundance': None},
   35: {'mass': 34.984550111, 'abundance': None},
   36: {'mass': 35.986649271, 'abundance': None},
   37: {'mass': 36.992945191, 'abundance': None},
   38: {'mass': 37.995523, 'abundance': None},
   39: {'mass': 39.002491, 'abundance': None},
   40: {'mass': 40.006083641, 'abundance': None},
   41: {'mass': 41.014171, 'abundance': None},
   42: {'mass': 42.018078, 'abundance': None},
   43: {'mass': 43.026119, 'abundance': None},
   44: {'mass': 44.031466, 'abundance': None},
   45: {'mass': 45.039818, 'abundance': None}},
  'color': '#F0C8A0'},
 'P': {'default': 31,
  'vdw': 1.8,
  'isotopes': {24: {'mass': 24.036522, 'abundance': None},
   25: {'mass': 25.021675, 'abundance': None},
   26: {'mass': 26.01178, 'abundance': None},
   27: {'mass': 26.999292499, 'abundance': None},
   28: {'mass': 27.99232646, 'abundance': None},
   29: {'mass': 28.981800368, 'abundance': None},
   30: {'mass': 29.97831349, 'abundance': None},
   31: {'mass': 30.97376199768, 'abundance': 100.0},
   32: {'mass': 31.973907643, 'abundance': None},
   33: {'mass': 32.971725692, 'abundance': None},
   34: {'mass': 33.973645886, 'abundance': None},
   35: {'mass': 34.973314045, 'abundance': None},
   36: {'mass': 35.97825961, 'abundance': None},
   37: {'mass': 36.979606942, 'abundance': None},
   38: {'mass': 37.984303105, 'abundance': None},
   39: {'mass': 38.986285865, 'abundance': None},
   40: {'mass': 39.991262221, 'abundance': None},
   41: {'mass': 40.994654, 'abundance': None},
   42: {'mass': 42.00117214, 'abundance': None},
   43: {'mass': 43.005411, 'abundance': None},
   44: {'mass': 44.011927, 'abundance': None},
   45: {'mass': 45.017134, 'abundance': None},
   46: {'mass': 46.02452, 'abundance': None},
   47: {'mass': 47.030929, 'abundance': None}},
  'color': '#FF8000'},
 'S': {'default': 32,
  'vdw': 1.8,
  'isotopes': {26: {'mass': 26.029716, 'abundance': None},
   27: {'mass': 27.018777, 'abundance': None},
   28: {'mass': 28.004372762, 'abundance': None},
   29: {'mass': 28.996678, 'abundance': None},
   30: {'mass': 29.98490677, 'abundance': None},
   31: {'mass': 30.979557002, 'abundance': None},
   32: {'mass': 31.97207117354, 'abundance': 94.85},
   33: {'mass': 32.97145890862, 'abundance': 0.763},
   34: {'mass': 33.967867011, 'abundance': 4.365},
   35: {'mass': 34.969032321, 'abundance': None},
   36: {'mass': 35.967080692, 'abundance': 0.0158},
   37: {'mass': 36.9711255, 'abundance': None},
   38: {'mass': 37.9711633, 'abundance': None},
   39: {'mass': 38.97513385, 'abundance': None},
   40: {'mass': 39.975482561, 'abundance': None},
   41: {'mass': 40.979593451, 'abundance': None},
   42: {'mass': 41.9810651, 'abundance': None},
   43: {'mass': 42.986907635, 'abundance': None},
   44: {'mass': 43.990118846, 'abundance': None},
   45: {'mass': 44.996414, 'abundance': None},
   46: {'mass': 46.000687, 'abundance': None},
   47: {'mass': 47.00773, 'abundance': None},
   48: {'mass': 48.013301, 'abundance': None},
   49: {'mass': 49.021891, 'abundance': None}},
  'color': '#FFFF30'},
 'Cl': {'default': 35,
  'vdw': 1.75,
  'isotopes': {28: {'mass': 28.030349, 'abundance': None},
   29: {'mass': 29.015053, 'abundance': None},
   30: {'mass': 30.005018333, 'abundance': None},
   31: {'mass': 30.992448097, 'abundance': None},
   32: {'mass': 31.985684605, 'abundance': None},
   33: {'mass': 32.977451988, 'abundance': None},
   34: {'mass': 33.97376249, 'abundance': None},
   35: {'mass': 34.968852694, 'abundance': 75.8},
   36: {'mass': 35.968306822, 'abundance': None},
   37: {'mass': 36.965902573, 'abundance': 24.2},
   38: {'mass': 37.968010408, 'abundance': None},
   39: {'mass': 38.968008151, 'abundance': None},
   40: {'mass': 39.970415466, 'abundance': None},
   41: {'mass': 40.970684525, 'abundance': None},
   42: {'mass': 41.973342, 'abundance': None},
   43: {'mass': 42.9740637, 'abundance': None},
   44: {'mass': 43.978014918, 'abundance': None},
   45: {'mass': 44.980394353, 'abundance': None},
   46: {'mass': 45.985254926, 'abundance': None},
   47: {'mass': 46.989715, 'abundance': None},
   48: {'mass': 47.995405, 'abundance': None},
   49: {'mass': 49.000794, 'abundance': None},
   50: {'mass': 50.008266, 'abundance': None},
   51: {'mass': 51.015341, 'abundance': None},
   52: {'mass': 52.024004, 'abundance': None}},
  'color': '#1FF01F'},
 'Ar': {'default': 40,
  'vdw': 1.88,
  'isotopes': {29: {'mass': 29.040761, 'abundance': None},
   30: {'mass': 30.023694, 'abundance': None},
   31: {'mass': 31.012158, 'abundance': None},
   32: {'mass': 31.997637824, 'abundance': None},
   33: {'mass': 32.989925545, 'abundance': None},
   34: {'mass': 33.980270092, 'abundance': None},
   35: {'mass': 34.975257719, 'abundance': None},
   36: {'mass': 35.967545106, 'abundance': 0.3336},
   37: {'mass': 36.966776301, 'abundance': None},
   38: {'mass': 37.962732102, 'abundance': 0.0629},
   39: {'mass': 38.964313037, 'abundance': None},
   40: {'mass': 39.96238312204, 'abundance': 99.6035},
   41: {'mass': 40.96450057, 'abundance': None},
   42: {'mass': 41.963045737, 'abundance': None},
   43: {'mass': 42.965636056, 'abundance': None},
   44: {'mass': 43.964923814, 'abundance': None},
   45: {'mass': 44.968039731, 'abundance': None},
   46: {'mass': 45.968039244, 'abundance': None},
   47: {'mass': 46.972767112, 'abundance': None},
   48: {'mass': 47.976001, 'abundance': None},
   49: {'mass': 48.981685, 'abundance': None},
   50: {'mass': 49.985797, 'abundance': None},
   51: {'mass': 50.993033, 'abundance': None},
   52: {'mass': 51.998519, 'abundance': None},
   53: {'mass': 53.00729, 'abundance': None},
   54: {'mass': 54.013484, 'abundance': None}},
  'color': '#80D1E3'},
 'K': {'default': 39,
  'vdw': 2.75,
  'isotopes': {31: {'mass': 31.03678, 'abundance': None},
   32: {'mass': 32.023607, 'abundance': None},
   33: {'mass': 33.008095, 'abundance': None},
   34: {'mass': 33.99869, 'abundance': None},
   35: {'mass': 34.988005406, 'abundance': None},
   36: {'mass': 35.981301887, 'abundance': None},
   37: {'mass': 36.97337589, 'abundance': None},
   38: {'mass': 37.969081114, 'abundance': None},
   39: {'mass': 38.96370648482, 'abundance': 93.2581},
   40: {'mass': 39.963998165, 'abundance': 0.0117},
   41: {'mass': 40.96182525611, 'abundance': 6.7302},
   42: {'mass': 41.962402305, 'abundance': None},
   43: {'mass': 42.960734701, 'abundance': None},
   44: {'mass': 43.961586984, 'abundance': None},
   45: {'mass': 44.960691491, 'abundance': None},
   46: {'mass': 45.961981584, 'abundance': None},
   47: {'mass': 46.961661612, 'abundance': None},
   48: {'mass': 47.965341184, 'abundance': None},
   49: {'mass': 48.968210753, 'abundance': None},
   50: {'mass': 49.972380015, 'abundance': None},
   51: {'mass': 50.975828664, 'abundance': None},
   52: {'mass': 51.981602, 'abundance': None},
   53: {'mass': 52.9868, 'abundance': None},
   54: {'mass': 53.994471, 'abundance': None},
   55: {'mass': 55.000505, 'abundance': None},
   56: {'mass': 56.008567, 'abundance': None},
   57: {'mass': 57.015169, 'abundance': None},
   58: {'mass': 58.023543, 'abundance': None},
   59: {'mass': 59.030864, 'abundance': None}},
  'color': '#8F40D4'},
 'Ca': {'default': 40,
  'vdw': 2.31,
  'isotopes': {33: {'mass': 33.033312, 'abundance': None},
   34: {'mass': 34.015985, 'abundance': None},
   35: {'mass': 35.005572, 'abundance': None},
   36: {'mass': 35.993074388, 'abundance': None},
   37: {'mass': 36.985897849, 'abundance': None},
   38: {'mass': 37.976319223, 'abundance': None},
   39: {'mass': 38.970710811, 'abundance': None},
   40: {'mass': 39.96259085, 'abundance': 96.941},
   41: {'mass': 40.962277905, 'abundance': None},
   42: {'mass': 41.95861778, 'abundance': 0.647},
   43: {'mass': 42.958766381, 'abundance': 0.135},
   44: {'mass': 43.955481489, 'abundance': 2.086},
   45: {'mass': 44.95618627, 'abundance': None},
   46: {'mass': 45.953687726, 'abundance': 0.004},
   47: {'mass': 46.954541134, 'abundance': None},
   48: {'mass': 47.952522654, 'abundance': 0.187},
   49: {'mass': 48.955662625, 'abundance': None},
   50: {'mass': 49.957499215, 'abundance': None},
   51: {'mass': 50.960995663, 'abundance': None},
   52: {'mass': 51.963213646, 'abundance': None},
   53: {'mass': 52.968451, 'abundance': None},
   54: {'mass': 53.972989, 'abundance': None},
   55: {'mass': 54.979978, 'abundance': None},
   56: {'mass': 55.985496, 'abundance': None},
   57: {'mass': 56.992958, 'abundance': None},
   58: {'mass': 57.998357, 'abundance': None},
   59: {'mass': 59.006237, 'abundance': None},
   60: {'mass': 60.011809, 'abundance': None},
   61: {'mass': 61.020408, 'abundance': None}},
  'color': '#3DFF00'},
 'Sc': {'default': 45,
  'vdw': 2.15,
  'isotopes': {35: {'mass': 35.029093, 'abundance': None},
   36: {'mass': 36.017338, 'abundance': None},
   37: {'mass': 37.004058, 'abundance': None},
   38: {'mass': 37.995438, 'abundance': None},
   39: {'mass': 38.984784953, 'abundance': None},
   40: {'mass': 39.977967275, 'abundance': None},
   41: {'mass': 40.969251163, 'abundance': None},
   42: {'mass': 41.965516686, 'abundance': None},
   43: {'mass': 42.961150425, 'abundance': None},
   44: {'mass': 43.959402818, 'abundance': None},
   45: {'mass': 44.955907051, 'abundance': 100.0},
   46: {'mass': 45.955167034, 'abundance': None},
   47: {'mass': 46.952402444, 'abundance': None},
   48: {'mass': 47.952222903, 'abundance': None},
   49: {'mass': 48.950013159, 'abundance': None},
   50: {'mass': 49.952187437, 'abundance': None},
   51: {'mass': 50.953568838, 'abundance': None},
   52: {'mass': 51.95649617, 'abundance': None},
   53: {'mass': 52.958379173, 'abundance': None},
   54: {'mass': 53.963029359, 'abundance': None},
   55: {'mass': 54.966889637, 'abundance': None},
   56: {'mass': 55.972607611, 'abundance': None},
   57: {'mass': 56.977048, 'abundance': None},
   58: {'mass': 57.983382, 'abundance': None},
   59: {'mass': 58.988374, 'abundance': None},
   60: {'mass': 59.995115, 'abundance': None},
   61: {'mass': 61.000537, 'abundance': None},
   62: {'mass': 62.007848, 'abundance': None},
   63: {'mass': 63.014031, 'abundance': None}},
  'color': '#E6E6E6'},
 'Ti': {'default': 48,
  'vdw': 2.11,
  'isotopes': {37: {'mass': 37.027021, 'abundance': None},
   38: {'mass': 38.012206, 'abundance': None},
   39: {'mass': 39.002684, 'abundance': None},
   40: {'mass': 39.990345146, 'abundance': None},
   41: {'mass': 40.983148, 'abundance': None},
   42: {'mass': 41.973049369, 'abundance': None},
   43: {'mass': 42.96852842, 'abundance': None},
   44: {'mass': 43.959689936, 'abundance': None},
   45: {'mass': 44.958120758, 'abundance': None},
   46: {'mass': 45.952626356, 'abundance': 8.25},
   47: {'mass': 46.951757491, 'abundance': 7.44},
   48: {'mass': 47.947940677, 'abundance': 73.72},
   49: {'mass': 48.947864391, 'abundance': 5.41},
   50: {'mass': 49.944785622, 'abundance': 5.18},
   51: {'mass': 50.946609468, 'abundance': None},
   52: {'mass': 51.946883509, 'abundance': None},
   53: {'mass': 52.949670714, 'abundance': None},
   54: {'mass': 53.950892, 'abundance': None},
   55: {'mass': 54.955091, 'abundance': None},
   56: {'mass': 55.957677675, 'abundance': None},
   57: {'mass': 56.963068098, 'abundance': None},
   58: {'mass': 57.966808519, 'abundance': None},
   59: {'mass': 58.972217, 'abundance': None},
   60: {'mass': 59.976275, 'abundance': None},
   61: {'mass': 60.982426, 'abundance': None},
   62: {'mass': 61.986903, 'abundance': None},
   63: {'mass': 62.993709, 'abundance': None},
   64: {'mass': 63.998411, 'abundance': None},
   65: {'mass': 65.005593, 'abundance': None}},
  'color': '#BFC2C7'},
 'V': {'default': 51,
  'vdw': 2.07,
  'isotopes': {39: {'mass': 39.02423, 'abundance': None},
   40: {'mass': 40.013387, 'abundance': None},
   41: {'mass': 41.000333, 'abundance': None},
   42: {'mass': 41.99182, 'abundance': None},
   43: {'mass': 42.980766, 'abundance': None},
   44: {'mass': 43.974440977, 'abundance': None},
   45: {'mass': 44.965768498, 'abundance': None},
   46: {'mass': 45.960197389, 'abundance': None},
   47: {'mass': 46.954903558, 'abundance': None},
   48: {'mass': 47.9522509, 'abundance': None},
   49: {'mass': 48.948510509, 'abundance': None},
   50: {'mass': 49.947156681, 'abundance': 0.25},
   51: {'mass': 50.943957664, 'abundance': 99.75},
   52: {'mass': 51.944773636, 'abundance': None},
   53: {'mass': 52.94433494, 'abundance': None},
   54: {'mass': 53.946432009, 'abundance': None},
   55: {'mass': 54.947262, 'abundance': None},
   56: {'mass': 55.950420082, 'abundance': None},
   57: {'mass': 56.952297, 'abundance': None},
   58: {'mass': 57.956595985, 'abundance': None},
   59: {'mass': 58.959623343, 'abundance': None},
   60: {'mass': 59.964479215, 'abundance': None},
   61: {'mass': 60.967603529, 'abundance': None},
   62: {'mass': 61.972932556, 'abundance': None},
   63: {'mass': 62.976661, 'abundance': None},
   64: {'mass': 63.98248, 'abundance': None},
   65: {'mass': 64.986999, 'abundance': None},
   66: {'mass': 65.993237, 'abundance': None},
   67: {'mass': 66.998128, 'abundance': None}},
  'color': '#A6A6AB'},
 'Cr': {'default': 52,
  'vdw': 2.06,
  'isotopes': {41: {'mass': 41.021911, 'abundance': None},
   42: {'mass': 42.007579, 'abundance': None},
   43: {'mass': 42.997885, 'abundance': None},
   44: {'mass': 43.985591, 'abundance': None},
   45: {'mass': 44.97905, 'abundance': None},
   46: {'mass': 45.968360969, 'abundance': None},
   47: {'mass': 46.962894995, 'abundance': None},
   48: {'mass': 47.954029431, 'abundance': None},
   49: {'mass': 48.95133372, 'abundance': None},
   50: {'mass': 49.946042209, 'abundance': 4.345},
   51: {'mass': 50.944765388, 'abundance': None},
   52: {'mass': 51.940504714, 'abundance': 83.789},
   53: {'mass': 52.940646304, 'abundance': 9.501},
   54: {'mass': 53.938877359, 'abundance': 2.365},
   55: {'mass': 54.940836637, 'abundance': None},
   56: {'mass': 55.940648977, 'abundance': None},
   57: {'mass': 56.943612112, 'abundance': None},
   58: {'mass': 57.944184501, 'abundance': None},
   59: {'mass': 58.948345426, 'abundance': None},
   60: {'mass': 59.949641656, 'abundance': None},
   61: {'mass': 60.95437813, 'abundance': None},
   62: {'mass': 61.95614292, 'abundance': None},
   63: {'mass': 62.961161, 'abundance': None},
   64: {'mass': 63.963886, 'abundance': None},
   65: {'mass': 64.969608, 'abundance': None},
   66: {'mass': 65.973011, 'abundance': None},
   67: {'mass': 66.979313, 'abundance': None},
   68: {'mass': 67.983156, 'abundance': None},
   69: {'mass': 68.989662, 'abundance': None},
   70: {'mass': 69.993945, 'abundance': None}},
  'color': '#8A99C7'},
 'Mn': {'default': 55,
  'vdw': 2.05,
  'isotopes': {43: {'mass': 43.018647, 'abundance': None},
   44: {'mass': 44.008009, 'abundance': None},
   45: {'mass': 44.994654, 'abundance': None},
   46: {'mass': 45.986669, 'abundance': None},
   47: {'mass': 46.975774, 'abundance': None},
   48: {'mass': 47.96854876, 'abundance': None},
   49: {'mass': 48.95961335, 'abundance': None},
   50: {'mass': 49.954238157, 'abundance': None},
   51: {'mass': 50.94820877, 'abundance': None},
   52: {'mass': 51.94555909, 'abundance': None},
   53: {'mass': 52.941287497, 'abundance': None},
   54: {'mass': 53.940355772, 'abundance': None},
   55: {'mass': 54.93804304, 'abundance': 100.0},
   56: {'mass': 55.938902816, 'abundance': None},
   57: {'mass': 56.938285944, 'abundance': None},
   58: {'mass': 57.940066643, 'abundance': None},
   59: {'mass': 58.940391111, 'abundance': None},
   60: {'mass': 59.943136574, 'abundance': None},
   61: {'mass': 60.944452541, 'abundance': None},
   62: {'mass': 61.947907384, 'abundance': None},
   63: {'mass': 62.949664672, 'abundance': None},
   64: {'mass': 63.953849369, 'abundance': None},
   65: {'mass': 64.956019749, 'abundance': None},
   66: {'mass': 65.960546833, 'abundance': None},
   67: {'mass': 66.96395, 'abundance': None},
   68: {'mass': 67.968953, 'abundance': None},
   69: {'mass': 68.972775, 'abundance': None},
   70: {'mass': 69.978046, 'abundance': None},
   71: {'mass': 70.982158, 'abundance': None},
   72: {'mass': 71.988009, 'abundance': None},
   73: {'mass': 72.992807, 'abundance': None}},
  'color': '#9C7AC7'},
 'Fe': {'default': 56,
  'vdw': 2.04,
  'isotopes': {45: {'mass': 45.015467, 'abundance': None},
   46: {'mass': 46.001299, 'abundance': None},
   47: {'mass': 46.992346, 'abundance': None},
   48: {'mass': 47.980667, 'abundance': None},
   49: {'mass': 48.973429, 'abundance': None},
   50: {'mass': 49.962988, 'abundance': None},
   51: {'mass': 50.956855137, 'abundance': None},
   52: {'mass': 51.948113364, 'abundance': None},
   53: {'mass': 52.945305629, 'abundance': None},
   54: {'mass': 53.939608189, 'abundance': 5.845},
   55: {'mass': 54.938291158, 'abundance': None},
   56: {'mass': 55.934935537, 'abundance': 91.754},
   57: {'mass': 56.93539195, 'abundance': 2.119},
   58: {'mass': 57.933273575, 'abundance': 0.282},
   59: {'mass': 58.934873492, 'abundance': None},
   60: {'mass': 59.934070249, 'abundance': None},
   61: {'mass': 60.936746241, 'abundance': None},
   62: {'mass': 61.936791809, 'abundance': None},
   63: {'mass': 62.940272698, 'abundance': None},
   64: {'mass': 63.940987761, 'abundance': None},
   65: {'mass': 64.945015323, 'abundance': None},
   66: {'mass': 65.946249958, 'abundance': None},
   67: {'mass': 66.95093, 'abundance': None},
   68: {'mass': 67.952875, 'abundance': None},
   69: {'mass': 68.957918, 'abundance': None},
   70: {'mass': 69.960397, 'abundance': None},
   71: {'mass': 70.965722, 'abundance': None},
   72: {'mass': 71.968599, 'abundance': None},
   73: {'mass': 72.974246, 'abundance': None},
   74: {'mass': 73.977821, 'abundance': None},
   75: {'mass': 74.984219, 'abundance': None},
   76: {'mass': 75.988631, 'abundance': None}},
  'color': '#E06633'},
 'Co': {'default': 59,
  'vdw': 2.0,
  'isotopes': {47: {'mass': 47.011401, 'abundance': None},
   48: {'mass': 48.001857, 'abundance': None},
   49: {'mass': 48.989501, 'abundance': None},
   50: {'mass': 49.981117, 'abundance': None},
   51: {'mass': 50.970647, 'abundance': None},
   52: {'mass': 51.963130224, 'abundance': None},
   53: {'mass': 52.954203278, 'abundance': None},
   54: {'mass': 53.948459075, 'abundance': None},
   55: {'mass': 54.941996416, 'abundance': None},
   56: {'mass': 55.939838032, 'abundance': None},
   57: {'mass': 56.936289819, 'abundance': None},
   58: {'mass': 57.935751292, 'abundance': None},
   59: {'mass': 58.933193524, 'abundance': 100.0},
   60: {'mass': 59.933815536, 'abundance': None},
   61: {'mass': 60.932476031, 'abundance': None},
   62: {'mass': 61.934058198, 'abundance': None},
   63: {'mass': 62.93359963, 'abundance': None},
   64: {'mass': 63.935810176, 'abundance': None},
   65: {'mass': 64.936462071, 'abundance': None},
   66: {'mass': 65.939442943, 'abundance': None},
   67: {'mass': 66.940609625, 'abundance': None},
   68: {'mass': 67.944559401, 'abundance': None},
   69: {'mass': 68.945909, 'abundance': None},
   70: {'mass': 69.9500534, 'abundance': None},
   71: {'mass': 70.952366923, 'abundance': None},
   72: {'mass': 71.956736, 'abundance': None},
   73: {'mass': 72.959238, 'abundance': None},
   74: {'mass': 73.963993, 'abundance': None},
   75: {'mass': 74.967192, 'abundance': None},
   76: {'mass': 75.972453, 'abundance': None},
   77: {'mass': 76.976479, 'abundance': None},
   78: {'mass': 77.983553, 'abundance': None}},
  'color': '#F090A0'},
 'Ni': {'default': 58,
  'vdw': 1.97,
  'isotopes': {48: {'mass': 48.019515, 'abundance': None},
   49: {'mass': 49.009157, 'abundance': None},
   50: {'mass': 49.996286, 'abundance': None},
   51: {'mass': 50.987493, 'abundance': None},
   52: {'mass': 51.975781, 'abundance': None},
   53: {'mass': 52.96819, 'abundance': None},
   54: {'mass': 53.957833, 'abundance': None},
   55: {'mass': 54.951329846, 'abundance': None},
   56: {'mass': 55.942127761, 'abundance': None},
   57: {'mass': 56.939791394, 'abundance': None},
   58: {'mass': 57.93534165, 'abundance': 68.0769},
   59: {'mass': 58.934345442, 'abundance': None},
   60: {'mass': 59.930785129, 'abundance': 26.2231},
   61: {'mass': 60.931054819, 'abundance': 1.1399},
   62: {'mass': 61.928344753, 'abundance': 3.6345},
   63: {'mass': 62.929669021, 'abundance': None},
   64: {'mass': 63.927966228, 'abundance': 0.9256},
   65: {'mass': 64.930084585, 'abundance': None},
   66: {'mass': 65.929139333, 'abundance': None},
   67: {'mass': 66.931569413, 'abundance': None},
   68: {'mass': 67.931868787, 'abundance': None},
   69: {'mass': 68.935610267, 'abundance': None},
   70: {'mass': 69.9364313, 'abundance': None},
   71: {'mass': 70.940518962, 'abundance': None},
   72: {'mass': 71.941785924, 'abundance': None},
   73: {'mass': 72.946206681, 'abundance': None},
   74: {'mass': 73.947718, 'abundance': None},
   75: {'mass': 74.952506, 'abundance': None},
   76: {'mass': 75.954707, 'abundance': None},
   77: {'mass': 76.959903, 'abundance': None},
   78: {'mass': 77.962555, 'abundance': None},
   79: {'mass': 78.969769, 'abundance': None},
   80: {'mass': 79.975051, 'abundance': None},
   81: {'mass': 80.982727, 'abundance': None},
   82: {'mass': 81.988492, 'abundance': None}},
  'color': '#50D050'},
 'Cu': {'default': 63,
  'vdw': 1.96,
  'isotopes': {52: {'mass': 51.997982, 'abundance': None},
   53: {'mass': 52.985894, 'abundance': None},
   54: {'mass': 53.977198, 'abundance': None},
   55: {'mass': 54.966038, 'abundance': None},
   56: {'mass': 55.958529278, 'abundance': None},
   57: {'mass': 56.949211686, 'abundance': None},
   58: {'mass': 57.944532283, 'abundance': None},
   59: {'mass': 58.939496713, 'abundance': None},
   60: {'mass': 59.937363787, 'abundance': None},
   61: {'mass': 60.933457375, 'abundance': None},
   62: {'mass': 61.932594803, 'abundance': None},
   63: {'mass': 62.929597119, 'abundance': 69.15},
   64: {'mass': 63.929764001, 'abundance': None},
   65: {'mass': 64.927789476, 'abundance': 30.85},
   66: {'mass': 65.928868804, 'abundance': None},
   67: {'mass': 66.92772949, 'abundance': None},
   68: {'mass': 67.929610887, 'abundance': None},
   69: {'mass': 68.929429267, 'abundance': None},
   70: {'mass': 69.932392078, 'abundance': None},
   71: {'mass': 70.932676831, 'abundance': None},
   72: {'mass': 71.935820306, 'abundance': None},
   73: {'mass': 72.936674376, 'abundance': None},
   74: {'mass': 73.93987486, 'abundance': None},
   75: {'mass': 74.941523817, 'abundance': None},
   76: {'mass': 75.945268974, 'abundance': None},
   77: {'mass': 76.947543599, 'abundance': None},
   78: {'mass': 77.951916524, 'abundance': None},
   79: {'mass': 78.9544731, 'abundance': None},
   80: {'mass': 79.960623, 'abundance': None},
   81: {'mass': 80.965743, 'abundance': None},
   82: {'mass': 81.972378, 'abundance': None},
   83: {'mass': 82.97811, 'abundance': None},
   84: {'mass': 83.985271, 'abundance': None}},
  'color': '#C88033'},
 'Zn': {'default': 64,
  'vdw': 2.01,
  'isotopes': {54: {'mass': 53.993879, 'abundance': None},
   55: {'mass': 54.984681, 'abundance': None},
   56: {'mass': 55.972743, 'abundance': None},
   57: {'mass': 56.965056, 'abundance': None},
   58: {'mass': 57.954590296, 'abundance': None},
   59: {'mass': 58.949311886, 'abundance': None},
   60: {'mass': 59.941841317, 'abundance': None},
   61: {'mass': 60.939506964, 'abundance': None},
   62: {'mass': 61.934333359, 'abundance': None},
   63: {'mass': 62.93321114, 'abundance': None},
   64: {'mass': 63.929141776, 'abundance': 49.17},
   65: {'mass': 64.929240534, 'abundance': None},
   66: {'mass': 65.926033639, 'abundance': 27.73},
   67: {'mass': 66.927127422, 'abundance': 4.04},
   68: {'mass': 67.924844232, 'abundance': 18.45},
   69: {'mass': 68.92655036, 'abundance': None},
   70: {'mass': 69.925319175, 'abundance': 0.61},
   71: {'mass': 70.927719578, 'abundance': None},
   72: {'mass': 71.926842806, 'abundance': None},
   73: {'mass': 72.92958258, 'abundance': None},
   74: {'mass': 73.92940726, 'abundance': None},
   75: {'mass': 74.932840244, 'abundance': None},
   76: {'mass': 75.933114956, 'abundance': None},
   77: {'mass': 76.936887197, 'abundance': None},
   78: {'mass': 77.938289204, 'abundance': None},
   79: {'mass': 78.942638067, 'abundance': None},
   80: {'mass': 79.944552929, 'abundance': None},
   81: {'mass': 80.950402617, 'abundance': None},
   82: {'mass': 81.954574097, 'abundance': None},
   83: {'mass': 82.961041, 'abundance': None},
   84: {'mass': 83.965829, 'abundance': None},
   85: {'mass': 84.973054, 'abundance': None},
   86: {'mass': 85.978463, 'abundance': None}},
  'color': '#7D80B0'},
 'Ga': {'default': 69,
  'vdw': 1.87,
  'isotopes': {56: {'mass': 55.995878, 'abundance': None},
   57: {'mass': 56.983457, 'abundance': None},
   58: {'mass': 57.974729, 'abundance': None},
   59: {'mass': 58.963757, 'abundance': None},
   60: {'mass': 59.957498, 'abundance': None},
   61: {'mass': 60.949398861, 'abundance': None},
   62: {'mass': 61.944189639, 'abundance': None},
   63: {'mass': 62.939294194, 'abundance': None},
   64: {'mass': 63.936840366, 'abundance': None},
   65: {'mass': 64.932734424, 'abundance': None},
   66: {'mass': 65.931589766, 'abundance': None},
   67: {'mass': 66.928202276, 'abundance': None},
   68: {'mass': 67.927980161, 'abundance': None},
   69: {'mass': 68.925573528, 'abundance': 60.108},
   70: {'mass': 69.926021914, 'abundance': None},
   71: {'mass': 70.924702554, 'abundance': 39.892},
   72: {'mass': 71.926367452, 'abundance': None},
   73: {'mass': 72.92517468, 'abundance': None},
   74: {'mass': 73.926945725, 'abundance': None},
   75: {'mass': 74.926504484, 'abundance': None},
   76: {'mass': 75.928827624, 'abundance': None},
   77: {'mass': 76.929154299, 'abundance': None},
   78: {'mass': 77.931610854, 'abundance': None},
   79: {'mass': 78.932851582, 'abundance': None},
   80: {'mass': 79.936420773, 'abundance': None},
   81: {'mass': 80.938133841, 'abundance': None},
   82: {'mass': 81.943176531, 'abundance': None},
   83: {'mass': 82.9471203, 'abundance': None},
   84: {'mass': 83.952663, 'abundance': None},
   85: {'mass': 84.957333, 'abundance': None},
   86: {'mass': 85.963757, 'abundance': None},
   87: {'mass': 86.969007, 'abundance': None},
   88: {'mass': 87.975963, 'abundance': None}},
  'color': '#C28F8F'},
 'Ge': {'default': 74,
  'vdw': 2.11,
  'isotopes': {58: {'mass': 57.991863, 'abundance': None},
   59: {'mass': 58.982426, 'abundance': None},
   60: {'mass': 59.970445, 'abundance': None},
   61: {'mass': 60.963725, 'abundance': None},
   62: {'mass': 61.954761, 'abundance': None},
   63: {'mass': 62.949628, 'abundance': None},
   64: {'mass': 63.941689912, 'abundance': None},
   65: {'mass': 64.939368136, 'abundance': None},
   66: {'mass': 65.933862124, 'abundance': None},
   67: {'mass': 66.932716999, 'abundance': None},
   68: {'mass': 67.928095305, 'abundance': None},
   69: {'mass': 68.927964467, 'abundance': None},
   70: {'mass': 69.924248542, 'abundance': 20.52},
   71: {'mass': 70.92495212, 'abundance': None},
   72: {'mass': 71.922075824, 'abundance': 27.45},
   73: {'mass': 72.923458954, 'abundance': 7.76},
   74: {'mass': 73.92117776, 'abundance': 36.52},
   75: {'mass': 74.92285837, 'abundance': None},
   76: {'mass': 75.921402725, 'abundance': 7.75},
   77: {'mass': 76.923549843, 'abundance': None},
   78: {'mass': 77.922852911, 'abundance': None},
   79: {'mass': 78.925359506, 'abundance': None},
   80: {'mass': 79.925350773, 'abundance': None},
   81: {'mass': 80.928832941, 'abundance': None},
   82: {'mass': 81.929774031, 'abundance': None},
   83: {'mass': 82.9345391, 'abundance': None},
   84: {'mass': 83.93757509, 'abundance': None},
   85: {'mass': 84.942969658, 'abundance': None},
   86: {'mass': 85.946967, 'abundance': None},
   87: {'mass': 86.953204, 'abundance': None},
   88: {'mass': 87.957574, 'abundance': None},
   89: {'mass': 88.96453, 'abundance': None},
   90: {'mass': 89.969436, 'abundance': None}},
  'color': '#668F8F'},
 'As': {'default': 75,
  'vdw': 1.85,
  'isotopes': {60: {'mass': 59.993945, 'abundance': None},
   61: {'mass': 60.981535, 'abundance': None},
   62: {'mass': 61.973784, 'abundance': None},
   63: {'mass': 62.964036, 'abundance': None},
   64: {'mass': 63.95756, 'abundance': None},
   65: {'mass': 64.949611, 'abundance': None},
   66: {'mass': 65.944148778, 'abundance': None},
   67: {'mass': 66.93925111, 'abundance': None},
   68: {'mass': 67.936774127, 'abundance': None},
   69: {'mass': 68.932246289, 'abundance': None},
   70: {'mass': 69.930934642, 'abundance': None},
   71: {'mass': 70.927113594, 'abundance': None},
   72: {'mass': 71.926752291, 'abundance': None},
   73: {'mass': 72.923829086, 'abundance': None},
   74: {'mass': 73.923928596, 'abundance': None},
   75: {'mass': 74.921594562, 'abundance': 100.0},
   76: {'mass': 75.922392011, 'abundance': None},
   77: {'mass': 76.920647555, 'abundance': None},
   78: {'mass': 77.921827771, 'abundance': None},
   79: {'mass': 78.920948419, 'abundance': None},
   80: {'mass': 79.92247444, 'abundance': None},
   81: {'mass': 80.922132288, 'abundance': None},
   82: {'mass': 81.924738731, 'abundance': None},
   83: {'mass': 82.9252069, 'abundance': None},
   84: {'mass': 83.92930329, 'abundance': None},
   85: {'mass': 84.932163658, 'abundance': None},
   86: {'mass': 85.936701532, 'abundance': None},
   87: {'mass': 86.940291716, 'abundance': None},
   88: {'mass': 87.94584, 'abundance': None},
   89: {'mass': 88.950048, 'abundance': None},
   90: {'mass': 89.955995, 'abundance': None},
   91: {'mass': 90.960816, 'abundance': None},
   92: {'mass': 91.967386, 'abundance': None}},
  'color': '#BD80E3'},
 'Se': {'default': 80,
  'vdw': 1.9,
  'isotopes': {63: {'mass': 62.981911, 'abundance': None},
   64: {'mass': 63.971165, 'abundance': None},
   65: {'mass': 64.964552, 'abundance': None},
   66: {'mass': 65.955276, 'abundance': None},
   67: {'mass': 66.949994, 'abundance': None},
   68: {'mass': 67.941825236, 'abundance': None},
   69: {'mass': 68.939414845, 'abundance': None},
   70: {'mass': 69.933515521, 'abundance': None},
   71: {'mass': 70.932209431, 'abundance': None},
   72: {'mass': 71.927140506, 'abundance': None},
   73: {'mass': 72.926754881, 'abundance': None},
   74: {'mass': 73.922475933, 'abundance': 0.86},
   75: {'mass': 74.92252287, 'abundance': None},
   76: {'mass': 75.919213702, 'abundance': 9.23},
   77: {'mass': 76.91991415, 'abundance': 7.6},
   78: {'mass': 77.917309244, 'abundance': 23.69},
   79: {'mass': 78.918499252, 'abundance': None},
   80: {'mass': 79.916521761, 'abundance': 49.8},
   81: {'mass': 80.917993019, 'abundance': None},
   82: {'mass': 81.916699531, 'abundance': 8.82},
   83: {'mass': 82.919118604, 'abundance': None},
   84: {'mass': 83.918466761, 'abundance': None},
   85: {'mass': 84.922260758, 'abundance': None},
   86: {'mass': 85.924311732, 'abundance': None},
   87: {'mass': 86.928688616, 'abundance': None},
   88: {'mass': 87.93141749, 'abundance': None},
   89: {'mass': 88.936669058, 'abundance': None},
   90: {'mass': 89.940096, 'abundance': None},
   91: {'mass': 90.9457, 'abundance': None},
   92: {'mass': 91.94984, 'abundance': None},
   93: {'mass': 92.956135, 'abundance': None},
   94: {'mass': 93.96049, 'abundance': None},
   95: {'mass': 94.9673, 'abundance': None}},
  'color': '#FFA100'},
 'Br': {'default': 79,
  'vdw': 1.85,
  'isotopes': {65: {'mass': 64.982297, 'abundance': None},
   66: {'mass': 65.974697, 'abundance': None},
   67: {'mass': 66.965078, 'abundance': None},
   68: {'mass': 67.958356, 'abundance': None},
   69: {'mass': 68.95033841, 'abundance': None},
   70: {'mass': 69.944792321, 'abundance': None},
   71: {'mass': 70.939342153, 'abundance': None},
   72: {'mass': 71.936594606, 'abundance': None},
   73: {'mass': 72.931673441, 'abundance': None},
   74: {'mass': 73.929910279, 'abundance': None},
   75: {'mass': 74.925810566, 'abundance': None},
   76: {'mass': 75.924541574, 'abundance': None},
   77: {'mass': 76.921379193, 'abundance': None},
   78: {'mass': 77.921145858, 'abundance': None},
   79: {'mass': 78.918337574, 'abundance': 50.65},
   80: {'mass': 79.918529784, 'abundance': None},
   81: {'mass': 80.916288197, 'abundance': 49.35},
   82: {'mass': 81.916801752, 'abundance': None},
   83: {'mass': 82.915175285, 'abundance': None},
   84: {'mass': 83.916496417, 'abundance': None},
   85: {'mass': 84.915645758, 'abundance': None},
   86: {'mass': 85.918805432, 'abundance': None},
   87: {'mass': 86.920674016, 'abundance': None},
   88: {'mass': 87.92408329, 'abundance': None},
   89: {'mass': 88.926704558, 'abundance': None},
   90: {'mass': 89.931292848, 'abundance': None},
   91: {'mass': 90.934398617, 'abundance': None},
   92: {'mass': 91.939631595, 'abundance': None},
   93: {'mass': 92.94322, 'abundance': None},
   94: {'mass': 93.948846, 'abundance': None},
   95: {'mass': 94.952925, 'abundance': None},
   96: {'mass': 95.95898, 'abundance': None},
   97: {'mass': 96.963499, 'abundance': None},
   98: {'mass': 97.969887, 'abundance': None}},
  'color': '#A62929'},
 'Kr': {'default': 84,
  'vdw': 2.02,
  'isotopes': {67: {'mass': 66.983305, 'abundance': None},
   68: {'mass': 67.972489, 'abundance': None},
   69: {'mass': 68.965496, 'abundance': None},
   70: {'mass': 69.955877, 'abundance': None},
   71: {'mass': 70.950265695, 'abundance': None},
   72: {'mass': 71.942092406, 'abundance': None},
   73: {'mass': 72.939289193, 'abundance': None},
   74: {'mass': 73.933084016, 'abundance': None},
   75: {'mass': 74.930945744, 'abundance': None},
   76: {'mass': 75.925910743, 'abundance': None},
   77: {'mass': 76.924669999, 'abundance': None},
   78: {'mass': 77.920366341, 'abundance': 0.355},
   79: {'mass': 78.920082919, 'abundance': None},
   80: {'mass': 79.91637794, 'abundance': 2.286},
   81: {'mass': 80.916589703, 'abundance': None},
   82: {'mass': 81.91348115368, 'abundance': 11.593},
   83: {'mass': 82.914126516, 'abundance': 11.5},
   84: {'mass': 83.91149772708, 'abundance': 56.987},
   85: {'mass': 84.91252726, 'abundance': None},
   86: {'mass': 85.91061062468, 'abundance': 17.279},
   87: {'mass': 86.913354759, 'abundance': None},
   88: {'mass': 87.914447879, 'abundance': None},
   89: {'mass': 88.917835449, 'abundance': None},
   90: {'mass': 89.919527929, 'abundance': None},
   91: {'mass': 90.923806309, 'abundance': None},
   92: {'mass': 91.926173092, 'abundance': None},
   93: {'mass': 92.931147172, 'abundance': None},
   94: {'mass': 93.934140452, 'abundance': None},
   95: {'mass': 94.939710922, 'abundance': None},
   96: {'mass': 95.943014473, 'abundance': None},
   97: {'mass': 96.949088782, 'abundance': None},
   98: {'mass': 97.952635, 'abundance': None},
   99: {'mass': 98.958776, 'abundance': None},
   100: {'mass': 99.962995, 'abundance': None},
   101: {'mass': 100.969318, 'abundance': None}},
  'color': '#5CB8D1'},
 'Rb': {'default': 85,
  'vdw': 3.03,
  'isotopes': {71: {'mass': 70.965335, 'abundance': None},
   72: {'mass': 71.958851, 'abundance': None},
   73: {'mass': 72.950604506, 'abundance': None},
   74: {'mass': 73.944265867, 'abundance': None},
   75: {'mass': 74.9385732, 'abundance': None},
   76: {'mass': 75.935073031, 'abundance': None},
   77: {'mass': 76.930401599, 'abundance': None},
   78: {'mass': 77.928141866, 'abundance': None},
   79: {'mass': 78.923990095, 'abundance': None},
   80: {'mass': 79.922516442, 'abundance': None},
   81: {'mass': 80.9189939, 'abundance': None},
   82: {'mass': 81.918209023, 'abundance': None},
   83: {'mass': 82.915114181, 'abundance': None},
   84: {'mass': 83.914375223, 'abundance': None},
   85: {'mass': 84.91178973604, 'abundance': 72.17},
   86: {'mass': 85.911167443, 'abundance': None},
   87: {'mass': 86.909180529, 'abundance': 27.83},
   88: {'mass': 87.91131559, 'abundance': None},
   89: {'mass': 88.912278136, 'abundance': None},
   90: {'mass': 89.914797557, 'abundance': None},
   91: {'mass': 90.916537261, 'abundance': None},
   92: {'mass': 91.919728477, 'abundance': None},
   93: {'mass': 92.922039334, 'abundance': None},
   94: {'mass': 93.926394819, 'abundance': None},
   95: {'mass': 94.929263849, 'abundance': None},
   96: {'mass': 95.934133398, 'abundance': None},
   97: {'mass': 96.937177117, 'abundance': None},
   98: {'mass': 97.941632317, 'abundance': None},
   99: {'mass': 98.94511919, 'abundance': None},
   100: {'mass': 99.950331532, 'abundance': None},
   101: {'mass': 100.954302, 'abundance': None},
   102: {'mass': 101.960008, 'abundance': None},
   103: {'mass': 102.964401, 'abundance': None},
   104: {'mass': 103.970531, 'abundance': None}},
  'color': '#702EB0'},
 'Sr': {'default': 88,
  'vdw': 2.49,
  'isotopes': {73: {'mass': 72.9657, 'abundance': None},
   74: {'mass': 73.95617, 'abundance': None},
   75: {'mass': 74.949952767, 'abundance': None},
   76: {'mass': 75.94176276, 'abundance': None},
   77: {'mass': 76.937945454, 'abundance': None},
   78: {'mass': 77.932179979, 'abundance': None},
   79: {'mass': 78.929704692, 'abundance': None},
   80: {'mass': 79.924517538, 'abundance': None},
   81: {'mass': 80.923211393, 'abundance': None},
   82: {'mass': 81.918399845, 'abundance': None},
   83: {'mass': 82.917554372, 'abundance': None},
   84: {'mass': 83.913419118, 'abundance': 0.56},
   85: {'mass': 84.912932041, 'abundance': None},
   86: {'mass': 85.90926072473, 'abundance': 9.86},
   87: {'mass': 86.90887749454, 'abundance': 7.0},
   88: {'mass': 87.905612253, 'abundance': 82.58},
   89: {'mass': 88.907450808, 'abundance': None},
   90: {'mass': 89.90772787, 'abundance': None},
   91: {'mass': 90.910195942, 'abundance': None},
   92: {'mass': 91.911038222, 'abundance': None},
   93: {'mass': 92.914024314, 'abundance': None},
   94: {'mass': 93.915355641, 'abundance': None},
   95: {'mass': 94.919358282, 'abundance': None},
   96: {'mass': 95.921719045, 'abundance': None},
   97: {'mass': 96.926375621, 'abundance': None},
   98: {'mass': 97.928692636, 'abundance': None},
   99: {'mass': 98.932883604, 'abundance': None},
   100: {'mass': 99.93578327, 'abundance': None},
   101: {'mass': 100.940606264, 'abundance': None},
   102: {'mass': 101.944004679, 'abundance': None},
   103: {'mass': 102.949243, 'abundance': None},
   104: {'mass': 103.953022, 'abundance': None},
   105: {'mass': 104.959001, 'abundance': None},
   106: {'mass': 105.963177, 'abundance': None},
   107: {'mass': 106.969672, 'abundance': None}},
  'color': '#00FF00'},
 'Y': {'default': 89,
  'vdw': 2.32,
  'isotopes': {75: {'mass': 74.96584, 'abundance': None},
   76: {'mass': 75.958937, 'abundance': None},
   77: {'mass': 76.950146, 'abundance': None},
   78: {'mass': 77.94399, 'abundance': None},
   79: {'mass': 78.937946, 'abundance': None},
   80: {'mass': 79.93435475, 'abundance': None},
   81: {'mass': 80.929454283, 'abundance': None},
   82: {'mass': 81.926930189, 'abundance': None},
   83: {'mass': 82.922484026, 'abundance': None},
   84: {'mass': 83.92067106, 'abundance': None},
   85: {'mass': 84.916433039, 'abundance': None},
   86: {'mass': 85.914886095, 'abundance': None},
   87: {'mass': 86.9108761, 'abundance': None},
   88: {'mass': 87.909501274, 'abundance': None},
   89: {'mass': 88.905838156, 'abundance': 100.0},
   90: {'mass': 89.907141749, 'abundance': None},
   91: {'mass': 90.907298048, 'abundance': None},
   92: {'mass': 91.908945752, 'abundance': None},
   93: {'mass': 92.909578434, 'abundance': None},
   94: {'mass': 93.911592062, 'abundance': None},
   95: {'mass': 94.912819697, 'abundance': None},
   96: {'mass': 95.915909305, 'abundance': None},
   97: {'mass': 96.918286702, 'abundance': None},
   98: {'mass': 97.922394841, 'abundance': None},
   99: {'mass': 98.924160839, 'abundance': None},
   100: {'mass': 99.927727678, 'abundance': None},
   101: {'mass': 100.930160817, 'abundance': None},
   102: {'mass': 101.934328471, 'abundance': None},
   103: {'mass': 102.937243796, 'abundance': None},
   104: {'mass': 103.941943, 'abundance': None},
   105: {'mass': 104.945711, 'abundance': None},
   106: {'mass': 105.950842, 'abundance': None},
   107: {'mass': 106.954943, 'abundance': None},
   108: {'mass': 107.960515, 'abundance': None},
   109: {'mass': 108.965131, 'abundance': None}},
  'color': '#94FFFF'},
 'Zr': {'default': 90,
  'vdw': 2.23,
  'isotopes': {77: {'mass': 76.966076, 'abundance': None},
   78: {'mass': 77.956146, 'abundance': None},
   79: {'mass': 78.94979, 'abundance': None},
   80: {'mass': 79.941213, 'abundance': None},
   81: {'mass': 80.938245, 'abundance': None},
   82: {'mass': 81.931707497, 'abundance': None},
   83: {'mass': 82.929240926, 'abundance': None},
   84: {'mass': 83.923325663, 'abundance': None},
   85: {'mass': 84.921443199, 'abundance': None},
   86: {'mass': 85.916296814, 'abundance': None},
   87: {'mass': 86.914817338, 'abundance': None},
   88: {'mass': 87.910220715, 'abundance': None},
   89: {'mass': 88.908879751, 'abundance': None},
   90: {'mass': 89.904698755, 'abundance': 51.45},
   91: {'mass': 90.905640205, 'abundance': 11.22},
   92: {'mass': 91.905035336, 'abundance': 17.15},
   93: {'mass': 92.906470661, 'abundance': None},
   94: {'mass': 93.906312523, 'abundance': 17.38},
   95: {'mass': 94.908040276, 'abundance': None},
   96: {'mass': 95.908277615, 'abundance': 2.8},
   97: {'mass': 96.910963802, 'abundance': None},
   98: {'mass': 97.912740448, 'abundance': None},
   99: {'mass': 98.916675081, 'abundance': None},
   100: {'mass': 99.918010499, 'abundance': None},
   101: {'mass': 100.921458454, 'abundance': None},
   102: {'mass': 101.923154181, 'abundance': None},
   103: {'mass': 102.927204054, 'abundance': None},
   104: {'mass': 103.929449193, 'abundance': None},
   105: {'mass': 104.934021832, 'abundance': None},
   106: {'mass': 105.93693, 'abundance': None},
   107: {'mass': 106.942007, 'abundance': None},
   108: {'mass': 107.945303, 'abundance': None},
   109: {'mass': 108.950907, 'abundance': None},
   110: {'mass': 109.954675, 'abundance': None},
   111: {'mass': 110.960837, 'abundance': None},
   112: {'mass': 111.965196, 'abundance': None},
   113: {'mass': 112.971723, 'abundance': None}},
  'color': '#94E0E0'},
 'Nb': {'default': 93,
  'vdw': 2.18,
  'isotopes': {79: {'mass': 78.966022, 'abundance': None},
   80: {'mass': 79.958754, 'abundance': None},
   81: {'mass': 80.95023, 'abundance': None},
   82: {'mass': 81.94438, 'abundance': None},
   83: {'mass': 82.93815, 'abundance': None},
   84: {'mass': 83.934305711, 'abundance': None},
   85: {'mass': 84.928845836, 'abundance': None},
   86: {'mass': 85.925781536, 'abundance': None},
   87: {'mass': 86.920692473, 'abundance': None},
   88: {'mass': 87.918226476, 'abundance': None},
   89: {'mass': 88.913444696, 'abundance': None},
   90: {'mass': 89.911259201, 'abundance': None},
   91: {'mass': 90.906990256, 'abundance': None},
   92: {'mass': 91.90718858, 'abundance': None},
   93: {'mass': 92.90637317, 'abundance': 100.0},
   94: {'mass': 93.907279001, 'abundance': None},
   95: {'mass': 94.90683111, 'abundance': None},
   96: {'mass': 95.908101586, 'abundance': None},
   97: {'mass': 96.908101622, 'abundance': None},
   98: {'mass': 97.910332645, 'abundance': None},
   99: {'mass': 98.911609377, 'abundance': None},
   100: {'mass': 99.914340578, 'abundance': None},
   101: {'mass': 100.915306508, 'abundance': None},
   102: {'mass': 101.918090447, 'abundance': None},
   103: {'mass': 102.919453416, 'abundance': None},
   104: {'mass': 103.922907728, 'abundance': None},
   105: {'mass': 104.924942577, 'abundance': None},
   106: {'mass': 105.928928505, 'abundance': None},
   107: {'mass': 106.931589685, 'abundance': None},
   108: {'mass': 107.936075604, 'abundance': None},
   109: {'mass': 108.939141, 'abundance': None},
   110: {'mass': 109.943843, 'abundance': None},
   111: {'mass': 110.947439, 'abundance': None},
   112: {'mass': 111.952689, 'abundance': None},
   113: {'mass': 112.956833, 'abundance': None},
   114: {'mass': 113.962469, 'abundance': None},
   115: {'mass': 114.966849, 'abundance': None},
   116: {'mass': 115.972914, 'abundance': None}},
  'color': '#73C2C9'},
 'Mo': {'default': 98,
  'vdw': 2.17,
  'isotopes': {81: {'mass': 80.966226, 'abundance': None},
   82: {'mass': 81.956661, 'abundance': None},
   83: {'mass': 82.950252, 'abundance': None},
   84: {'mass': 83.941846, 'abundance': None},
   85: {'mass': 84.938260736, 'abundance': None},
   86: {'mass': 85.931174092, 'abundance': None},
   87: {'mass': 86.928196198, 'abundance': None},
   88: {'mass': 87.921967779, 'abundance': None},
   89: {'mass': 88.919468149, 'abundance': None},
   90: {'mass': 89.91393127, 'abundance': None},
   91: {'mass': 90.91174519, 'abundance': None},
   92: {'mass': 91.906807153, 'abundance': 14.649},
   93: {'mass': 92.906808772, 'abundance': None},
   94: {'mass': 93.905083586, 'abundance': 9.187},
   95: {'mass': 94.905837436, 'abundance': 15.873},
   96: {'mass': 95.90467477, 'abundance': 16.673},
   97: {'mass': 96.906016903, 'abundance': 9.582},
   98: {'mass': 97.905403609, 'abundance': 24.292},
   99: {'mass': 98.907707299, 'abundance': None},
   100: {'mass': 99.907467982, 'abundance': 9.744},
   101: {'mass': 100.910337648, 'abundance': None},
   102: {'mass': 101.910293725, 'abundance': None},
   103: {'mass': 102.913091954, 'abundance': None},
   104: {'mass': 103.913747443, 'abundance': None},
   105: {'mass': 104.916981989, 'abundance': None},
   106: {'mass': 105.918273231, 'abundance': None},
   107: {'mass': 106.92211977, 'abundance': None},
   108: {'mass': 107.924047508, 'abundance': None},
   109: {'mass': 108.928438318, 'abundance': None},
   110: {'mass': 109.930717956, 'abundance': None},
   111: {'mass': 110.935651966, 'abundance': None},
   112: {'mass': 111.938293, 'abundance': None},
   113: {'mass': 112.943478, 'abundance': None},
   114: {'mass': 113.946666, 'abundance': None},
   115: {'mass': 114.952174, 'abundance': None},
   116: {'mass': 115.955759, 'abundance': None},
   117: {'mass': 116.961686, 'abundance': None},
   118: {'mass': 117.965249, 'abundance': None},
   119: {'mass': 118.971465, 'abundance': None}},
  'color': '#54B5B5'},
 'Tc': {'default': None,
  'vdw': 2.16,
  'isotopes': {83: {'mass': 82.966377, 'abundance': None},
   84: {'mass': 83.959527, 'abundance': None},
   85: {'mass': 84.950778, 'abundance': None},
   86: {'mass': 85.944637, 'abundance': None},
   87: {'mass': 86.938067185, 'abundance': None},
   88: {'mass': 87.933794211, 'abundance': None},
   89: {'mass': 88.927648649, 'abundance': None},
   90: {'mass': 89.924073919, 'abundance': None},
   91: {'mass': 90.918424972, 'abundance': None},
   92: {'mass': 91.915269777, 'abundance': None},
   93: {'mass': 92.910245147, 'abundance': None},
   94: {'mass': 93.909652319, 'abundance': None},
   95: {'mass': 94.907652281, 'abundance': None},
   96: {'mass': 95.907866675, 'abundance': None},
   97: {'mass': 96.90636072, 'abundance': None},
   98: {'mass': 97.907211206, 'abundance': None},
   99: {'mass': 98.906249681, 'abundance': None},
   100: {'mass': 99.907652715, 'abundance': None},
   101: {'mass': 100.907305271, 'abundance': None},
   102: {'mass': 101.909207239, 'abundance': None},
   103: {'mass': 102.90917396, 'abundance': None},
   104: {'mass': 103.911433718, 'abundance': None},
   105: {'mass': 104.911662024, 'abundance': None},
   106: {'mass': 105.914356674, 'abundance': None},
   107: {'mass': 106.915458437, 'abundance': None},
   108: {'mass': 107.918493493, 'abundance': None},
   109: {'mass': 108.920254107, 'abundance': None},
   110: {'mass': 109.923741263, 'abundance': None},
   111: {'mass': 110.925898966, 'abundance': None},
   112: {'mass': 111.929941658, 'abundance': None},
   113: {'mass': 112.932569032, 'abundance': None},
   114: {'mass': 113.93709, 'abundance': None},
   115: {'mass': 114.9401, 'abundance': None},
   116: {'mass': 115.94502, 'abundance': None},
   117: {'mass': 116.94832, 'abundance': None},
   118: {'mass': 117.953526, 'abundance': None},
   119: {'mass': 118.956876, 'abundance': None},
   120: {'mass': 119.962426, 'abundance': None},
   121: {'mass': 120.96614, 'abundance': None},
   122: {'mass': 121.97176, 'abundance': None}},
  'color': '#3B9E9E'},
 'Ru': {'default': 102,
  'vdw': 2.13,
  'isotopes': {85: {'mass': 84.967117, 'abundance': None},
   86: {'mass': 85.957305, 'abundance': None},
   87: {'mass': 86.950907, 'abundance': None},
   88: {'mass': 87.941664, 'abundance': None},
   89: {'mass': 88.937337849, 'abundance': None},
   90: {'mass': 89.930344378, 'abundance': None},
   91: {'mass': 90.92674153, 'abundance': None},
   92: {'mass': 91.920234373, 'abundance': None},
   93: {'mass': 92.917104442, 'abundance': None},
   94: {'mass': 93.91134286, 'abundance': None},
   95: {'mass': 94.910404415, 'abundance': None},
   96: {'mass': 95.90758891, 'abundance': 5.54},
   97: {'mass': 96.907545776, 'abundance': None},
   98: {'mass': 97.905286709, 'abundance': 1.87},
   99: {'mass': 98.905930284, 'abundance': 12.76},
   100: {'mass': 99.90421046, 'abundance': 12.6},
   101: {'mass': 100.905573086, 'abundance': 17.06},
   102: {'mass': 101.904340312, 'abundance': 31.55},
   103: {'mass': 102.906314846, 'abundance': None},
   104: {'mass': 103.905425312, 'abundance': 18.62},
   105: {'mass': 104.907745478, 'abundance': None},
   106: {'mass': 105.907328181, 'abundance': None},
   107: {'mass': 106.909969837, 'abundance': None},
   108: {'mass': 107.910185793, 'abundance': None},
   109: {'mass': 108.913323707, 'abundance': None},
   110: {'mass': 109.914038501, 'abundance': None},
   111: {'mass': 110.917567566, 'abundance': None},
   112: {'mass': 111.918806922, 'abundance': None},
   113: {'mass': 112.922846729, 'abundance': None},
   114: {'mass': 113.92461443, 'abundance': None},
   115: {'mass': 114.929033049, 'abundance': None},
   116: {'mass': 115.931219191, 'abundance': None},
   117: {'mass': 116.936135, 'abundance': None},
   118: {'mass': 117.938808, 'abundance': None},
   119: {'mass': 118.94409, 'abundance': None},
   120: {'mass': 119.946623, 'abundance': None},
   121: {'mass': 120.952098, 'abundance': None},
   122: {'mass': 121.955147, 'abundance': None},
   123: {'mass': 122.960762, 'abundance': None},
   124: {'mass': 123.96394, 'abundance': None},
   125: {'mass': 124.969544, 'abundance': None}},
  'color': '#248F8F'},
 'Rh': {'default': 103,
  'vdw': 2.1,
  'isotopes': {88: {'mass': 87.960429, 'abundance': None},
   89: {'mass': 88.950992, 'abundance': None},
   90: {'mass': 89.944569, 'abundance': None},
   91: {'mass': 90.937123, 'abundance': None},
   92: {'mass': 91.932367692, 'abundance': None},
   93: {'mass': 92.925912778, 'abundance': None},
   94: {'mass': 93.92173045, 'abundance': None},
   95: {'mass': 94.915897893, 'abundance': None},
   96: {'mass': 95.914451705, 'abundance': None},
   97: {'mass': 96.911327872, 'abundance': None},
   98: {'mass': 97.910707734, 'abundance': None},
   99: {'mass': 98.908121241, 'abundance': None},
   100: {'mass': 99.908114147, 'abundance': None},
   101: {'mass': 100.906158903, 'abundance': None},
   102: {'mass': 101.906834282, 'abundance': None},
   103: {'mass': 102.905494081, 'abundance': 100.0},
   104: {'mass': 103.906645309, 'abundance': None},
   105: {'mass': 104.905687787, 'abundance': None},
   106: {'mass': 105.907285879, 'abundance': None},
   107: {'mass': 106.906747975, 'abundance': None},
   108: {'mass': 107.908715304, 'abundance': None},
   109: {'mass': 108.908749555, 'abundance': None},
   110: {'mass': 109.911079745, 'abundance': None},
   111: {'mass': 110.911643164, 'abundance': None},
   112: {'mass': 111.914405199, 'abundance': None},
   113: {'mass': 112.915440212, 'abundance': None},
   114: {'mass': 113.91872168, 'abundance': None},
   115: {'mass': 114.920311649, 'abundance': None},
   116: {'mass': 115.92406206, 'abundance': None},
   117: {'mass': 116.926036291, 'abundance': None},
   118: {'mass': 117.930341116, 'abundance': None},
   119: {'mass': 118.932556951, 'abundance': None},
   120: {'mass': 119.937069, 'abundance': None},
   121: {'mass': 120.939613, 'abundance': None},
   122: {'mass': 121.944305, 'abundance': None},
   123: {'mass': 122.947192, 'abundance': None},
   124: {'mass': 123.952002, 'abundance': None},
   125: {'mass': 124.955094, 'abundance': None},
   126: {'mass': 125.960064, 'abundance': None},
   127: {'mass': 126.963789, 'abundance': None},
   128: {'mass': 127.970649, 'abundance': None}},
  'color': '#0A7D8C'},
 'Pd': {'default': 106,
  'vdw': 2.1,
  'isotopes': {90: {'mass': 89.95737, 'abundance': None},
   91: {'mass': 90.950435, 'abundance': None},
   92: {'mass': 91.941192225, 'abundance': None},
   93: {'mass': 92.936680426, 'abundance': None},
   94: {'mass': 93.929036286, 'abundance': None},
   95: {'mass': 94.924888506, 'abundance': None},
   96: {'mass': 95.918213739, 'abundance': None},
   97: {'mass': 96.916471985, 'abundance': None},
   98: {'mass': 97.912698335, 'abundance': None},
   99: {'mass': 98.911773073, 'abundance': None},
   100: {'mass': 99.908520438, 'abundance': None},
   101: {'mass': 100.908284824, 'abundance': None},
   102: {'mass': 101.905632292, 'abundance': 1.02},
   103: {'mass': 102.906111074, 'abundance': None},
   104: {'mass': 103.904030393, 'abundance': 11.14},
   105: {'mass': 104.905079479, 'abundance': 22.33},
   106: {'mass': 105.903480287, 'abundance': 27.33},
   107: {'mass': 106.905128058, 'abundance': None},
   108: {'mass': 107.903891806, 'abundance': 26.46},
   109: {'mass': 108.905950576, 'abundance': None},
   110: {'mass': 109.905172878, 'abundance': 11.72},
   111: {'mass': 110.907690358, 'abundance': None},
   112: {'mass': 111.907330557, 'abundance': None},
   113: {'mass': 112.910261912, 'abundance': None},
   114: {'mass': 113.91036943, 'abundance': None},
   115: {'mass': 114.913659333, 'abundance': None},
   116: {'mass': 115.914297872, 'abundance': None},
   117: {'mass': 116.917955584, 'abundance': None},
   118: {'mass': 117.919067273, 'abundance': None},
   119: {'mass': 118.923341138, 'abundance': None},
   120: {'mass': 119.924551745, 'abundance': None},
   121: {'mass': 120.928950342, 'abundance': None},
   122: {'mass': 121.930631693, 'abundance': None},
   123: {'mass': 122.935126, 'abundance': None},
   124: {'mass': 123.937305, 'abundance': None},
   125: {'mass': 124.942072, 'abundance': None},
   126: {'mass': 125.944401, 'abundance': None},
   127: {'mass': 126.949307, 'abundance': None},
   128: {'mass': 127.952345, 'abundance': None},
   129: {'mass': 128.959334, 'abundance': None},
   130: {'mass': 129.964863, 'abundance': None},
   131: {'mass': 130.972367, 'abundance': None}},
  'color': '#006985'},
 'Ag': {'default': 107,
  'vdw': 2.11,
  'isotopes': {92: {'mass': 91.95971, 'abundance': None},
   93: {'mass': 92.950188, 'abundance': None},
   94: {'mass': 93.943744, 'abundance': None},
   95: {'mass': 94.935688, 'abundance': None},
   96: {'mass': 95.930743903, 'abundance': None},
   97: {'mass': 96.9238814, 'abundance': None},
   98: {'mass': 97.92155997, 'abundance': None},
   99: {'mass': 98.917645766, 'abundance': None},
   100: {'mass': 99.916115443, 'abundance': None},
   101: {'mass': 100.912683951, 'abundance': None},
   102: {'mass': 101.911704538, 'abundance': None},
   103: {'mass': 102.908960558, 'abundance': None},
   104: {'mass': 103.908623715, 'abundance': None},
   105: {'mass': 104.906525604, 'abundance': None},
   106: {'mass': 105.906663499, 'abundance': None},
   107: {'mass': 106.905091509, 'abundance': 51.839},
   108: {'mass': 107.905950245, 'abundance': None},
   109: {'mass': 108.904755778, 'abundance': 48.161},
   110: {'mass': 109.906110724, 'abundance': None},
   111: {'mass': 110.905296827, 'abundance': None},
   112: {'mass': 111.907048548, 'abundance': None},
   113: {'mass': 112.906572865, 'abundance': None},
   114: {'mass': 113.908823029, 'abundance': None},
   115: {'mass': 114.908767445, 'abundance': None},
   116: {'mass': 115.911386809, 'abundance': None},
   117: {'mass': 116.911774086, 'abundance': None},
   118: {'mass': 117.914595484, 'abundance': None},
   119: {'mass': 118.915570309, 'abundance': None},
   120: {'mass': 119.918784765, 'abundance': None},
   121: {'mass': 120.920125279, 'abundance': None},
   122: {'mass': 121.923664446, 'abundance': None},
   123: {'mass': 122.92531506, 'abundance': None},
   124: {'mass': 123.928899227, 'abundance': None},
   125: {'mass': 124.930735, 'abundance': None},
   126: {'mass': 125.934814, 'abundance': None},
   127: {'mass': 126.937037, 'abundance': None},
   128: {'mass': 127.941266, 'abundance': None},
   129: {'mass': 128.944315, 'abundance': None},
   130: {'mass': 129.950727, 'abundance': None},
   131: {'mass': 130.956253, 'abundance': None},
   132: {'mass': 131.96307, 'abundance': None},
   133: {'mass': 132.968781, 'abundance': None}},
  'color': '#C0C0C0'},
 'Cd': {'default': 114,
  'vdw': 2.18,
  'isotopes': {94: {'mass': 93.956586, 'abundance': None},
   95: {'mass': 94.949483, 'abundance': None},
   96: {'mass': 95.940341, 'abundance': None},
   97: {'mass': 96.934799343, 'abundance': None},
   98: {'mass': 97.927389315, 'abundance': None},
   99: {'mass': 98.924925845, 'abundance': None},
   100: {'mass': 99.920348829, 'abundance': None},
   101: {'mass': 100.918586209, 'abundance': None},
   102: {'mass': 101.914481797, 'abundance': None},
   103: {'mass': 102.913416922, 'abundance': None},
   104: {'mass': 103.909856228, 'abundance': None},
   105: {'mass': 104.909463893, 'abundance': None},
   106: {'mass': 105.906459791, 'abundance': 1.245},
   107: {'mass': 106.906612049, 'abundance': None},
   108: {'mass': 107.904183588, 'abundance': 0.888},
   109: {'mass': 108.904986697, 'abundance': None},
   110: {'mass': 109.90300747, 'abundance': 12.47},
   111: {'mass': 110.904183776, 'abundance': 12.795},
   112: {'mass': 111.902763896, 'abundance': 24.109},
   113: {'mass': 112.904408105, 'abundance': 12.227},
   114: {'mass': 113.903364998, 'abundance': 28.754},
   115: {'mass': 114.905437426, 'abundance': None},
   116: {'mass': 115.90476323, 'abundance': 7.512},
   117: {'mass': 116.907226039, 'abundance': None},
   118: {'mass': 117.906921956, 'abundance': None},
   119: {'mass': 118.909847052, 'abundance': None},
   120: {'mass': 119.909868065, 'abundance': None},
   121: {'mass': 120.91296366, 'abundance': None},
   122: {'mass': 121.91345905, 'abundance': None},
   123: {'mass': 122.91689246, 'abundance': None},
   124: {'mass': 123.917659772, 'abundance': None},
   125: {'mass': 124.92125759, 'abundance': None},
   126: {'mass': 125.92243029, 'abundance': None},
   127: {'mass': 126.926203291, 'abundance': None},
   128: {'mass': 127.927816778, 'abundance': None},
   129: {'mass': 128.932235597, 'abundance': None},
   130: {'mass': 129.934387563, 'abundance': None},
   131: {'mass': 130.94072774, 'abundance': None},
   132: {'mass': 131.945823136, 'abundance': None},
   133: {'mass': 132.952614, 'abundance': None},
   134: {'mass': 133.957638, 'abundance': None},
   135: {'mass': 134.964766, 'abundance': None}},
  'color': '#FFD98F'},
 'In': {'default': 115,
  'vdw': 1.93,
  'isotopes': {96: {'mass': 95.959109, 'abundance': None},
   97: {'mass': 96.949125, 'abundance': None},
   98: {'mass': 97.942129, 'abundance': None},
   99: {'mass': 98.93411, 'abundance': None},
   100: {'mass': 99.931101929, 'abundance': None},
   101: {'mass': 100.926414025, 'abundance': None},
   102: {'mass': 101.924105911, 'abundance': None},
   103: {'mass': 102.91987883, 'abundance': None},
   104: {'mass': 103.918214538, 'abundance': None},
   105: {'mass': 104.914502322, 'abundance': None},
   106: {'mass': 105.913463596, 'abundance': None},
   107: {'mass': 106.910287497, 'abundance': None},
   108: {'mass': 107.909693654, 'abundance': None},
   109: {'mass': 108.907149679, 'abundance': None},
   110: {'mass': 109.907170674, 'abundance': None},
   111: {'mass': 110.905107236, 'abundance': None},
   112: {'mass': 111.905538718, 'abundance': None},
   113: {'mass': 112.904060451, 'abundance': 4.281},
   114: {'mass': 113.904916405, 'abundance': None},
   115: {'mass': 114.903878772, 'abundance': 95.719},
   116: {'mass': 115.905259992, 'abundance': None},
   117: {'mass': 116.904515729, 'abundance': None},
   118: {'mass': 117.906356705, 'abundance': None},
   119: {'mass': 118.905851622, 'abundance': None},
   120: {'mass': 119.907967489, 'abundance': None},
   121: {'mass': 120.907852778, 'abundance': None},
   122: {'mass': 121.910282458, 'abundance': None},
   123: {'mass': 122.910435252, 'abundance': None},
   124: {'mass': 123.913184873, 'abundance': None},
   125: {'mass': 124.913673841, 'abundance': None},
   126: {'mass': 125.916468202, 'abundance': None},
   127: {'mass': 126.91746604, 'abundance': None},
   128: {'mass': 127.920353637, 'abundance': None},
   129: {'mass': 128.921808534, 'abundance': None},
   130: {'mass': 129.924952257, 'abundance': None},
   131: {'mass': 130.926972839, 'abundance': None},
   132: {'mass': 131.932998444, 'abundance': None},
   133: {'mass': 132.938067, 'abundance': None},
   134: {'mass': 133.944208, 'abundance': None},
   135: {'mass': 134.949425, 'abundance': None},
   136: {'mass': 135.956017, 'abundance': None},
   137: {'mass': 136.961535, 'abundance': None}},
  'color': '#A67573'},
 'Sn': {'default': 120,
  'vdw': 2.17,
  'isotopes': {99: {'mass': 98.948495, 'abundance': None},
   100: {'mass': 99.938648944, 'abundance': None},
   101: {'mass': 100.935259252, 'abundance': None},
   102: {'mass': 101.930289525, 'abundance': None},
   103: {'mass': 102.927973, 'abundance': None},
   104: {'mass': 103.923105195, 'abundance': None},
   105: {'mass': 104.921268421, 'abundance': None},
   106: {'mass': 105.916957394, 'abundance': None},
   107: {'mass': 106.915713649, 'abundance': None},
   108: {'mass': 107.91189429, 'abundance': None},
   109: {'mass': 108.911292857, 'abundance': None},
   110: {'mass': 109.907844835, 'abundance': None},
   111: {'mass': 110.907741143, 'abundance': None},
   112: {'mass': 111.904824894, 'abundance': 0.97},
   113: {'mass': 112.905175857, 'abundance': None},
   114: {'mass': 113.90278013, 'abundance': 0.66},
   115: {'mass': 114.903344695, 'abundance': 0.34},
   116: {'mass': 115.901742825, 'abundance': 14.54},
   117: {'mass': 116.902954036, 'abundance': 7.68},
   118: {'mass': 117.90160663, 'abundance': 24.22},
   119: {'mass': 118.903311266, 'abundance': 8.59},
   120: {'mass': 119.902202557, 'abundance': 32.58},
   121: {'mass': 120.904243488, 'abundance': None},
   122: {'mass': 121.903445494, 'abundance': 4.63},
   123: {'mass': 122.905727065, 'abundance': None},
   124: {'mass': 123.905279619, 'abundance': 5.79},
   125: {'mass': 124.90778937, 'abundance': None},
   126: {'mass': 125.907658958, 'abundance': None},
   127: {'mass': 126.910391726, 'abundance': None},
   128: {'mass': 127.910507828, 'abundance': None},
   129: {'mass': 128.91348244, 'abundance': None},
   130: {'mass': 129.913974531, 'abundance': None},
   131: {'mass': 130.917053067, 'abundance': None},
   132: {'mass': 131.917823898, 'abundance': None},
   133: {'mass': 132.923913753, 'abundance': None},
   134: {'mass': 133.92868043, 'abundance': None},
   135: {'mass': 134.934908603, 'abundance': None},
   136: {'mass': 135.939699, 'abundance': None},
   137: {'mass': 136.946162, 'abundance': None},
   138: {'mass': 137.951143, 'abundance': None},
   139: {'mass': 138.957799, 'abundance': None},
   140: {'mass': 139.962973, 'abundance': None}},
  'color': '#668080'},
 'Sb': {'default': 121,
  'vdw': 2.06,
  'isotopes': {102: {'mass': 101.945142, 'abundance': None},
   103: {'mass': 102.939162, 'abundance': None},
   104: {'mass': 103.936344, 'abundance': None},
   105: {'mass': 104.931276547, 'abundance': None},
   106: {'mass': 105.928637979, 'abundance': None},
   107: {'mass': 106.924150621, 'abundance': None},
   108: {'mass': 107.922226731, 'abundance': None},
   109: {'mass': 108.918141203, 'abundance': None},
   110: {'mass': 109.916854283, 'abundance': None},
   111: {'mass': 110.913218187, 'abundance': None},
   112: {'mass': 111.912399903, 'abundance': None},
   113: {'mass': 112.909374664, 'abundance': None},
   114: {'mass': 113.909289155, 'abundance': None},
   115: {'mass': 114.906598, 'abundance': None},
   116: {'mass': 115.906792732, 'abundance': None},
   117: {'mass': 116.904841519, 'abundance': None},
   118: {'mass': 117.905532194, 'abundance': None},
   119: {'mass': 118.903944062, 'abundance': None},
   120: {'mass': 119.905080308, 'abundance': None},
   121: {'mass': 120.903811353, 'abundance': 57.21},
   122: {'mass': 121.905169335, 'abundance': None},
   123: {'mass': 122.904215292, 'abundance': 42.79},
   124: {'mass': 123.905937065, 'abundance': None},
   125: {'mass': 124.905254264, 'abundance': None},
   126: {'mass': 125.907253158, 'abundance': None},
   127: {'mass': 126.906925557, 'abundance': None},
   128: {'mass': 127.909146121, 'abundance': None},
   129: {'mass': 128.909146623, 'abundance': None},
   130: {'mass': 129.911662686, 'abundance': None},
   131: {'mass': 130.911989339, 'abundance': None},
   132: {'mass': 131.914508013, 'abundance': None},
   133: {'mass': 132.915272128, 'abundance': None},
   134: {'mass': 133.920537334, 'abundance': None},
   135: {'mass': 134.925184354, 'abundance': None},
   136: {'mass': 135.930749009, 'abundance': None},
   137: {'mass': 136.935522519, 'abundance': None},
   138: {'mass': 137.941331, 'abundance': None},
   139: {'mass': 138.946269, 'abundance': None},
   140: {'mass': 139.952345, 'abundance': None},
   141: {'mass': 140.957552, 'abundance': None},
   142: {'mass': 141.963918, 'abundance': None}},
  'color': '#9E63B5'},
 'Te': {'default': 130,
  'vdw': 2.06,
  'isotopes': {104: {'mass': 103.946723408, 'abundance': None},
   105: {'mass': 104.943304516, 'abundance': None},
   106: {'mass': 105.937498521, 'abundance': None},
   107: {'mass': 106.934882, 'abundance': None},
   108: {'mass': 107.929380469, 'abundance': None},
   109: {'mass': 108.927304532, 'abundance': None},
   110: {'mass': 109.922458102, 'abundance': None},
   111: {'mass': 110.921000587, 'abundance': None},
   112: {'mass': 111.916727848, 'abundance': None},
   113: {'mass': 112.915891, 'abundance': None},
   114: {'mass': 113.91208782, 'abundance': None},
   115: {'mass': 114.911902, 'abundance': None},
   116: {'mass': 115.908465558, 'abundance': None},
   117: {'mass': 116.908646227, 'abundance': None},
   118: {'mass': 117.905860104, 'abundance': None},
   119: {'mass': 118.906405699, 'abundance': None},
   120: {'mass': 119.904065779, 'abundance': 0.09},
   121: {'mass': 120.904945065, 'abundance': None},
   122: {'mass': 121.903044708, 'abundance': 2.55},
   123: {'mass': 122.904271022, 'abundance': 0.89},
   124: {'mass': 123.902818341, 'abundance': 4.74},
   125: {'mass': 124.904431178, 'abundance': 7.07},
   126: {'mass': 125.903312144, 'abundance': 8.84},
   127: {'mass': 126.905226993, 'abundance': None},
   128: {'mass': 127.904461237, 'abundance': 31.74},
   129: {'mass': 128.906596419, 'abundance': None},
   130: {'mass': 129.906222745, 'abundance': 34.08},
   131: {'mass': 130.90852221, 'abundance': None},
   132: {'mass': 131.908546713, 'abundance': None},
   133: {'mass': 132.91096333, 'abundance': None},
   134: {'mass': 133.911396376, 'abundance': None},
   135: {'mass': 134.916554715, 'abundance': None},
   136: {'mass': 135.92010118, 'abundance': None},
   137: {'mass': 136.925599354, 'abundance': None},
   138: {'mass': 137.929472452, 'abundance': None},
   139: {'mass': 138.935367191, 'abundance': None},
   140: {'mass': 139.939487057, 'abundance': None},
   141: {'mass': 140.945604, 'abundance': None},
   142: {'mass': 141.950027, 'abundance': None},
   143: {'mass': 142.956489, 'abundance': None},
   144: {'mass': 143.961116, 'abundance': None},
   145: {'mass': 144.967783, 'abundance': None}},
  'color': '#D47A00'},
 'I': {'default': 127,
  'vdw': 1.98,
  'isotopes': {106: {'mass': 105.953516, 'abundance': None},
   107: {'mass': 106.946935, 'abundance': None},
   108: {'mass': 107.943348, 'abundance': None},
   109: {'mass': 108.938086022, 'abundance': None},
   110: {'mass': 109.935085102, 'abundance': None},
   111: {'mass': 110.930269236, 'abundance': None},
   112: {'mass': 111.928004548, 'abundance': None},
   113: {'mass': 112.923650062, 'abundance': None},
   114: {'mass': 113.9220189, 'abundance': None},
   115: {'mass': 114.918048, 'abundance': None},
   116: {'mass': 115.916885513, 'abundance': None},
   117: {'mass': 116.913645649, 'abundance': None},
   118: {'mass': 117.913074, 'abundance': None},
   119: {'mass': 118.91006091, 'abundance': None},
   120: {'mass': 119.910093729, 'abundance': None},
   121: {'mass': 120.907411492, 'abundance': None},
   122: {'mass': 121.907590094, 'abundance': None},
   123: {'mass': 122.905589753, 'abundance': None},
   124: {'mass': 123.906210297, 'abundance': None},
   125: {'mass': 124.90463061, 'abundance': None},
   126: {'mass': 125.905624205, 'abundance': None},
   127: {'mass': 126.904472592, 'abundance': 100.0},
   128: {'mass': 127.905809355, 'abundance': None},
   129: {'mass': 128.904983643, 'abundance': None},
   130: {'mass': 129.906670168, 'abundance': None},
   131: {'mass': 130.906126375, 'abundance': None},
   132: {'mass': 131.907993511, 'abundance': None},
   133: {'mass': 132.9078284, 'abundance': None},
   134: {'mass': 133.90977566, 'abundance': None},
   135: {'mass': 134.910059355, 'abundance': None},
   136: {'mass': 135.914604693, 'abundance': None},
   137: {'mass': 136.918028178, 'abundance': None},
   138: {'mass': 137.922726392, 'abundance': None},
   139: {'mass': 138.9264934, 'abundance': None},
   140: {'mass': 139.931715914, 'abundance': None},
   141: {'mass': 140.935666081, 'abundance': None},
   142: {'mass': 141.941166595, 'abundance': None},
   143: {'mass': 142.945475, 'abundance': None},
   144: {'mass': 143.951336, 'abundance': None},
   145: {'mass': 144.955845, 'abundance': None},
   146: {'mass': 145.961846, 'abundance': None},
   147: {'mass': 146.966505, 'abundance': None}},
  'color': '#940094'},
 'Xe': {'default': 132,
  'vdw': 2.16,
  'isotopes': {108: {'mass': 107.954232285, 'abundance': None},
   109: {'mass': 108.950434955, 'abundance': None},
   110: {'mass': 109.944258759, 'abundance': None},
   111: {'mass': 110.94147, 'abundance': None},
   112: {'mass': 111.935559068, 'abundance': None},
   113: {'mass': 112.933221663, 'abundance': None},
   114: {'mass': 113.927980329, 'abundance': None},
   115: {'mass': 114.926293943, 'abundance': None},
   116: {'mass': 115.921580955, 'abundance': None},
   117: {'mass': 116.920358758, 'abundance': None},
   118: {'mass': 117.916178678, 'abundance': None},
   119: {'mass': 118.915410641, 'abundance': None},
   120: {'mass': 119.911784267, 'abundance': None},
   121: {'mass': 120.911453012, 'abundance': None},
   122: {'mass': 121.908367655, 'abundance': None},
   123: {'mass': 122.908482235, 'abundance': None},
   124: {'mass': 123.905885174, 'abundance': 0.095},
   125: {'mass': 124.90638764, 'abundance': None},
   126: {'mass': 125.904297422, 'abundance': 0.089},
   127: {'mass': 126.905183636, 'abundance': None},
   128: {'mass': 127.90353075341, 'abundance': 1.91},
   129: {'mass': 128.90478085742, 'abundance': 26.401},
   130: {'mass': 129.903509346, 'abundance': 4.071},
   131: {'mass': 130.90508412808, 'abundance': 21.232},
   132: {'mass': 131.90415508346, 'abundance': 26.909},
   133: {'mass': 132.905910748, 'abundance': None},
   134: {'mass': 133.90539303, 'abundance': 10.436},
   135: {'mass': 134.907231441, 'abundance': None},
   136: {'mass': 135.907214474, 'abundance': 8.857},
   137: {'mass': 136.911557771, 'abundance': None},
   138: {'mass': 137.914146268, 'abundance': None},
   139: {'mass': 138.9187922, 'abundance': None},
   140: {'mass': 139.921645814, 'abundance': None},
   141: {'mass': 140.926787181, 'abundance': None},
   142: {'mass': 141.929973095, 'abundance': None},
   143: {'mass': 142.93536955, 'abundance': None},
   144: {'mass': 143.938945076, 'abundance': None},
   145: {'mass': 144.944719631, 'abundance': None},
   146: {'mass': 145.948518245, 'abundance': None},
   147: {'mass': 146.954482, 'abundance': None},
   148: {'mass': 147.958508, 'abundance': None},
   149: {'mass': 148.964573, 'abundance': None},
   150: {'mass': 149.968878, 'abundance': None}},
  'color': '#429EB0'},
 'Cs': {'default': 133,
  'vdw': 3.43,
  'isotopes': {111: {'mass': 110.953945, 'abundance': None},
   112: {'mass': 111.950172, 'abundance': None},
   113: {'mass': 112.944428484, 'abundance': None},
   114: {'mass': 113.941292244, 'abundance': None},
   115: {'mass': 114.93591, 'abundance': None},
   116: {'mass': 115.933395, 'abundance': None},
   117: {'mass': 116.928616723, 'abundance': None},
   118: {'mass': 117.926559517, 'abundance': None},
   119: {'mass': 118.922377327, 'abundance': None},
   120: {'mass': 119.920677277, 'abundance': None},
   121: {'mass': 120.917227235, 'abundance': None},
   122: {'mass': 121.916108144, 'abundance': None},
   123: {'mass': 122.91299606, 'abundance': None},
   124: {'mass': 123.912247366, 'abundance': None},
   125: {'mass': 124.909725953, 'abundance': None},
   126: {'mass': 125.909445821, 'abundance': None},
   127: {'mass': 126.907417527, 'abundance': None},
   128: {'mass': 127.907748452, 'abundance': None},
   129: {'mass': 128.90606591, 'abundance': None},
   130: {'mass': 129.906709281, 'abundance': None},
   131: {'mass': 130.905468457, 'abundance': None},
   132: {'mass': 131.90643774, 'abundance': None},
   133: {'mass': 132.905451958, 'abundance': 100.0},
   134: {'mass': 133.906718501, 'abundance': None},
   135: {'mass': 134.905976907, 'abundance': None},
   136: {'mass': 135.907311431, 'abundance': None},
   137: {'mass': 136.907089296, 'abundance': None},
   138: {'mass': 137.911017119, 'abundance': None},
   139: {'mass': 138.913363822, 'abundance': None},
   140: {'mass': 139.917283707, 'abundance': None},
   141: {'mass': 140.920045279, 'abundance': None},
   142: {'mass': 141.924299514, 'abundance': None},
   143: {'mass': 142.927347346, 'abundance': None},
   144: {'mass': 143.932075402, 'abundance': None},
   145: {'mass': 144.935528927, 'abundance': None},
   146: {'mass': 145.940621867, 'abundance': None},
   147: {'mass': 146.944261512, 'abundance': None},
   148: {'mass': 147.949639026, 'abundance': None},
   149: {'mass': 148.953516, 'abundance': None},
   150: {'mass': 149.959023, 'abundance': None},
   151: {'mass': 150.963199, 'abundance': None},
   152: {'mass': 151.968728, 'abundance': None}},
  'color': '#57178F'},
 'Ba': {'default': 138,
  'vdw': 2.68,
  'isotopes': {113: {'mass': 112.95737, 'abundance': None},
   114: {'mass': 113.950718489, 'abundance': None},
   115: {'mass': 114.947482, 'abundance': None},
   116: {'mass': 115.941621, 'abundance': None},
   117: {'mass': 116.938316403, 'abundance': None},
   118: {'mass': 117.933226, 'abundance': None},
   119: {'mass': 118.930659683, 'abundance': None},
   120: {'mass': 119.926044997, 'abundance': None},
   121: {'mass': 120.924052286, 'abundance': None},
   122: {'mass': 121.919904, 'abundance': None},
   123: {'mass': 122.91878106, 'abundance': None},
   124: {'mass': 123.915093627, 'abundance': None},
   125: {'mass': 124.91447184, 'abundance': None},
   126: {'mass': 125.911250202, 'abundance': None},
   127: {'mass': 126.911091272, 'abundance': None},
   128: {'mass': 127.908352446, 'abundance': None},
   129: {'mass': 128.908683409, 'abundance': None},
   130: {'mass': 129.906326002, 'abundance': 0.11},
   131: {'mass': 130.906946315, 'abundance': None},
   132: {'mass': 131.905061231, 'abundance': 0.1},
   133: {'mass': 132.906007443, 'abundance': None},
   134: {'mass': 133.904508249, 'abundance': 2.42},
   135: {'mass': 134.905688447, 'abundance': 6.59},
   136: {'mass': 135.9045758, 'abundance': 7.85},
   137: {'mass': 136.905827207, 'abundance': 11.23},
   138: {'mass': 137.905247059, 'abundance': 71.7},
   139: {'mass': 138.908841164, 'abundance': None},
   140: {'mass': 139.910608231, 'abundance': None},
   141: {'mass': 140.914403653, 'abundance': None},
   142: {'mass': 141.916432904, 'abundance': None},
   143: {'mass': 142.920625149, 'abundance': None},
   144: {'mass': 143.922954821, 'abundance': None},
   145: {'mass': 144.9275184, 'abundance': None},
   146: {'mass': 145.9303632, 'abundance': None},
   147: {'mass': 146.9353039, 'abundance': None},
   148: {'mass': 147.938223, 'abundance': None},
   149: {'mass': 148.943284, 'abundance': None},
   150: {'mass': 149.9464411, 'abundance': None},
   151: {'mass': 150.951755, 'abundance': None},
   152: {'mass': 151.95533, 'abundance': None},
   153: {'mass': 152.960848, 'abundance': None},
   154: {'mass': 153.964659, 'abundance': None}},
  'color': '#00C900'},
 'La': {'default': 139,
  'vdw': 2.43,
  'isotopes': {116: {'mass': 115.957005, 'abundance': None},
   117: {'mass': 116.950326, 'abundance': None},
   118: {'mass': 117.946731, 'abundance': None},
   119: {'mass': 118.940934, 'abundance': None},
   120: {'mass': 119.938196, 'abundance': None},
   121: {'mass': 120.933236, 'abundance': None},
   122: {'mass': 121.93071, 'abundance': None},
   123: {'mass': 122.9263, 'abundance': None},
   124: {'mass': 123.924574275, 'abundance': None},
   125: {'mass': 124.920815931, 'abundance': None},
   126: {'mass': 125.919512667, 'abundance': None},
   127: {'mass': 126.916375083, 'abundance': None},
   128: {'mass': 127.915592123, 'abundance': None},
   129: {'mass': 128.912695592, 'abundance': None},
   130: {'mass': 129.912369413, 'abundance': None},
   131: {'mass': 130.91007, 'abundance': None},
   132: {'mass': 131.910119047, 'abundance': None},
   133: {'mass': 132.908218, 'abundance': None},
   134: {'mass': 133.908514011, 'abundance': None},
   135: {'mass': 134.906984427, 'abundance': None},
   136: {'mass': 135.907634962, 'abundance': None},
   137: {'mass': 136.906450438, 'abundance': None},
   138: {'mass': 137.907124041, 'abundance': 0.08881},
   139: {'mass': 138.906362927, 'abundance': 99.91119},
   140: {'mass': 139.909487285, 'abundance': None},
   141: {'mass': 140.910971155, 'abundance': None},
   142: {'mass': 141.91409076, 'abundance': None},
   143: {'mass': 142.916079482, 'abundance': None},
   144: {'mass': 143.919645589, 'abundance': None},
   145: {'mass': 144.921808065, 'abundance': None},
   146: {'mass': 145.925688017, 'abundance': None},
   147: {'mass': 146.9284178, 'abundance': None},
   148: {'mass': 147.9326794, 'abundance': None},
   149: {'mass': 148.935351259, 'abundance': None},
   150: {'mass': 149.9395475, 'abundance': None},
   151: {'mass': 150.942769, 'abundance': None},
   152: {'mass': 151.947085, 'abundance': None},
   153: {'mass': 152.950553, 'abundance': None},
   154: {'mass': 153.955416, 'abundance': None},
   155: {'mass': 154.95928, 'abundance': None},
   156: {'mass': 155.964519, 'abundance': None},
   157: {'mass': 156.968792, 'abundance': None}},
  'color': '#70D4FF'},
 'Ce': {'default': 140,
  'vdw': 2.42,
  'isotopes': {119: {'mass': 118.952957, 'abundance': None},
   120: {'mass': 119.946613, 'abundance': None},
   121: {'mass': 120.943435, 'abundance': None},
   122: {'mass': 121.93787, 'abundance': None},
   123: {'mass': 122.93528, 'abundance': None},
   124: {'mass': 123.93031, 'abundance': None},
   125: {'mass': 124.92844, 'abundance': None},
   126: {'mass': 125.923971, 'abundance': None},
   127: {'mass': 126.922727, 'abundance': None},
   128: {'mass': 127.918911, 'abundance': None},
   129: {'mass': 128.918102, 'abundance': None},
   130: {'mass': 129.914736, 'abundance': None},
   131: {'mass': 130.914429465, 'abundance': None},
   132: {'mass': 131.911466226, 'abundance': None},
   133: {'mass': 132.911520402, 'abundance': None},
   134: {'mass': 133.908928142, 'abundance': None},
   135: {'mass': 134.909160662, 'abundance': None},
   136: {'mass': 135.907129256, 'abundance': 0.186},
   137: {'mass': 136.907762416, 'abundance': None},
   138: {'mass': 137.90599418, 'abundance': 0.251},
   139: {'mass': 138.906647029, 'abundance': None},
   140: {'mass': 139.905448433, 'abundance': 88.449},
   141: {'mass': 140.908285991, 'abundance': None},
   142: {'mass': 141.909250208, 'abundance': 11.114},
   143: {'mass': 142.912391953, 'abundance': None},
   144: {'mass': 143.913652763, 'abundance': None},
   145: {'mass': 144.917265113, 'abundance': None},
   146: {'mass': 145.918812294, 'abundance': None},
   147: {'mass': 146.9226899, 'abundance': None},
   148: {'mass': 147.924424186, 'abundance': None},
   149: {'mass': 148.9284269, 'abundance': None},
   150: {'mass': 149.930384032, 'abundance': None},
   151: {'mass': 150.9342722, 'abundance': None},
   152: {'mass': 151.936682, 'abundance': None},
   153: {'mass': 152.941052, 'abundance': None},
   154: {'mass': 153.94394, 'abundance': None},
   155: {'mass': 154.948706, 'abundance': None},
   156: {'mass': 155.951884, 'abundance': None},
   157: {'mass': 156.957133, 'abundance': None},
   158: {'mass': 157.960773, 'abundance': None},
   159: {'mass': 158.966355, 'abundance': None}},
  'color': '#FFFFC7'},
 'Pr': {'default': 141,
  'vdw': 2.4,
  'isotopes': {121: {'mass': 120.955393, 'abundance': None},
   122: {'mass': 121.951927, 'abundance': None},
   123: {'mass': 122.946076, 'abundance': None},
   124: {'mass': 123.94294, 'abundance': None},
   125: {'mass': 124.937659, 'abundance': None},
   126: {'mass': 125.93524, 'abundance': None},
   127: {'mass': 126.93071, 'abundance': None},
   128: {'mass': 127.928791, 'abundance': None},
   129: {'mass': 128.925095, 'abundance': None},
   130: {'mass': 129.92359, 'abundance': None},
   131: {'mass': 130.92023496, 'abundance': None},
   132: {'mass': 131.91924, 'abundance': None},
   133: {'mass': 132.916330558, 'abundance': None},
   134: {'mass': 133.915696729, 'abundance': None},
   135: {'mass': 134.913111772, 'abundance': None},
   136: {'mass': 135.91267747, 'abundance': None},
   137: {'mass': 136.910679183, 'abundance': None},
   138: {'mass': 137.910757495, 'abundance': None},
   139: {'mass': 138.9089327, 'abundance': None},
   140: {'mass': 139.9090856, 'abundance': None},
   141: {'mass': 140.907659604, 'abundance': 100.0},
   142: {'mass': 141.91005164, 'abundance': None},
   143: {'mass': 142.910822624, 'abundance': None},
   144: {'mass': 143.913310682, 'abundance': None},
   145: {'mass': 144.914517987, 'abundance': None},
   146: {'mass': 145.91768763, 'abundance': None},
   147: {'mass': 146.919007438, 'abundance': None},
   148: {'mass': 147.922129992, 'abundance': None},
   149: {'mass': 148.9237361, 'abundance': None},
   150: {'mass': 149.926676391, 'abundance': None},
   151: {'mass': 150.928309066, 'abundance': None},
   152: {'mass': 151.9315529, 'abundance': None},
   153: {'mass': 152.933903511, 'abundance': None},
   154: {'mass': 153.937885165, 'abundance': None},
   155: {'mass': 154.940509193, 'abundance': None},
   156: {'mass': 155.9447669, 'abundance': None},
   157: {'mass': 156.9480031, 'abundance': None},
   158: {'mass': 157.952603, 'abundance': None},
   159: {'mass': 158.956232, 'abundance': None},
   160: {'mass': 159.961138, 'abundance': None},
   161: {'mass': 160.965121, 'abundance': None}},
  'color': '#D9FFC7'},
 'Nd': {'default': 142,
  'vdw': 2.39,
  'isotopes': {124: {'mass': 123.951873, 'abundance': None},
   125: {'mass': 124.948395, 'abundance': None},
   126: {'mass': 125.942694, 'abundance': None},
   127: {'mass': 126.939978, 'abundance': None},
   128: {'mass': 127.935018, 'abundance': None},
   129: {'mass': 128.933038, 'abundance': None},
   130: {'mass': 129.928506, 'abundance': None},
   131: {'mass': 130.92724802, 'abundance': None},
   132: {'mass': 131.923321237, 'abundance': None},
   133: {'mass': 132.922348, 'abundance': None},
   134: {'mass': 133.918790207, 'abundance': None},
   135: {'mass': 134.918181318, 'abundance': None},
   136: {'mass': 135.914976061, 'abundance': None},
   137: {'mass': 136.914563099, 'abundance': None},
   138: {'mass': 137.911950938, 'abundance': None},
   139: {'mass': 138.911951208, 'abundance': None},
   140: {'mass': 139.90954613, 'abundance': None},
   141: {'mass': 140.90961669, 'abundance': None},
   142: {'mass': 141.907728824, 'abundance': 27.153},
   143: {'mass': 142.909819815, 'abundance': 12.173},
   144: {'mass': 143.910092798, 'abundance': 23.798},
   145: {'mass': 144.912579151, 'abundance': 8.293},
   146: {'mass': 145.913122459, 'abundance': 17.189},
   147: {'mass': 146.916105969, 'abundance': None},
   148: {'mass': 147.916899027, 'abundance': 5.756},
   149: {'mass': 148.920154583, 'abundance': None},
   150: {'mass': 149.920901322, 'abundance': 5.638},
   151: {'mass': 150.923839363, 'abundance': None},
   152: {'mass': 151.924691242, 'abundance': None},
   153: {'mass': 152.927717868, 'abundance': None},
   154: {'mass': 153.929597404, 'abundance': None},
   155: {'mass': 154.933135598, 'abundance': None},
   156: {'mass': 155.935370358, 'abundance': None},
   157: {'mass': 156.939351074, 'abundance': None},
   158: {'mass': 157.94220562, 'abundance': None},
   159: {'mass': 158.946619085, 'abundance': None},
   160: {'mass': 159.949839172, 'abundance': None},
   161: {'mass': 160.954664, 'abundance': None},
   162: {'mass': 161.958121, 'abundance': None},
   163: {'mass': 162.963414, 'abundance': None}},
  'color': '#C7FFC7'},
 'Pm': {'default': None,
  'vdw': 2.38,
  'isotopes': {126: {'mass': 125.957327, 'abundance': None},
   127: {'mass': 126.951358, 'abundance': None},
   128: {'mass': 127.948234, 'abundance': None},
   129: {'mass': 128.942909, 'abundance': None},
   130: {'mass': 129.940451, 'abundance': None},
   131: {'mass': 130.935834, 'abundance': None},
   132: {'mass': 131.93384, 'abundance': None},
   133: {'mass': 132.929782, 'abundance': None},
   134: {'mass': 133.928326, 'abundance': None},
   135: {'mass': 134.924785, 'abundance': None},
   136: {'mass': 135.923595949, 'abundance': None},
   137: {'mass': 136.920479519, 'abundance': None},
   138: {'mass': 137.919576119, 'abundance': None},
   139: {'mass': 138.916799228, 'abundance': None},
   140: {'mass': 139.916035918, 'abundance': None},
   141: {'mass': 140.913555081, 'abundance': None},
   142: {'mass': 141.912890982, 'abundance': None},
   143: {'mass': 142.910938068, 'abundance': None},
   144: {'mass': 143.912596208, 'abundance': None},
   145: {'mass': 144.912755748, 'abundance': None},
   146: {'mass': 145.91470224, 'abundance': None},
   147: {'mass': 146.915144944, 'abundance': None},
   148: {'mass': 147.917481091, 'abundance': None},
   149: {'mass': 148.918341507, 'abundance': None},
   150: {'mass': 149.920990014, 'abundance': None},
   151: {'mass': 150.921216613, 'abundance': None},
   152: {'mass': 151.923505185, 'abundance': None},
   153: {'mass': 152.924156252, 'abundance': None},
   154: {'mass': 153.926712791, 'abundance': None},
   155: {'mass': 154.928136951, 'abundance': None},
   156: {'mass': 155.931114059, 'abundance': None},
   157: {'mass': 156.933121298, 'abundance': None},
   158: {'mass': 157.936546948, 'abundance': None},
   159: {'mass': 158.939286409, 'abundance': None},
   160: {'mass': 159.943215272, 'abundance': None},
   161: {'mass': 160.946229837, 'abundance': None},
   162: {'mass': 161.950574, 'abundance': None},
   163: {'mass': 162.953881, 'abundance': None},
   164: {'mass': 163.958819, 'abundance': None},
   165: {'mass': 164.96278, 'abundance': None}},
  'color': '#A3FFC7'},
 'Sm': {'default': 152,
  'vdw': 2.36,
  'isotopes': {128: {'mass': 127.957971, 'abundance': None},
   129: {'mass': 128.954557, 'abundance': None},
   130: {'mass': 129.948792, 'abundance': None},
   131: {'mass': 130.946022, 'abundance': None},
   132: {'mass': 131.940805, 'abundance': None},
   133: {'mass': 132.93856, 'abundance': None},
   134: {'mass': 133.93411, 'abundance': None},
   135: {'mass': 134.93252, 'abundance': None},
   136: {'mass': 135.928275553, 'abundance': None},
   137: {'mass': 136.927007959, 'abundance': None},
   138: {'mass': 137.923243988, 'abundance': None},
   139: {'mass': 138.922296631, 'abundance': None},
   140: {'mass': 139.918994714, 'abundance': None},
   141: {'mass': 140.918481545, 'abundance': None},
   142: {'mass': 141.915209415, 'abundance': None},
   143: {'mass': 142.914634848, 'abundance': None},
   144: {'mass': 143.912006285, 'abundance': 3.08},
   145: {'mass': 144.913417157, 'abundance': None},
   146: {'mass': 145.913046835, 'abundance': None},
   147: {'mass': 146.914904401, 'abundance': 15.0},
   148: {'mass': 147.914829233, 'abundance': 11.25},
   149: {'mass': 148.917191211, 'abundance': 13.82},
   150: {'mass': 149.917281993, 'abundance': 7.37},
   151: {'mass': 150.919938859, 'abundance': None},
   152: {'mass': 151.919738646, 'abundance': 26.74},
   153: {'mass': 152.922103576, 'abundance': None},
   154: {'mass': 153.922215756, 'abundance': 22.74},
   155: {'mass': 154.924646645, 'abundance': None},
   156: {'mass': 155.925538191, 'abundance': None},
   157: {'mass': 156.928418598, 'abundance': None},
   158: {'mass': 157.929949262, 'abundance': None},
   159: {'mass': 158.93321713, 'abundance': None},
   160: {'mass': 159.935337032, 'abundance': None},
   161: {'mass': 160.939160062, 'abundance': None},
   162: {'mass': 161.941621687, 'abundance': None},
   163: {'mass': 162.945679085, 'abundance': None},
   164: {'mass': 163.948550061, 'abundance': None},
   165: {'mass': 164.95329, 'abundance': None},
   166: {'mass': 165.956575, 'abundance': None},
   167: {'mass': 166.962072, 'abundance': None},
   168: {'mass': 167.966033, 'abundance': None}},
  'color': '#8FFFC7'},
 'Eu': {'default': 153,
  'vdw': 2.35,
  'isotopes': {130: {'mass': 129.964022, 'abundance': None},
   131: {'mass': 130.957634, 'abundance': None},
   132: {'mass': 131.954696, 'abundance': None},
   133: {'mass': 132.94929, 'abundance': None},
   134: {'mass': 133.946537, 'abundance': None},
   135: {'mass': 134.94187, 'abundance': None},
   136: {'mass': 135.93962, 'abundance': None},
   137: {'mass': 136.935430719, 'abundance': None},
   138: {'mass': 137.933709, 'abundance': None},
   139: {'mass': 138.929792307, 'abundance': None},
   140: {'mass': 139.928087633, 'abundance': None},
   141: {'mass': 140.924931734, 'abundance': None},
   142: {'mass': 141.923446719, 'abundance': None},
   143: {'mass': 142.920298678, 'abundance': None},
   144: {'mass': 143.918819481, 'abundance': None},
   145: {'mass': 144.916272659, 'abundance': None},
   146: {'mass': 145.917210852, 'abundance': None},
   147: {'mass': 146.91675244, 'abundance': None},
   148: {'mass': 147.918091288, 'abundance': None},
   149: {'mass': 148.917936875, 'abundance': None},
   150: {'mass': 149.919707092, 'abundance': None},
   151: {'mass': 150.919856606, 'abundance': 47.81},
   152: {'mass': 151.92175098, 'abundance': None},
   153: {'mass': 152.921236789, 'abundance': 52.19},
   154: {'mass': 153.922985699, 'abundance': None},
   155: {'mass': 154.922899847, 'abundance': None},
   156: {'mass': 155.924762976, 'abundance': None},
   157: {'mass': 156.925432556, 'abundance': None},
   158: {'mass': 157.927782192, 'abundance': None},
   159: {'mass': 158.929099512, 'abundance': None},
   160: {'mass': 159.931836982, 'abundance': None},
   161: {'mass': 160.933663991, 'abundance': None},
   162: {'mass': 161.936958329, 'abundance': None},
   163: {'mass': 162.93926551, 'abundance': None},
   164: {'mass': 163.942852943, 'abundance': None},
   165: {'mass': 164.94554007, 'abundance': None},
   166: {'mass': 165.949813, 'abundance': None},
   167: {'mass': 166.953011, 'abundance': None},
   168: {'mass': 167.957863, 'abundance': None},
   169: {'mass': 168.961717, 'abundance': None},
   170: {'mass': 169.96687, 'abundance': None}},
  'color': '#61FFC7'},
 'Gd': {'default': 158,
  'vdw': 2.34,
  'isotopes': {133: {'mass': 132.961288, 'abundance': None},
   134: {'mass': 133.955416, 'abundance': None},
   135: {'mass': 134.952496, 'abundance': None},
   136: {'mass': 135.9473, 'abundance': None},
   137: {'mass': 136.94502, 'abundance': None},
   138: {'mass': 137.940247, 'abundance': None},
   139: {'mass': 138.93813, 'abundance': None},
   140: {'mass': 139.933674, 'abundance': None},
   141: {'mass': 140.932126, 'abundance': None},
   142: {'mass': 141.928116, 'abundance': None},
   143: {'mass': 142.926750678, 'abundance': None},
   144: {'mass': 143.922963, 'abundance': None},
   145: {'mass': 144.921710051, 'abundance': None},
   146: {'mass': 145.918318513, 'abundance': None},
   147: {'mass': 146.919101014, 'abundance': None},
   148: {'mass': 147.918121414, 'abundance': None},
   149: {'mass': 148.919347666, 'abundance': None},
   150: {'mass': 149.918663949, 'abundance': None},
   151: {'mass': 150.920354922, 'abundance': None},
   152: {'mass': 151.919798414, 'abundance': 0.2},
   153: {'mass': 152.921756945, 'abundance': None},
   154: {'mass': 153.920872974, 'abundance': 2.18},
   155: {'mass': 154.922629356, 'abundance': 14.8},
   156: {'mass': 155.92213012, 'abundance': 20.47},
   157: {'mass': 156.923967424, 'abundance': 15.65},
   158: {'mass': 157.9241112, 'abundance': 24.84},
   159: {'mass': 158.926395822, 'abundance': None},
   160: {'mass': 159.927061202, 'abundance': 21.86},
   161: {'mass': 160.929676267, 'abundance': None},
   162: {'mass': 161.930991812, 'abundance': None},
   163: {'mass': 162.93409664, 'abundance': None},
   164: {'mass': 163.935916193, 'abundance': None},
   165: {'mass': 164.93931708, 'abundance': None},
   166: {'mass': 165.941630413, 'abundance': None},
   167: {'mass': 166.945490012, 'abundance': None},
   168: {'mass': 167.948309, 'abundance': None},
   169: {'mass': 168.952882, 'abundance': None},
   170: {'mass': 169.956146, 'abundance': None},
   171: {'mass': 170.961127, 'abundance': None},
   172: {'mass': 171.964605, 'abundance': None}},
  'color': '#45FFC7'},
 'Tb': {'default': 159,
  'vdw': 2.33,
  'isotopes': {135: {'mass': 134.964516, 'abundance': None},
   136: {'mass': 135.96146, 'abundance': None},
   137: {'mass': 136.95602, 'abundance': None},
   138: {'mass': 137.953193, 'abundance': None},
   139: {'mass': 138.94833, 'abundance': None},
   140: {'mass': 139.945805048, 'abundance': None},
   141: {'mass': 140.941448, 'abundance': None},
   142: {'mass': 141.939280858, 'abundance': None},
   143: {'mass': 142.935137332, 'abundance': None},
   144: {'mass': 143.933045, 'abundance': None},
   145: {'mass': 144.928717001, 'abundance': None},
   146: {'mass': 145.927252739, 'abundance': None},
   147: {'mass': 146.92405462, 'abundance': None},
   148: {'mass': 147.924275476, 'abundance': None},
   149: {'mass': 148.923253792, 'abundance': None},
   150: {'mass': 149.923664799, 'abundance': None},
   151: {'mass': 150.92310897, 'abundance': None},
   152: {'mass': 151.924081855, 'abundance': None},
   153: {'mass': 152.923441694, 'abundance': None},
   154: {'mass': 153.924683681, 'abundance': None},
   155: {'mass': 154.923509511, 'abundance': None},
   156: {'mass': 155.924754209, 'abundance': None},
   157: {'mass': 156.924031888, 'abundance': None},
   158: {'mass': 157.925419942, 'abundance': None},
   159: {'mass': 158.925353707, 'abundance': 100.0},
   160: {'mass': 159.927174553, 'abundance': None},
   161: {'mass': 160.927576806, 'abundance': None},
   162: {'mass': 161.9292754, 'abundance': None},
   163: {'mass': 162.930653609, 'abundance': None},
   164: {'mass': 163.933327561, 'abundance': None},
   165: {'mass': 164.934955198, 'abundance': None},
   166: {'mass': 165.937939727, 'abundance': None},
   167: {'mass': 166.940007046, 'abundance': None},
   168: {'mass': 167.943337074, 'abundance': None},
   169: {'mass': 168.945807, 'abundance': None},
   170: {'mass': 169.949855, 'abundance': None},
   171: {'mass': 170.953011, 'abundance': None},
   172: {'mass': 171.957391, 'abundance': None},
   173: {'mass': 172.960805, 'abundance': None},
   174: {'mass': 173.965679, 'abundance': None}},
  'color': '#30FFC7'},
 'Dy': {'default': 164,
  'vdw': 2.31,
  'isotopes': {138: {'mass': 137.9625, 'abundance': None},
   139: {'mass': 138.959527, 'abundance': None},
   140: {'mass': 139.95402, 'abundance': None},
   141: {'mass': 140.95128, 'abundance': None},
   142: {'mass': 141.946194, 'abundance': None},
   143: {'mass': 142.943994332, 'abundance': None},
   144: {'mass': 143.939269512, 'abundance': None},
   145: {'mass': 144.937473992, 'abundance': None},
   146: {'mass': 145.932844526, 'abundance': None},
   147: {'mass': 146.931082712, 'abundance': None},
   148: {'mass': 147.927149944, 'abundance': None},
   149: {'mass': 148.927327516, 'abundance': None},
   150: {'mass': 149.925593068, 'abundance': None},
   151: {'mass': 150.926191279, 'abundance': None},
   152: {'mass': 151.924725274, 'abundance': None},
   153: {'mass': 152.925771729, 'abundance': None},
   154: {'mass': 153.92442892, 'abundance': None},
   155: {'mass': 154.925758049, 'abundance': None},
   156: {'mass': 155.924283593, 'abundance': 0.056},
   157: {'mass': 156.925469555, 'abundance': None},
   158: {'mass': 157.924414817, 'abundance': 0.095},
   159: {'mass': 158.925745938, 'abundance': None},
   160: {'mass': 159.925203578, 'abundance': 2.329},
   161: {'mass': 160.926939425, 'abundance': 18.889},
   162: {'mass': 161.926804507, 'abundance': 25.475},
   163: {'mass': 162.928737221, 'abundance': 24.896},
   164: {'mass': 163.929180819, 'abundance': 28.26},
   165: {'mass': 164.931709402, 'abundance': None},
   166: {'mass': 165.93281281, 'abundance': None},
   167: {'mass': 166.935682415, 'abundance': None},
   168: {'mass': 167.937134977, 'abundance': None},
   169: {'mass': 168.940315231, 'abundance': None},
   170: {'mass': 169.94234, 'abundance': None},
   171: {'mass': 170.946312, 'abundance': None},
   172: {'mass': 171.948728, 'abundance': None},
   173: {'mass': 172.953043, 'abundance': None},
   174: {'mass': 173.955845, 'abundance': None},
   175: {'mass': 174.960569, 'abundance': None},
   176: {'mass': 175.963918, 'abundance': None}},
  'color': '#1FFFC7'},
 'Ho': {'default': 165,
  'vdw': 2.3,
  'isotopes': {140: {'mass': 139.968526, 'abundance': None},
   141: {'mass': 140.963108, 'abundance': None},
   142: {'mass': 141.96001, 'abundance': None},
   143: {'mass': 142.95486, 'abundance': None},
   144: {'mass': 143.952109712, 'abundance': None},
   145: {'mass': 144.947267392, 'abundance': None},
   146: {'mass': 145.944993503, 'abundance': None},
   147: {'mass': 146.940142293, 'abundance': None},
   148: {'mass': 147.937743925, 'abundance': None},
   149: {'mass': 148.933820457, 'abundance': None},
   150: {'mass': 149.933498353, 'abundance': None},
   151: {'mass': 150.931698176, 'abundance': None},
   152: {'mass': 151.931717618, 'abundance': None},
   153: {'mass': 152.930206671, 'abundance': None},
   154: {'mass': 153.930606776, 'abundance': None},
   155: {'mass': 154.929103363, 'abundance': None},
   156: {'mass': 155.929641634, 'abundance': None},
   157: {'mass': 156.928251974, 'abundance': None},
   158: {'mass': 157.92894491, 'abundance': None},
   159: {'mass': 158.927718683, 'abundance': None},
   160: {'mass': 159.928735538, 'abundance': None},
   161: {'mass': 160.927861815, 'abundance': None},
   162: {'mass': 161.929102543, 'abundance': None},
   163: {'mass': 162.92874026, 'abundance': None},
   164: {'mass': 163.930240548, 'abundance': None},
   165: {'mass': 164.930329116, 'abundance': 100.0},
   166: {'mass': 165.932291209, 'abundance': None},
   167: {'mass': 166.933140254, 'abundance': None},
   168: {'mass': 167.935523766, 'abundance': None},
   169: {'mass': 168.93687989, 'abundance': None},
   170: {'mass': 169.939626548, 'abundance': None},
   171: {'mass': 170.941472713, 'abundance': None},
   172: {'mass': 171.94473, 'abundance': None},
   173: {'mass': 172.94702, 'abundance': None},
   174: {'mass': 173.950757, 'abundance': None},
   175: {'mass': 174.953516, 'abundance': None},
   176: {'mass': 175.957713, 'abundance': None},
   177: {'mass': 176.961052, 'abundance': None},
   178: {'mass': 177.965507, 'abundance': None}},
  'color': '#00FF9C'},
 'Er': {'default': 166,
  'vdw': 2.29,
  'isotopes': {142: {'mass': 141.970016, 'abundance': None},
   143: {'mass': 142.966548, 'abundance': None},
   144: {'mass': 143.9607, 'abundance': None},
   145: {'mass': 144.957874, 'abundance': None},
   146: {'mass': 145.952418357, 'abundance': None},
   147: {'mass': 146.949964456, 'abundance': None},
   148: {'mass': 147.944735026, 'abundance': None},
   149: {'mass': 148.942306, 'abundance': None},
   150: {'mass': 149.937915524, 'abundance': None},
   151: {'mass': 150.937448567, 'abundance': None},
   152: {'mass': 151.935050347, 'abundance': None},
   153: {'mass': 152.93508635, 'abundance': None},
   154: {'mass': 153.932790799, 'abundance': None},
   155: {'mass': 154.93321571, 'abundance': None},
   156: {'mass': 155.931065926, 'abundance': None},
   157: {'mass': 156.931922652, 'abundance': None},
   158: {'mass': 157.929893474, 'abundance': None},
   159: {'mass': 158.93069079, 'abundance': None},
   160: {'mass': 159.929077193, 'abundance': None},
   161: {'mass': 160.93000353, 'abundance': None},
   162: {'mass': 161.928787299, 'abundance': 0.139},
   163: {'mass': 162.930039908, 'abundance': None},
   164: {'mass': 163.929207739, 'abundance': 1.601},
   165: {'mass': 164.930733482, 'abundance': None},
   166: {'mass': 165.930301067, 'abundance': 33.503},
   167: {'mass': 166.932056192, 'abundance': 22.869},
   168: {'mass': 167.932378282, 'abundance': 26.978},
   169: {'mass': 168.934598444, 'abundance': None},
   170: {'mass': 169.935471933, 'abundance': 14.91},
   171: {'mass': 170.938037372, 'abundance': None},
   172: {'mass': 171.939363461, 'abundance': None},
   173: {'mass': 172.9424, 'abundance': None},
   174: {'mass': 173.94423, 'abundance': None},
   175: {'mass': 174.94777, 'abundance': None},
   176: {'mass': 175.94994, 'abundance': None},
   177: {'mass': 176.95399, 'abundance': None},
   178: {'mass': 177.956779, 'abundance': None},
   179: {'mass': 178.961267, 'abundance': None},
   180: {'mass': 179.96438, 'abundance': None}},
  'color': '#00E675'},
 'Tm': {'default': 169,
  'vdw': 2.27,
  'isotopes': {144: {'mass': 143.976211, 'abundance': None},
   145: {'mass': 144.970389, 'abundance': None},
   146: {'mass': 145.966661, 'abundance': None},
   147: {'mass': 146.961379887, 'abundance': None},
   148: {'mass': 147.958384026, 'abundance': None},
   149: {'mass': 148.952828, 'abundance': None},
   150: {'mass': 149.95009, 'abundance': None},
   151: {'mass': 150.945494433, 'abundance': None},
   152: {'mass': 151.944476, 'abundance': None},
   153: {'mass': 152.942058023, 'abundance': None},
   154: {'mass': 153.941570062, 'abundance': None},
   155: {'mass': 154.939209576, 'abundance': None},
   156: {'mass': 155.938985746, 'abundance': None},
   157: {'mass': 156.936973, 'abundance': None},
   158: {'mass': 157.936979525, 'abundance': None},
   159: {'mass': 158.934975, 'abundance': None},
   160: {'mass': 159.935264177, 'abundance': None},
   161: {'mass': 160.933549, 'abundance': None},
   162: {'mass': 161.934001211, 'abundance': None},
   163: {'mass': 162.932658282, 'abundance': None},
   164: {'mass': 163.933538019, 'abundance': None},
   165: {'mass': 164.932441843, 'abundance': None},
   166: {'mass': 165.933562136, 'abundance': None},
   167: {'mass': 166.932857206, 'abundance': None},
   168: {'mass': 167.934178457, 'abundance': None},
   169: {'mass': 168.934218956, 'abundance': 100.0},
   170: {'mass': 169.935807093, 'abundance': None},
   171: {'mass': 170.936435162, 'abundance': None},
   172: {'mass': 171.938406959, 'abundance': None},
   173: {'mass': 172.93960663, 'abundance': None},
   174: {'mass': 173.942174061, 'abundance': None},
   175: {'mass': 174.94384231, 'abundance': None},
   176: {'mass': 175.946997707, 'abundance': None},
   177: {'mass': 176.948932, 'abundance': None},
   178: {'mass': 177.952506, 'abundance': None},
   179: {'mass': 178.955018, 'abundance': None},
   180: {'mass': 179.959023, 'abundance': None},
   181: {'mass': 180.961954, 'abundance': None},
   182: {'mass': 181.966194, 'abundance': None}},
  'color': '#00D452'},
 'Yb': {'default': 174,
  'vdw': 2.26,
  'isotopes': {148: {'mass': 147.967547, 'abundance': None},
   149: {'mass': 148.964219, 'abundance': None},
   150: {'mass': 149.958314, 'abundance': None},
   151: {'mass': 150.955402453, 'abundance': None},
   152: {'mass': 151.950326699, 'abundance': None},
   153: {'mass': 152.949372, 'abundance': None},
   154: {'mass': 153.946395696, 'abundance': None},
   155: {'mass': 154.945783216, 'abundance': None},
   156: {'mass': 155.942817096, 'abundance': None},
   157: {'mass': 156.942651368, 'abundance': None},
   158: {'mass': 157.939871202, 'abundance': None},
   159: {'mass': 158.940060257, 'abundance': None},
   160: {'mass': 159.93755921, 'abundance': None},
   161: {'mass': 160.937912384, 'abundance': None},
   162: {'mass': 161.935779342, 'abundance': None},
   163: {'mass': 162.936345406, 'abundance': None},
   164: {'mass': 163.934500743, 'abundance': None},
   165: {'mass': 164.935270241, 'abundance': None},
   166: {'mass': 165.933876439, 'abundance': None},
   167: {'mass': 166.934954069, 'abundance': None},
   168: {'mass': 167.933891297, 'abundance': 0.123},
   169: {'mass': 168.935184208, 'abundance': None},
   170: {'mass': 169.934767242, 'abundance': 2.982},
   171: {'mass': 170.936331515, 'abundance': 14.086},
   172: {'mass': 171.936386654, 'abundance': 21.686},
   173: {'mass': 172.938216211, 'abundance': 16.103},
   174: {'mass': 173.938867545, 'abundance': 32.025},
   175: {'mass': 174.941281907, 'abundance': None},
   176: {'mass': 175.942574706, 'abundance': 12.995},
   177: {'mass': 176.945263846, 'abundance': None},
   178: {'mass': 177.9466694, 'abundance': None},
   179: {'mass': 178.94993, 'abundance': None},
   180: {'mass': 179.951991, 'abundance': None},
   181: {'mass': 180.95589, 'abundance': None},
   182: {'mass': 181.958239, 'abundance': None},
   183: {'mass': 182.962426, 'abundance': None},
   184: {'mass': 183.965002, 'abundance': None},
   185: {'mass': 184.969425, 'abundance': None}},
  'color': '#00BF38'},
 'Lu': {'default': 175,
  'vdw': 2.24,
  'isotopes': {150: {'mass': 149.973407, 'abundance': None},
   151: {'mass': 150.967471, 'abundance': None},
   152: {'mass': 151.96412, 'abundance': None},
   153: {'mass': 152.958802248, 'abundance': None},
   154: {'mass': 153.957416, 'abundance': None},
   155: {'mass': 154.954326005, 'abundance': None},
   156: {'mass': 155.953086606, 'abundance': None},
   157: {'mass': 156.950144807, 'abundance': None},
   158: {'mass': 157.94931562, 'abundance': None},
   159: {'mass': 158.946635615, 'abundance': None},
   160: {'mass': 159.946033, 'abundance': None},
   161: {'mass': 160.943572, 'abundance': None},
   162: {'mass': 161.943282776, 'abundance': None},
   163: {'mass': 162.941179, 'abundance': None},
   164: {'mass': 163.941339, 'abundance': None},
   165: {'mass': 164.939406758, 'abundance': None},
   166: {'mass': 165.939859, 'abundance': None},
   167: {'mass': 166.938243, 'abundance': None},
   168: {'mass': 167.938729798, 'abundance': None},
   169: {'mass': 168.937645845, 'abundance': None},
   170: {'mass': 169.93847923, 'abundance': None},
   171: {'mass': 170.937918591, 'abundance': None},
   172: {'mass': 171.93909132, 'abundance': None},
   173: {'mass': 172.938935722, 'abundance': None},
   174: {'mass': 173.94034284, 'abundance': None},
   175: {'mass': 174.940777211, 'abundance': 97.401},
   176: {'mass': 175.942691711, 'abundance': 2.599},
   177: {'mass': 176.94376357, 'abundance': None},
   178: {'mass': 177.945960065, 'abundance': None},
   179: {'mass': 178.947332985, 'abundance': None},
   180: {'mass': 179.949890744, 'abundance': None},
   181: {'mass': 180.951908, 'abundance': None},
   182: {'mass': 181.955158, 'abundance': None},
   183: {'mass': 182.957363, 'abundance': None},
   184: {'mass': 183.96103, 'abundance': None},
   185: {'mass': 184.963542, 'abundance': None},
   186: {'mass': 185.96745, 'abundance': None},
   187: {'mass': 186.970188, 'abundance': None},
   188: {'mass': 187.974428, 'abundance': None}},
  'color': '#00AB24'},
 'Hf': {'default': 180,
  'vdw': 2.23,
  'isotopes': {153: {'mass': 152.970692, 'abundance': None},
   154: {'mass': 153.964863, 'abundance': None},
   155: {'mass': 154.963167, 'abundance': None},
   156: {'mass': 155.959399083, 'abundance': None},
   157: {'mass': 156.958288, 'abundance': None},
   158: {'mass': 157.954801217, 'abundance': None},
   159: {'mass': 158.953995837, 'abundance': None},
   160: {'mass': 159.950682728, 'abundance': None},
   161: {'mass': 160.950277927, 'abundance': None},
   162: {'mass': 161.947215526, 'abundance': None},
   163: {'mass': 162.947107211, 'abundance': None},
   164: {'mass': 163.944370709, 'abundance': None},
   165: {'mass': 164.944567, 'abundance': None},
   166: {'mass': 165.94218, 'abundance': None},
   167: {'mass': 166.9426, 'abundance': None},
   168: {'mass': 167.940568, 'abundance': None},
   169: {'mass': 168.941259, 'abundance': None},
   170: {'mass': 169.939609, 'abundance': None},
   171: {'mass': 170.940492, 'abundance': None},
   172: {'mass': 171.939449716, 'abundance': None},
   173: {'mass': 172.940513, 'abundance': None},
   174: {'mass': 173.940048377, 'abundance': 0.16},
   175: {'mass': 174.941511424, 'abundance': None},
   176: {'mass': 175.941409797, 'abundance': 5.26},
   177: {'mass': 176.943230187, 'abundance': 18.6},
   178: {'mass': 177.943708322, 'abundance': 27.28},
   179: {'mass': 178.945825705, 'abundance': 13.62},
   180: {'mass': 179.946559537, 'abundance': 35.08},
   181: {'mass': 180.949110834, 'abundance': None},
   182: {'mass': 181.950563684, 'abundance': None},
   183: {'mass': 182.953533203, 'abundance': None},
   184: {'mass': 183.955448507, 'abundance': None},
   185: {'mass': 184.958862, 'abundance': None},
   186: {'mass': 185.960897, 'abundance': None},
   187: {'mass': 186.964573, 'abundance': None},
   188: {'mass': 187.966903, 'abundance': None},
   189: {'mass': 188.970853, 'abundance': None},
   190: {'mass': 189.973376, 'abundance': None}},
  'color': '#4DC2FF'},
 'Ta': {'default': 181,
  'vdw': 2.22,
  'isotopes': {155: {'mass': 154.974248, 'abundance': None},
   156: {'mass': 155.972087, 'abundance': None},
   157: {'mass': 156.968227445, 'abundance': None},
   158: {'mass': 157.966593, 'abundance': None},
   159: {'mass': 158.963028046, 'abundance': None},
   160: {'mass': 159.961541678, 'abundance': None},
   161: {'mass': 160.958369489, 'abundance': None},
   162: {'mass': 161.957292907, 'abundance': None},
   163: {'mass': 162.954337194, 'abundance': None},
   164: {'mass': 163.953534, 'abundance': None},
   165: {'mass': 164.950780287, 'abundance': None},
   166: {'mass': 165.950512, 'abundance': None},
   167: {'mass': 166.948093, 'abundance': None},
   168: {'mass': 167.948047, 'abundance': None},
   169: {'mass': 168.946011, 'abundance': None},
   170: {'mass': 169.946175, 'abundance': None},
   171: {'mass': 170.944476, 'abundance': None},
   172: {'mass': 171.944895, 'abundance': None},
   173: {'mass': 172.94375, 'abundance': None},
   174: {'mass': 173.944454, 'abundance': None},
   175: {'mass': 174.943737, 'abundance': None},
   176: {'mass': 175.944857, 'abundance': None},
   177: {'mass': 176.94448194, 'abundance': None},
   178: {'mass': 177.94568, 'abundance': None},
   179: {'mass': 178.94593905, 'abundance': None},
   180: {'mass': 179.947467589, 'abundance': None},
   181: {'mass': 180.947998528, 'abundance': 99.98799},
   182: {'mass': 181.950154612, 'abundance': None},
   183: {'mass': 182.95137538, 'abundance': None},
   184: {'mass': 183.954009958, 'abundance': None},
   185: {'mass': 184.955561317, 'abundance': None},
   186: {'mass': 185.958553036, 'abundance': None},
   187: {'mass': 186.960391, 'abundance': None},
   188: {'mass': 187.963596, 'abundance': None},
   189: {'mass': 188.96569, 'abundance': None},
   190: {'mass': 189.969168, 'abundance': None},
   191: {'mass': 190.97153, 'abundance': None},
   192: {'mass': 191.975201, 'abundance': None},
   193: {'mass': 192.97766, 'abundance': None},
   194: {'mass': 193.98161, 'abundance': None}},
  'color': '#4DA6FF'},
 'W': {'default': 184,
  'vdw': 2.18,
  'isotopes': {157: {'mass': 156.978862, 'abundance': None},
   158: {'mass': 157.974565, 'abundance': None},
   159: {'mass': 158.972696, 'abundance': None},
   160: {'mass': 159.968513946, 'abundance': None},
   161: {'mass': 160.967249, 'abundance': None},
   162: {'mass': 161.963500341, 'abundance': None},
   163: {'mass': 162.962524251, 'abundance': None},
   164: {'mass': 163.958952445, 'abundance': None},
   165: {'mass': 164.958280663, 'abundance': None},
   166: {'mass': 165.955031952, 'abundance': None},
   167: {'mass': 166.95481108, 'abundance': None},
   168: {'mass': 167.951805459, 'abundance': None},
   169: {'mass': 168.951778689, 'abundance': None},
   170: {'mass': 169.949231235, 'abundance': None},
   171: {'mass': 170.949451, 'abundance': None},
   172: {'mass': 171.947292, 'abundance': None},
   173: {'mass': 172.947689, 'abundance': None},
   174: {'mass': 173.946079, 'abundance': None},
   175: {'mass': 174.946717, 'abundance': None},
   176: {'mass': 175.945634, 'abundance': None},
   177: {'mass': 176.946643, 'abundance': None},
   178: {'mass': 177.945885791, 'abundance': None},
   179: {'mass': 178.947079378, 'abundance': None},
   180: {'mass': 179.946713304, 'abundance': 0.12},
   181: {'mass': 180.948218733, 'abundance': None},
   182: {'mass': 181.948205636, 'abundance': 26.5},
   183: {'mass': 182.950224416, 'abundance': 14.31},
   184: {'mass': 183.95093318, 'abundance': 30.64},
   185: {'mass': 184.953421206, 'abundance': None},
   186: {'mass': 185.95436514, 'abundance': 28.43},
   187: {'mass': 186.957161249, 'abundance': None},
   188: {'mass': 187.958488325, 'abundance': None},
   189: {'mass': 188.961557, 'abundance': None},
   190: {'mass': 189.963103542, 'abundance': None},
   191: {'mass': 190.966531, 'abundance': None},
   192: {'mass': 191.968202, 'abundance': None},
   193: {'mass': 192.971884, 'abundance': None},
   194: {'mass': 193.973795, 'abundance': None},
   195: {'mass': 194.977735, 'abundance': None},
   196: {'mass': 195.979882, 'abundance': None},
   197: {'mass': 196.984036, 'abundance': None}},
  'color': '#2194D6'},
 'Re': {'default': 187,
  'vdw': 2.16,
  'isotopes': {159: {'mass': 158.984106, 'abundance': None},
   160: {'mass': 159.98188, 'abundance': None},
   161: {'mass': 160.977624313, 'abundance': None},
   162: {'mass': 161.975896, 'abundance': None},
   163: {'mass': 162.972085434, 'abundance': None},
   164: {'mass': 163.970507122, 'abundance': None},
   165: {'mass': 164.967085831, 'abundance': None},
   166: {'mass': 165.965821216, 'abundance': None},
   167: {'mass': 166.962604, 'abundance': None},
   168: {'mass': 167.961572607, 'abundance': None},
   169: {'mass': 168.958765979, 'abundance': None},
   170: {'mass': 169.958234844, 'abundance': None},
   171: {'mass': 170.955716, 'abundance': None},
   172: {'mass': 171.955376165, 'abundance': None},
   173: {'mass': 172.953243, 'abundance': None},
   174: {'mass': 173.953115, 'abundance': None},
   175: {'mass': 174.951381, 'abundance': None},
   176: {'mass': 175.951623, 'abundance': None},
   177: {'mass': 176.950328, 'abundance': None},
   178: {'mass': 177.950989, 'abundance': None},
   179: {'mass': 178.949989686, 'abundance': None},
   180: {'mass': 179.950791568, 'abundance': None},
   181: {'mass': 180.950061507, 'abundance': None},
   182: {'mass': 181.95121156, 'abundance': None},
   183: {'mass': 182.950821306, 'abundance': None},
   184: {'mass': 183.952528073, 'abundance': None},
   185: {'mass': 184.95295832, 'abundance': 37.4},
   186: {'mass': 185.954989172, 'abundance': None},
   187: {'mass': 186.955752217, 'abundance': 62.6},
   188: {'mass': 187.958113658, 'abundance': None},
   189: {'mass': 188.959227764, 'abundance': None},
   190: {'mass': 189.961800064, 'abundance': None},
   191: {'mass': 190.963123322, 'abundance': None},
   192: {'mass': 191.966088, 'abundance': None},
   193: {'mass': 192.967545, 'abundance': None},
   194: {'mass': 193.970735, 'abundance': None},
   195: {'mass': 194.97256, 'abundance': None},
   196: {'mass': 195.975996, 'abundance': None},
   197: {'mass': 196.978153, 'abundance': None},
   198: {'mass': 197.98176, 'abundance': None},
   199: {'mass': 198.984187, 'abundance': None}},
  'color': '#267DAB'},
 'Os': {'default': 192,
  'vdw': 2.16,
  'isotopes': {161: {'mass': 160.989054, 'abundance': None},
   162: {'mass': 161.984434, 'abundance': None},
   163: {'mass': 162.982462, 'abundance': None},
   164: {'mass': 163.978073158, 'abundance': None},
   165: {'mass': 164.976654, 'abundance': None},
   166: {'mass': 165.972698135, 'abundance': None},
   167: {'mass': 166.971552304, 'abundance': None},
   168: {'mass': 167.96779905, 'abundance': None},
   169: {'mass': 168.967017521, 'abundance': None},
   170: {'mass': 169.963579273, 'abundance': None},
   171: {'mass': 170.963180402, 'abundance': None},
   172: {'mass': 171.960017309, 'abundance': None},
   173: {'mass': 172.959808387, 'abundance': None},
   174: {'mass': 173.957063192, 'abundance': None},
   175: {'mass': 174.956945126, 'abundance': None},
   176: {'mass': 175.954770315, 'abundance': None},
   177: {'mass': 176.954957902, 'abundance': None},
   178: {'mass': 177.953253334, 'abundance': None},
   179: {'mass': 178.953815985, 'abundance': None},
   180: {'mass': 179.952381665, 'abundance': None},
   181: {'mass': 180.953247188, 'abundance': None},
   182: {'mass': 181.952110154, 'abundance': None},
   183: {'mass': 182.953125028, 'abundance': None},
   184: {'mass': 183.952492919, 'abundance': 0.02},
   185: {'mass': 184.954045969, 'abundance': None},
   186: {'mass': 185.953837569, 'abundance': 1.59},
   187: {'mass': 186.955749569, 'abundance': 1.96},
   188: {'mass': 187.955837292, 'abundance': 13.24},
   189: {'mass': 188.958145949, 'abundance': 16.15},
   190: {'mass': 189.958445442, 'abundance': 26.26},
   191: {'mass': 190.960928105, 'abundance': None},
   192: {'mass': 191.961478765, 'abundance': 40.78},
   193: {'mass': 192.964149637, 'abundance': None},
   194: {'mass': 193.965179407, 'abundance': None},
   195: {'mass': 194.968318, 'abundance': None},
   196: {'mass': 195.969643261, 'abundance': None},
   197: {'mass': 196.973076, 'abundance': None},
   198: {'mass': 197.974664, 'abundance': None},
   199: {'mass': 198.978239, 'abundance': None},
   200: {'mass': 199.980086, 'abundance': None},
   201: {'mass': 200.984069, 'abundance': None},
   202: {'mass': 201.986548, 'abundance': None},
   203: {'mass': 202.992195, 'abundance': None}},
  'color': '#266696'},
 'Ir': {'default': 193,
  'vdw': 2.13,
  'isotopes': {163: {'mass': 162.994299, 'abundance': None},
   164: {'mass': 163.991966, 'abundance': None},
   165: {'mass': 164.987552, 'abundance': None},
   166: {'mass': 165.985716, 'abundance': None},
   167: {'mass': 166.981671973, 'abundance': None},
   168: {'mass': 167.979960978, 'abundance': None},
   169: {'mass': 168.976281743, 'abundance': None},
   170: {'mass': 169.975113, 'abundance': None},
   171: {'mass': 170.97164552, 'abundance': None},
   172: {'mass': 171.970607035, 'abundance': None},
   173: {'mass': 172.967505477, 'abundance': None},
   174: {'mass': 173.966949939, 'abundance': None},
   175: {'mass': 174.964149519, 'abundance': None},
   176: {'mass': 175.963626261, 'abundance': None},
   177: {'mass': 176.9613015, 'abundance': None},
   178: {'mass': 177.961079395, 'abundance': None},
   179: {'mass': 178.959117594, 'abundance': None},
   180: {'mass': 179.959229446, 'abundance': None},
   181: {'mass': 180.957634691, 'abundance': None},
   182: {'mass': 181.958076296, 'abundance': None},
   183: {'mass': 182.956841231, 'abundance': None},
   184: {'mass': 183.957476, 'abundance': None},
   185: {'mass': 184.956698, 'abundance': None},
   186: {'mass': 185.957946754, 'abundance': None},
   187: {'mass': 186.957542, 'abundance': None},
   188: {'mass': 187.958834999, 'abundance': None},
   189: {'mass': 188.958722602, 'abundance': None},
   190: {'mass': 189.960543374, 'abundance': None},
   191: {'mass': 190.960591455, 'abundance': 37.3},
   192: {'mass': 191.962602414, 'abundance': None},
   193: {'mass': 192.962923753, 'abundance': 62.7},
   194: {'mass': 193.965075703, 'abundance': None},
   195: {'mass': 194.965976898, 'abundance': None},
   196: {'mass': 195.968399669, 'abundance': None},
   197: {'mass': 196.969657217, 'abundance': None},
   198: {'mass': 197.972399, 'abundance': None},
   199: {'mass': 198.973807097, 'abundance': None},
   200: {'mass': 199.976844, 'abundance': None},
   201: {'mass': 200.978701, 'abundance': None},
   202: {'mass': 201.982136, 'abundance': None},
   203: {'mass': 202.984573, 'abundance': None},
   204: {'mass': 203.989726, 'abundance': None},
   205: {'mass': 204.993988, 'abundance': None}},
  'color': '#175487'},
 'Pt': {'default': 195,
  'vdw': 2.13,
  'isotopes': {165: {'mass': 164.999658, 'abundance': None},
   166: {'mass': 165.994866, 'abundance': None},
   167: {'mass': 166.99275, 'abundance': None},
   168: {'mass': 167.988180196, 'abundance': None},
   169: {'mass': 168.986619, 'abundance': None},
   170: {'mass': 169.982502087, 'abundance': None},
   171: {'mass': 170.981248868, 'abundance': None},
   172: {'mass': 171.977341059, 'abundance': None},
   173: {'mass': 172.976449922, 'abundance': None},
   174: {'mass': 173.972820431, 'abundance': None},
   175: {'mass': 174.972400593, 'abundance': None},
   176: {'mass': 175.968938162, 'abundance': None},
   177: {'mass': 176.968469541, 'abundance': None},
   178: {'mass': 177.965649288, 'abundance': None},
   179: {'mass': 178.965358742, 'abundance': None},
   180: {'mass': 179.96303801, 'abundance': None},
   181: {'mass': 180.963089946, 'abundance': None},
   182: {'mass': 181.961171605, 'abundance': None},
   183: {'mass': 182.961595895, 'abundance': None},
   184: {'mass': 183.959921929, 'abundance': None},
   185: {'mass': 184.960613659, 'abundance': None},
   186: {'mass': 185.959350845, 'abundance': None},
   187: {'mass': 186.960616646, 'abundance': None},
   188: {'mass': 187.959397521, 'abundance': None},
   189: {'mass': 188.960848485, 'abundance': None},
   190: {'mass': 189.959949823, 'abundance': 0.012},
   191: {'mass': 190.961676261, 'abundance': None},
   192: {'mass': 191.961042667, 'abundance': 0.782},
   193: {'mass': 192.962984546, 'abundance': None},
   194: {'mass': 193.962683498, 'abundance': 32.864},
   195: {'mass': 194.964794325, 'abundance': 33.775},
   196: {'mass': 195.964954648, 'abundance': 25.211},
   197: {'mass': 196.96734303, 'abundance': None},
   198: {'mass': 197.967896718, 'abundance': 7.356},
   199: {'mass': 198.970597022, 'abundance': None},
   200: {'mass': 199.971444609, 'abundance': None},
   201: {'mass': 200.974513305, 'abundance': None},
   202: {'mass': 201.975639, 'abundance': None},
   203: {'mass': 202.979055, 'abundance': None},
   204: {'mass': 203.981084, 'abundance': None},
   205: {'mass': 204.986237, 'abundance': None},
   206: {'mass': 205.99008, 'abundance': None},
   207: {'mass': 206.995556, 'abundance': None},
   208: {'mass': 207.999463, 'abundance': None}},
  'color': '#D0D0E0'},
 'Au': {'default': 197,
  'vdw': 2.14,
  'isotopes': {168: {'mass': 168.002716, 'abundance': None},
   169: {'mass': 168.99808, 'abundance': None},
   170: {'mass': 169.996024, 'abundance': None},
   171: {'mass': 170.991881533, 'abundance': None},
   172: {'mass': 171.989996704, 'abundance': None},
   173: {'mass': 172.986224263, 'abundance': None},
   174: {'mass': 173.984908, 'abundance': None},
   175: {'mass': 174.981316375, 'abundance': None},
   176: {'mass': 175.980116925, 'abundance': None},
   177: {'mass': 176.976869701, 'abundance': None},
   178: {'mass': 177.976056714, 'abundance': None},
   179: {'mass': 178.973173666, 'abundance': None},
   180: {'mass': 179.972489738, 'abundance': None},
   181: {'mass': 180.970079102, 'abundance': None},
   182: {'mass': 181.969614433, 'abundance': None},
   183: {'mass': 182.967588106, 'abundance': None},
   184: {'mass': 183.967451523, 'abundance': None},
   185: {'mass': 184.965798871, 'abundance': None},
   186: {'mass': 185.965952703, 'abundance': None},
   187: {'mass': 186.964542147, 'abundance': None},
   188: {'mass': 187.965247966, 'abundance': None},
   189: {'mass': 188.963948286, 'abundance': None},
   190: {'mass': 189.964751746, 'abundance': None},
   191: {'mass': 190.963716452, 'abundance': None},
   192: {'mass': 191.964817615, 'abundance': None},
   193: {'mass': 192.964138442, 'abundance': None},
   194: {'mass': 193.965419051, 'abundance': None},
   195: {'mass': 194.965037823, 'abundance': None},
   196: {'mass': 195.966571213, 'abundance': None},
   197: {'mass': 196.966570103, 'abundance': 100.0},
   198: {'mass': 197.968243714, 'abundance': None},
   199: {'mass': 198.968766573, 'abundance': None},
   200: {'mass': 199.970756558, 'abundance': None},
   201: {'mass': 200.971657678, 'abundance': None},
   202: {'mass': 201.973856, 'abundance': None},
   203: {'mass': 202.975154492, 'abundance': None},
   204: {'mass': 203.97811, 'abundance': None},
   205: {'mass': 204.980064, 'abundance': None},
   206: {'mass': 205.984766, 'abundance': None},
   207: {'mass': 206.988577, 'abundance': None},
   208: {'mass': 207.993655, 'abundance': None},
   209: {'mass': 208.997606, 'abundance': None},
   210: {'mass': 210.002877, 'abundance': None}},
  'color': '#FFD123'},
 'Hg': {'default': 202,
  'vdw': 2.23,
  'isotopes': {170: {'mass': 170.005814, 'abundance': None},
   171: {'mass': 171.003585, 'abundance': None},
   172: {'mass': 171.998860581, 'abundance': None},
   173: {'mass': 172.997143, 'abundance': None},
   174: {'mass': 173.992870575, 'abundance': None},
   175: {'mass': 174.991444451, 'abundance': None},
   176: {'mass': 175.98734867, 'abundance': None},
   177: {'mass': 176.98628459, 'abundance': None},
   178: {'mass': 177.982484756, 'abundance': None},
   179: {'mass': 178.981821759, 'abundance': None},
   180: {'mass': 179.97826018, 'abundance': None},
   181: {'mass': 180.977819368, 'abundance': None},
   182: {'mass': 181.974689173, 'abundance': None},
   183: {'mass': 182.974444652, 'abundance': None},
   184: {'mass': 183.971717709, 'abundance': None},
   185: {'mass': 184.971890696, 'abundance': None},
   186: {'mass': 185.969362061, 'abundance': None},
   187: {'mass': 186.96981354, 'abundance': None},
   188: {'mass': 187.967580738, 'abundance': None},
   189: {'mass': 188.968194776, 'abundance': None},
   190: {'mass': 189.96632225, 'abundance': None},
   191: {'mass': 190.967158301, 'abundance': None},
   192: {'mass': 191.965634263, 'abundance': None},
   193: {'mass': 192.966653395, 'abundance': None},
   194: {'mass': 193.965449108, 'abundance': None},
   195: {'mass': 194.966705809, 'abundance': None},
   196: {'mass': 195.965833445, 'abundance': 0.15},
   197: {'mass': 196.967213715, 'abundance': None},
   198: {'mass': 197.966769177, 'abundance': 10.04},
   199: {'mass': 198.968280994, 'abundance': 16.94},
   200: {'mass': 199.968326941, 'abundance': 23.14},
   201: {'mass': 200.970303054, 'abundance': 13.17},
   202: {'mass': 201.970643604, 'abundance': 29.74},
   203: {'mass': 202.972872396, 'abundance': None},
   204: {'mass': 203.973494037, 'abundance': 6.82},
   205: {'mass': 204.976073151, 'abundance': None},
   206: {'mass': 205.977513837, 'abundance': None},
   207: {'mass': 206.9823, 'abundance': None},
   208: {'mass': 207.985759, 'abundance': None},
   209: {'mass': 208.990757, 'abundance': None},
   210: {'mass': 209.99431, 'abundance': None},
   211: {'mass': 210.999581, 'abundance': None},
   212: {'mass': 212.003242, 'abundance': None},
   213: {'mass': 213.008803, 'abundance': None},
   214: {'mass': 214.012636, 'abundance': None},
   215: {'mass': 215.018368, 'abundance': None},
   216: {'mass': 216.022459, 'abundance': None}},
  'color': '#B8B8D0'},
 'Tl': {'default': 205,
  'vdw': 1.96,
  'isotopes': {176: {'mass': 176.000627731, 'abundance': None},
   177: {'mass': 176.996414252, 'abundance': None},
   178: {'mass': 177.995047, 'abundance': None},
   179: {'mass': 178.991122185, 'abundance': None},
   180: {'mass': 179.98991895, 'abundance': None},
   181: {'mass': 180.986259978, 'abundance': None},
   182: {'mass': 181.985692649, 'abundance': None},
   183: {'mass': 182.982192843, 'abundance': None},
   184: {'mass': 183.981874973, 'abundance': None},
   185: {'mass': 184.978789189, 'abundance': None},
   186: {'mass': 185.978654787, 'abundance': None},
   187: {'mass': 186.97590474, 'abundance': None},
   188: {'mass': 187.976020886, 'abundance': None},
   189: {'mass': 188.973573525, 'abundance': None},
   190: {'mass': 189.973841771, 'abundance': None},
   191: {'mass': 190.971784093, 'abundance': None},
   192: {'mass': 191.972225, 'abundance': None},
   193: {'mass': 192.970501994, 'abundance': None},
   194: {'mass': 193.971081408, 'abundance': None},
   195: {'mass': 194.969774052, 'abundance': None},
   196: {'mass': 195.970481189, 'abundance': None},
   197: {'mass': 196.969560492, 'abundance': None},
   198: {'mass': 197.970446669, 'abundance': None},
   199: {'mass': 198.969877, 'abundance': None},
   200: {'mass': 199.970963608, 'abundance': None},
   201: {'mass': 200.970820235, 'abundance': None},
   202: {'mass': 201.972108874, 'abundance': None},
   203: {'mass': 202.972344098, 'abundance': 29.515},
   204: {'mass': 203.97386342, 'abundance': None},
   205: {'mass': 204.974427318, 'abundance': 70.485},
   206: {'mass': 205.976110108, 'abundance': None},
   207: {'mass': 206.977418605, 'abundance': None},
   208: {'mass': 207.982018006, 'abundance': None},
   209: {'mass': 208.985351713, 'abundance': None},
   210: {'mass': 209.990072942, 'abundance': None},
   211: {'mass': 210.993475, 'abundance': None},
   212: {'mass': 211.998335, 'abundance': None},
   213: {'mass': 213.001915, 'abundance': None},
   214: {'mass': 214.00694, 'abundance': None},
   215: {'mass': 215.010768, 'abundance': None},
   216: {'mass': 216.015964, 'abundance': None},
   217: {'mass': 217.020032, 'abundance': None},
   218: {'mass': 218.025454, 'abundance': None}},
  'color': '#A6544D'},
 'Pb': {'default': 208,
  'vdw': 2.02,
  'isotopes': {178: {'mass': 178.003836171, 'abundance': None},
   179: {'mass': 179.002202492, 'abundance': None},
   180: {'mass': 179.997916177, 'abundance': None},
   181: {'mass': 180.9966606, 'abundance': None},
   182: {'mass': 181.992673537, 'abundance': None},
   183: {'mass': 182.991862527, 'abundance': None},
   184: {'mass': 183.988135634, 'abundance': None},
   185: {'mass': 184.98761, 'abundance': None},
   186: {'mass': 185.984239409, 'abundance': None},
   187: {'mass': 186.983910842, 'abundance': None},
   188: {'mass': 187.980879079, 'abundance': None},
   189: {'mass': 188.980843658, 'abundance': None},
   190: {'mass': 189.978081872, 'abundance': None},
   191: {'mass': 190.978216455, 'abundance': None},
   192: {'mass': 191.975789598, 'abundance': None},
   193: {'mass': 192.976135914, 'abundance': None},
   194: {'mass': 193.974011788, 'abundance': None},
   195: {'mass': 194.974516167, 'abundance': None},
   196: {'mass': 195.972787552, 'abundance': None},
   197: {'mass': 196.973434737, 'abundance': None},
   198: {'mass': 197.97201545, 'abundance': None},
   199: {'mass': 198.97291262, 'abundance': None},
   200: {'mass': 199.971818546, 'abundance': None},
   201: {'mass': 200.972870431, 'abundance': None},
   202: {'mass': 201.972151613, 'abundance': None},
   203: {'mass': 202.973390617, 'abundance': None},
   204: {'mass': 203.973043506, 'abundance': 1.4},
   205: {'mass': 204.974481682, 'abundance': None},
   206: {'mass': 205.97446521, 'abundance': 24.1},
   207: {'mass': 206.975896821, 'abundance': 22.1},
   208: {'mass': 207.976652005, 'abundance': 52.4},
   209: {'mass': 208.981089978, 'abundance': None},
   210: {'mass': 209.984188381, 'abundance': None},
   211: {'mass': 210.988735288, 'abundance': None},
   212: {'mass': 211.991895891, 'abundance': None},
   213: {'mass': 212.996560796, 'abundance': None},
   214: {'mass': 213.999803521, 'abundance': None},
   215: {'mass': 215.004661591, 'abundance': None},
   216: {'mass': 216.008062, 'abundance': None},
   217: {'mass': 217.013162, 'abundance': None},
   218: {'mass': 218.016779, 'abundance': None},
   219: {'mass': 219.022136, 'abundance': None},
   220: {'mass': 220.025905, 'abundance': None}},
  'color': '#575961'},
 'Bi': {'default': 209,
  'vdw': 2.07,
  'isotopes': {184: {'mass': 184.001347, 'abundance': None},
   185: {'mass': 184.9976, 'abundance': None},
   186: {'mass': 185.996623169, 'abundance': None},
   187: {'mass': 186.993147272, 'abundance': None},
   188: {'mass': 187.992276064, 'abundance': None},
   189: {'mass': 188.989195139, 'abundance': None},
   190: {'mass': 189.988624828, 'abundance': None},
   191: {'mass': 190.985786972, 'abundance': None},
   192: {'mass': 191.985470077, 'abundance': None},
   193: {'mass': 192.98294722, 'abundance': None},
   194: {'mass': 193.982798581, 'abundance': None},
   195: {'mass': 194.980648759, 'abundance': None},
   196: {'mass': 195.980666509, 'abundance': None},
   197: {'mass': 196.978864927, 'abundance': None},
   198: {'mass': 197.979201316, 'abundance': None},
   199: {'mass': 198.977672841, 'abundance': None},
   200: {'mass': 199.97813129, 'abundance': None},
   201: {'mass': 200.976995017, 'abundance': None},
   202: {'mass': 201.977723042, 'abundance': None},
   203: {'mass': 202.976892077, 'abundance': None},
   204: {'mass': 203.977835687, 'abundance': None},
   205: {'mass': 204.977385182, 'abundance': None},
   206: {'mass': 205.978498843, 'abundance': None},
   207: {'mass': 206.978470551, 'abundance': None},
   208: {'mass': 207.97974206, 'abundance': None},
   209: {'mass': 208.980398599, 'abundance': 100.0},
   210: {'mass': 209.984120237, 'abundance': None},
   211: {'mass': 210.987268715, 'abundance': None},
   212: {'mass': 211.99128503, 'abundance': None},
   213: {'mass': 212.99438357, 'abundance': None},
   214: {'mass': 213.998710909, 'abundance': None},
   215: {'mass': 215.001749095, 'abundance': None},
   216: {'mass': 216.006305985, 'abundance': None},
   217: {'mass': 217.009372, 'abundance': None},
   218: {'mass': 218.014188, 'abundance': None},
   219: {'mass': 219.01752, 'abundance': None},
   220: {'mass': 220.022501, 'abundance': None},
   221: {'mass': 221.02598, 'abundance': None},
   222: {'mass': 222.031079, 'abundance': None},
   223: {'mass': 223.034611, 'abundance': None},
   224: {'mass': 224.039796, 'abundance': None}},
  'color': '#9E4FB5'},
 'Po': {'default': None,
  'vdw': 1.97,
  'isotopes': {186: {'mass': 186.004403174, 'abundance': None},
   187: {'mass': 187.003031482, 'abundance': None},
   188: {'mass': 187.999415586, 'abundance': None},
   189: {'mass': 188.998473425, 'abundance': None},
   190: {'mass': 189.995101731, 'abundance': None},
   191: {'mass': 190.994558494, 'abundance': None},
   192: {'mass': 191.991340274, 'abundance': None},
   193: {'mass': 192.991062421, 'abundance': None},
   194: {'mass': 193.988186058, 'abundance': None},
   195: {'mass': 194.988065781, 'abundance': None},
   196: {'mass': 195.985540722, 'abundance': None},
   197: {'mass': 196.985621939, 'abundance': None},
   198: {'mass': 197.983388753, 'abundance': None},
   199: {'mass': 198.983640445, 'abundance': None},
   200: {'mass': 199.981812355, 'abundance': None},
   201: {'mass': 200.982263799, 'abundance': None},
   202: {'mass': 201.980738934, 'abundance': None},
   203: {'mass': 202.981416072, 'abundance': None},
   204: {'mass': 203.980310078, 'abundance': None},
   205: {'mass': 204.981190006, 'abundance': None},
   206: {'mass': 205.980473662, 'abundance': None},
   207: {'mass': 206.981593334, 'abundance': None},
   208: {'mass': 207.981246035, 'abundance': None},
   209: {'mass': 208.982430361, 'abundance': None},
   210: {'mass': 209.982873686, 'abundance': None},
   211: {'mass': 210.986653171, 'abundance': None},
   212: {'mass': 211.988867982, 'abundance': None},
   213: {'mass': 212.992857154, 'abundance': None},
   214: {'mass': 213.995201287, 'abundance': None},
   215: {'mass': 214.999418385, 'abundance': None},
   216: {'mass': 216.001913416, 'abundance': None},
   217: {'mass': 217.006316145, 'abundance': None},
   218: {'mass': 218.008971234, 'abundance': None},
   219: {'mass': 219.013614, 'abundance': None},
   220: {'mass': 220.016386, 'abundance': None},
   221: {'mass': 221.021228, 'abundance': None},
   222: {'mass': 222.02414, 'abundance': None},
   223: {'mass': 223.02907, 'abundance': None},
   224: {'mass': 224.03211, 'abundance': None},
   225: {'mass': 225.037123, 'abundance': None},
   226: {'mass': 226.04031, 'abundance': None},
   227: {'mass': 227.04539, 'abundance': None}},
  'color': '#AB5C00'},
 'At': {'default': None,
  'vdw': 2.02,
  'isotopes': {191: {'mass': 191.004148081, 'abundance': None},
   192: {'mass': 192.003140912, 'abundance': None},
   193: {'mass': 192.999927725, 'abundance': None},
   194: {'mass': 193.999230816, 'abundance': None},
   195: {'mass': 194.99627448, 'abundance': None},
   196: {'mass': 195.995799034, 'abundance': None},
   197: {'mass': 196.993177353, 'abundance': None},
   198: {'mass': 197.992797864, 'abundance': None},
   199: {'mass': 198.990527715, 'abundance': None},
   200: {'mass': 199.990351099, 'abundance': None},
   201: {'mass': 200.988417058, 'abundance': None},
   202: {'mass': 201.988625686, 'abundance': None},
   203: {'mass': 202.986942904, 'abundance': None},
   204: {'mass': 203.987251393, 'abundance': None},
   205: {'mass': 204.986060546, 'abundance': None},
   206: {'mass': 205.986645768, 'abundance': None},
   207: {'mass': 206.985799715, 'abundance': None},
   208: {'mass': 207.986613011, 'abundance': None},
   209: {'mass': 208.986168701, 'abundance': None},
   210: {'mass': 209.987147423, 'abundance': None},
   211: {'mass': 210.987496226, 'abundance': None},
   212: {'mass': 211.990737301, 'abundance': None},
   213: {'mass': 212.992936593, 'abundance': None},
   214: {'mass': 213.996372331, 'abundance': None},
   215: {'mass': 214.998651002, 'abundance': None},
   216: {'mass': 216.002422643, 'abundance': None},
   217: {'mass': 217.004717794, 'abundance': None},
   218: {'mass': 218.008695941, 'abundance': None},
   219: {'mass': 219.011160587, 'abundance': None},
   220: {'mass': 220.015433, 'abundance': None},
   221: {'mass': 221.018017, 'abundance': None},
   222: {'mass': 222.022494, 'abundance': None},
   223: {'mass': 223.025151, 'abundance': None},
   224: {'mass': 224.029749, 'abundance': None},
   225: {'mass': 225.032528, 'abundance': None},
   226: {'mass': 226.037209, 'abundance': None},
   227: {'mass': 227.040183, 'abundance': None},
   228: {'mass': 228.04496, 'abundance': None},
   229: {'mass': 229.048191, 'abundance': None}},
  'color': '#754F45'},
 'Rn': {'default': None,
  'vdw': 2.2,
  'isotopes': {193: {'mass': 193.009707973, 'abundance': None},
   194: {'mass': 194.006145636, 'abundance': None},
   195: {'mass': 195.005421703, 'abundance': None},
   196: {'mass': 196.002120431, 'abundance': None},
   197: {'mass': 197.001621446, 'abundance': None},
   198: {'mass': 197.998679197, 'abundance': None},
   199: {'mass': 198.998325436, 'abundance': None},
   200: {'mass': 199.995705335, 'abundance': None},
   201: {'mass': 200.995590511, 'abundance': None},
   202: {'mass': 201.993263982, 'abundance': None},
   203: {'mass': 202.993361155, 'abundance': None},
   204: {'mass': 203.991443729, 'abundance': None},
   205: {'mass': 204.991723228, 'abundance': None},
   206: {'mass': 205.990195409, 'abundance': None},
   207: {'mass': 206.990730224, 'abundance': None},
   208: {'mass': 207.989634513, 'abundance': None},
   209: {'mass': 208.990401389, 'abundance': None},
   210: {'mass': 209.989688862, 'abundance': None},
   211: {'mass': 210.990600767, 'abundance': None},
   212: {'mass': 211.990703946, 'abundance': None},
   213: {'mass': 212.993885147, 'abundance': None},
   214: {'mass': 213.99536265, 'abundance': None},
   215: {'mass': 214.998745037, 'abundance': None},
   216: {'mass': 216.000271942, 'abundance': None},
   217: {'mass': 217.003927632, 'abundance': None},
   218: {'mass': 218.005601123, 'abundance': None},
   219: {'mass': 219.009478683, 'abundance': None},
   220: {'mass': 220.011392443, 'abundance': None},
   221: {'mass': 221.015535637, 'abundance': None},
   222: {'mass': 222.017576017, 'abundance': None},
   223: {'mass': 223.021889283, 'abundance': None},
   224: {'mass': 224.024095803, 'abundance': None},
   225: {'mass': 225.028485572, 'abundance': None},
   226: {'mass': 226.03086138, 'abundance': None},
   227: {'mass': 227.035304393, 'abundance': None},
   228: {'mass': 228.037835415, 'abundance': None},
   229: {'mass': 229.042257272, 'abundance': None},
   230: {'mass': 230.045271, 'abundance': None},
   231: {'mass': 231.049973, 'abundance': None}},
  'color': '#428296'},
 'Fr': {'default': None,
  'vdw': 3.48,
  'isotopes': {197: {'mass': 197.011008086, 'abundance': None},
   198: {'mass': 198.010282081, 'abundance': None},
   199: {'mass': 199.007269384, 'abundance': None},
   200: {'mass': 200.006584666, 'abundance': None},
   201: {'mass': 201.003852491, 'abundance': None},
   202: {'mass': 202.003329637, 'abundance': None},
   203: {'mass': 203.000940867, 'abundance': None},
   204: {'mass': 204.000651972, 'abundance': None},
   205: {'mass': 204.998593854, 'abundance': None},
   206: {'mass': 205.998661441, 'abundance': None},
   207: {'mass': 206.99694145, 'abundance': None},
   208: {'mass': 207.997139082, 'abundance': None},
   209: {'mass': 208.995939701, 'abundance': None},
   210: {'mass': 209.996410596, 'abundance': None},
   211: {'mass': 210.995555189, 'abundance': None},
   212: {'mass': 211.99622542, 'abundance': None},
   213: {'mass': 212.99618441, 'abundance': None},
   214: {'mass': 213.998971193, 'abundance': None},
   215: {'mass': 215.000341534, 'abundance': None},
   216: {'mass': 216.003189523, 'abundance': None},
   217: {'mass': 217.00463198, 'abundance': None},
   218: {'mass': 218.00757862, 'abundance': None},
   219: {'mass': 219.009250664, 'abundance': None},
   220: {'mass': 220.012326789, 'abundance': None},
   221: {'mass': 221.014253714, 'abundance': None},
   222: {'mass': 222.017582615, 'abundance': None},
   223: {'mass': 223.019734241, 'abundance': None},
   224: {'mass': 224.023348096, 'abundance': None},
   225: {'mass': 225.025572466, 'abundance': None},
   226: {'mass': 226.029544512, 'abundance': None},
   227: {'mass': 227.031865413, 'abundance': None},
   228: {'mass': 228.035839433, 'abundance': None},
   229: {'mass': 229.038291443, 'abundance': None},
   230: {'mass': 230.042390787, 'abundance': None},
   231: {'mass': 231.045175353, 'abundance': None},
   232: {'mass': 232.049461219, 'abundance': None},
   233: {'mass': 233.052517833, 'abundance': None}},
  'color': '#420066'},
 'Ra': {'default': None,
  'vdw': 2.83,
  'isotopes': {201: {'mass': 201.012814699, 'abundance': None},
   202: {'mass': 202.009742305, 'abundance': None},
   203: {'mass': 203.009233907, 'abundance': None},
   204: {'mass': 204.006506855, 'abundance': None},
   205: {'mass': 205.006230692, 'abundance': None},
   206: {'mass': 206.003827842, 'abundance': None},
   207: {'mass': 207.00377242, 'abundance': None},
   208: {'mass': 208.001855012, 'abundance': None},
   209: {'mass': 209.001994902, 'abundance': None},
   210: {'mass': 210.000475406, 'abundance': None},
   211: {'mass': 211.000893049, 'abundance': None},
   212: {'mass': 211.999786619, 'abundance': None},
   213: {'mass': 213.000370971, 'abundance': None},
   214: {'mass': 214.00009956, 'abundance': None},
   215: {'mass': 215.002718208, 'abundance': None},
   216: {'mass': 216.003533534, 'abundance': None},
   217: {'mass': 217.006322676, 'abundance': None},
   218: {'mass': 218.007134297, 'abundance': None},
   219: {'mass': 219.010084715, 'abundance': None},
   220: {'mass': 220.011027542, 'abundance': None},
   221: {'mass': 221.013917293, 'abundance': None},
   222: {'mass': 222.015373371, 'abundance': None},
   223: {'mass': 223.018500648, 'abundance': None},
   224: {'mass': 224.020210361, 'abundance': None},
   225: {'mass': 225.023610502, 'abundance': None},
   226: {'mass': 226.025408186, 'abundance': None},
   227: {'mass': 227.029176205, 'abundance': None},
   228: {'mass': 228.031068574, 'abundance': None},
   229: {'mass': 229.034956703, 'abundance': None},
   230: {'mass': 230.037054776, 'abundance': None},
   231: {'mass': 231.041027085, 'abundance': None},
   232: {'mass': 232.043475267, 'abundance': None},
   233: {'mass': 233.04759457, 'abundance': None},
   234: {'mass': 234.0503821, 'abundance': None},
   235: {'mass': 235.05489, 'abundance': None}},
  'color': '#007D00'},
 'Ac': {'default': None,
  'vdw': 2.47,
  'isotopes': {205: {'mass': 205.015144152, 'abundance': None},
   206: {'mass': 206.014476477, 'abundance': None},
   207: {'mass': 207.011965967, 'abundance': None},
   208: {'mass': 208.011552251, 'abundance': None},
   209: {'mass': 209.009495375, 'abundance': None},
   210: {'mass': 210.009408625, 'abundance': None},
   211: {'mass': 211.007668846, 'abundance': None},
   212: {'mass': 212.007836442, 'abundance': None},
   213: {'mass': 213.006592665, 'abundance': None},
   214: {'mass': 214.0069064, 'abundance': None},
   215: {'mass': 215.006474061, 'abundance': None},
   216: {'mass': 216.008749101, 'abundance': None},
   217: {'mass': 217.009342325, 'abundance': None},
   218: {'mass': 218.01164886, 'abundance': None},
   219: {'mass': 219.012420425, 'abundance': None},
   220: {'mass': 220.014754527, 'abundance': None},
   221: {'mass': 221.015599721, 'abundance': None},
   222: {'mass': 222.017844232, 'abundance': None},
   223: {'mass': 223.019135982, 'abundance': None},
   224: {'mass': 224.021722249, 'abundance': None},
   225: {'mass': 225.023228601, 'abundance': None},
   226: {'mass': 226.026096999, 'abundance': None},
   227: {'mass': 227.027750594, 'abundance': None},
   228: {'mass': 228.031019685, 'abundance': None},
   229: {'mass': 229.032947, 'abundance': None},
   230: {'mass': 230.036327, 'abundance': None},
   231: {'mass': 231.038393, 'abundance': None},
   232: {'mass': 232.042034, 'abundance': None},
   233: {'mass': 233.044346, 'abundance': None},
   234: {'mass': 234.048139, 'abundance': None},
   235: {'mass': 235.05084, 'abundance': None},
   236: {'mass': 236.054988, 'abundance': None},
   237: {'mass': 237.057993, 'abundance': None}},
  'color': '#70ABFA'},
 'Th': {'default': 232,
  'vdw': 2.45,
  'isotopes': {208: {'mass': 208.017915348, 'abundance': None},
   209: {'mass': 209.017601, 'abundance': None},
   210: {'mass': 210.015093515, 'abundance': None},
   211: {'mass': 211.014896923, 'abundance': None},
   212: {'mass': 212.01300157, 'abundance': None},
   213: {'mass': 213.01301147, 'abundance': None},
   214: {'mass': 214.01148148, 'abundance': None},
   215: {'mass': 215.01172464, 'abundance': None},
   216: {'mass': 216.011055933, 'abundance': None},
   217: {'mass': 217.013103443, 'abundance': None},
   218: {'mass': 218.013276248, 'abundance': None},
   219: {'mass': 219.015526432, 'abundance': None},
   220: {'mass': 220.015769866, 'abundance': None},
   221: {'mass': 221.018185757, 'abundance': None},
   222: {'mass': 222.01846822, 'abundance': None},
   223: {'mass': 223.020811083, 'abundance': None},
   224: {'mass': 224.021466137, 'abundance': None},
   225: {'mass': 225.023950975, 'abundance': None},
   226: {'mass': 226.024903699, 'abundance': None},
   227: {'mass': 227.027702546, 'abundance': None},
   228: {'mass': 228.028739741, 'abundance': None},
   229: {'mass': 229.031761357, 'abundance': None},
   230: {'mass': 230.033132267, 'abundance': 0.02},
   231: {'mass': 231.036302764, 'abundance': None},
   232: {'mass': 232.038053606, 'abundance': 99.98},
   233: {'mass': 233.041580126, 'abundance': None},
   234: {'mass': 234.043599801, 'abundance': None},
   235: {'mass': 235.047255, 'abundance': None},
   236: {'mass': 236.049657, 'abundance': None},
   237: {'mass': 237.053629, 'abundance': None},
   238: {'mass': 238.056388, 'abundance': None},
   239: {'mass': 239.060655, 'abundance': None}},
  'color': '#00BAFF'},
 'Pa': {'default': 231,
  'vdw': 2.43,
  'isotopes': {211: {'mass': 211.023674036, 'abundance': None},
   212: {'mass': 212.023184819, 'abundance': None},
   213: {'mass': 213.021099644, 'abundance': None},
   214: {'mass': 214.020891055, 'abundance': None},
   215: {'mass': 215.019113955, 'abundance': None},
   216: {'mass': 216.019134633, 'abundance': None},
   217: {'mass': 217.018309024, 'abundance': None},
   218: {'mass': 218.020021133, 'abundance': None},
   219: {'mass': 219.019949909, 'abundance': None},
   220: {'mass': 220.021769753, 'abundance': None},
   221: {'mass': 221.021873393, 'abundance': None},
   222: {'mass': 222.023687064, 'abundance': None},
   223: {'mass': 223.023980414, 'abundance': None},
   224: {'mass': 224.025617286, 'abundance': None},
   225: {'mass': 225.026147927, 'abundance': None},
   226: {'mass': 226.027948217, 'abundance': None},
   227: {'mass': 227.028803586, 'abundance': None},
   228: {'mass': 228.031050758, 'abundance': None},
   229: {'mass': 229.032095585, 'abundance': None},
   230: {'mass': 230.034539717, 'abundance': None},
   231: {'mass': 231.0358825, 'abundance': 100.0},
   232: {'mass': 232.038590205, 'abundance': None},
   233: {'mass': 233.040246535, 'abundance': None},
   234: {'mass': 234.043305555, 'abundance': None},
   235: {'mass': 235.045399, 'abundance': None},
   236: {'mass': 236.048668, 'abundance': None},
   237: {'mass': 237.051023, 'abundance': None},
   238: {'mass': 238.054637, 'abundance': None},
   239: {'mass': 239.05726, 'abundance': None},
   240: {'mass': 240.061203, 'abundance': None},
   241: {'mass': 241.064134, 'abundance': None}},
  'color': '#00A1FF'},
 'U': {'default': 238,
  'vdw': 2.41,
  'isotopes': {215: {'mass': 215.026719774, 'abundance': None},
   216: {'mass': 216.024762829, 'abundance': None},
   217: {'mass': 217.02466, 'abundance': None},
   218: {'mass': 218.023504877, 'abundance': None},
   219: {'mass': 219.025009233, 'abundance': None},
   220: {'mass': 220.024706, 'abundance': None},
   221: {'mass': 221.026323297, 'abundance': None},
   222: {'mass': 222.026057957, 'abundance': None},
   223: {'mass': 223.027960754, 'abundance': None},
   224: {'mass': 224.027635913, 'abundance': None},
   225: {'mass': 225.02938505, 'abundance': None},
   226: {'mass': 226.029338669, 'abundance': None},
   227: {'mass': 227.031181124, 'abundance': None},
   228: {'mass': 228.031368959, 'abundance': None},
   229: {'mass': 229.033505976, 'abundance': None},
   230: {'mass': 230.033940114, 'abundance': None},
   231: {'mass': 231.03629218, 'abundance': None},
   232: {'mass': 232.037154765, 'abundance': None},
   233: {'mass': 233.039634294, 'abundance': None},
   234: {'mass': 234.040950296, 'abundance': 0.0054},
   235: {'mass': 235.043928117, 'abundance': 0.7204},
   236: {'mass': 236.04556613, 'abundance': None},
   237: {'mass': 237.048728309, 'abundance': None},
   238: {'mass': 238.050786936, 'abundance': 99.2742},
   239: {'mass': 239.054291989, 'abundance': None},
   240: {'mass': 240.056592411, 'abundance': None},
   241: {'mass': 241.06033, 'abundance': None},
   242: {'mass': 242.062931, 'abundance': None},
   243: {'mass': 243.067075, 'abundance': None}},
  'color': '#008FFF'},
 'Np': {'default': None,
  'vdw': 2.39,
  'isotopes': {219: {'mass': 219.031601865, 'abundance': None},
   220: {'mass': 220.03271628, 'abundance': None},
   221: {'mass': 221.03211, 'abundance': None},
   222: {'mass': 222.033574706, 'abundance': None},
   223: {'mass': 223.03291334, 'abundance': None},
   224: {'mass': 224.03438803, 'abundance': None},
   225: {'mass': 225.033943422, 'abundance': None},
   226: {'mass': 226.035230364, 'abundance': None},
   227: {'mass': 227.034975012, 'abundance': None},
   228: {'mass': 228.036313, 'abundance': None},
   229: {'mass': 229.036287269, 'abundance': None},
   230: {'mass': 230.03782806, 'abundance': None},
   231: {'mass': 231.038243598, 'abundance': None},
   232: {'mass': 232.040107, 'abundance': None},
   233: {'mass': 233.040739421, 'abundance': None},
   234: {'mass': 234.042893245, 'abundance': None},
   235: {'mass': 235.044061518, 'abundance': None},
   236: {'mass': 236.046568296, 'abundance': None},
   237: {'mass': 237.04817164, 'abundance': None},
   238: {'mass': 238.050944603, 'abundance': None},
   239: {'mass': 239.052937538, 'abundance': None},
   240: {'mass': 240.056163778, 'abundance': None},
   241: {'mass': 241.058309671, 'abundance': None},
   242: {'mass': 242.061639548, 'abundance': None},
   243: {'mass': 243.064204, 'abundance': None},
   244: {'mass': 244.067891, 'abundance': None},
   245: {'mass': 245.070693, 'abundance': None}},
  'color': '#0080FF'},
 'Pu': {'default': None,
  'vdw': 2.43,
  'isotopes': {221: {'mass': 221.038572, 'abundance': None},
   222: {'mass': 222.037638, 'abundance': None},
   223: {'mass': 223.038777, 'abundance': None},
   224: {'mass': 224.037875, 'abundance': None},
   225: {'mass': 225.03897, 'abundance': None},
   226: {'mass': 226.03825, 'abundance': None},
   227: {'mass': 227.039474, 'abundance': None},
   228: {'mass': 228.038763325, 'abundance': None},
   229: {'mass': 229.040145099, 'abundance': None},
   230: {'mass': 230.039648313, 'abundance': None},
   231: {'mass': 231.041125946, 'abundance': None},
   232: {'mass': 232.041182133, 'abundance': None},
   233: {'mass': 233.042997411, 'abundance': None},
   234: {'mass': 234.043317489, 'abundance': None},
   235: {'mass': 235.045284609, 'abundance': None},
   236: {'mass': 236.046056661, 'abundance': None},
   237: {'mass': 237.048407888, 'abundance': None},
   238: {'mass': 238.049558175, 'abundance': None},
   239: {'mass': 239.052161596, 'abundance': None},
   240: {'mass': 240.05381174, 'abundance': None},
   241: {'mass': 241.056849651, 'abundance': None},
   242: {'mass': 242.058740979, 'abundance': None},
   243: {'mass': 243.062002068, 'abundance': None},
   244: {'mass': 244.064204401, 'abundance': None},
   245: {'mass': 245.067824554, 'abundance': None},
   246: {'mass': 246.070204172, 'abundance': None},
   247: {'mass': 247.0743, 'abundance': None}},
  'color': '#006BFF'},
 'Am': {'default': None,
  'vdw': 2.44,
  'isotopes': {223: {'mass': 223.04584, 'abundance': None},
   224: {'mass': 224.046442, 'abundance': None},
   225: {'mass': 225.045508, 'abundance': None},
   226: {'mass': 226.04613, 'abundance': None},
   227: {'mass': 227.045282, 'abundance': None},
   228: {'mass': 228.046001, 'abundance': None},
   229: {'mass': 229.045282534, 'abundance': None},
   230: {'mass': 230.046025, 'abundance': None},
   231: {'mass': 231.045529, 'abundance': None},
   232: {'mass': 232.046613, 'abundance': None},
   233: {'mass': 233.046468, 'abundance': None},
   234: {'mass': 234.047731, 'abundance': None},
   235: {'mass': 235.047906478, 'abundance': None},
   236: {'mass': 236.049427, 'abundance': None},
   237: {'mass': 237.049995, 'abundance': None},
   238: {'mass': 238.051982531, 'abundance': None},
   239: {'mass': 239.053022729, 'abundance': None},
   240: {'mass': 240.055298374, 'abundance': None},
   241: {'mass': 241.056827343, 'abundance': None},
   242: {'mass': 242.059547358, 'abundance': None},
   243: {'mass': 243.061379889, 'abundance': None},
   244: {'mass': 244.064282892, 'abundance': None},
   245: {'mass': 245.066452827, 'abundance': None},
   246: {'mass': 246.069774, 'abundance': None},
   247: {'mass': 247.072092, 'abundance': None},
   248: {'mass': 248.075752, 'abundance': None},
   249: {'mass': 249.07848, 'abundance': None}},
  'color': '#545CF2'},
 'Cm': {'default': None,
  'vdw': 2.45,
  'isotopes': {231: {'mass': 231.050746, 'abundance': None},
   232: {'mass': 232.04974, 'abundance': None},
   233: {'mass': 233.050771485, 'abundance': None},
   234: {'mass': 234.050158568, 'abundance': None},
   235: {'mass': 235.051545, 'abundance': None},
   236: {'mass': 236.051372112, 'abundance': None},
   237: {'mass': 237.052868988, 'abundance': None},
   238: {'mass': 238.053081606, 'abundance': None},
   239: {'mass': 239.054908519, 'abundance': None},
   240: {'mass': 240.055528233, 'abundance': None},
   241: {'mass': 241.057651218, 'abundance': None},
   242: {'mass': 242.058834187, 'abundance': None},
   243: {'mass': 243.061387329, 'abundance': None},
   244: {'mass': 244.062750622, 'abundance': None},
   245: {'mass': 245.065491047, 'abundance': None},
   246: {'mass': 246.067222016, 'abundance': None},
   247: {'mass': 247.070352678, 'abundance': None},
   248: {'mass': 248.072349086, 'abundance': None},
   249: {'mass': 249.075953992, 'abundance': None},
   250: {'mass': 250.078357541, 'abundance': None},
   251: {'mass': 251.082284988, 'abundance': None},
   252: {'mass': 252.08487, 'abundance': None}},
  'color': '#785CE3'},
 'Bk': {'default': None,
  'vdw': 2.44,
  'isotopes': {233: {'mass': 233.056652, 'abundance': None},
   234: {'mass': 234.057322, 'abundance': None},
   235: {'mass': 235.056651, 'abundance': None},
   236: {'mass': 236.057479, 'abundance': None},
   237: {'mass': 237.057123, 'abundance': None},
   238: {'mass': 238.058204, 'abundance': None},
   239: {'mass': 239.058239, 'abundance': None},
   240: {'mass': 240.059758, 'abundance': None},
   241: {'mass': 241.060098, 'abundance': None},
   242: {'mass': 242.061999, 'abundance': None},
   243: {'mass': 243.063005905, 'abundance': None},
   244: {'mass': 244.065178969, 'abundance': None},
   245: {'mass': 245.066359814, 'abundance': None},
   246: {'mass': 246.0686713, 'abundance': None},
   247: {'mass': 247.070305889, 'abundance': None},
   248: {'mass': 248.073141689, 'abundance': None},
   249: {'mass': 249.074983118, 'abundance': None},
   250: {'mass': 250.078317195, 'abundance': None},
   251: {'mass': 251.080760555, 'abundance': None},
   252: {'mass': 252.08431, 'abundance': None},
   253: {'mass': 253.08688, 'abundance': None},
   254: {'mass': 254.0906, 'abundance': None}},
  'color': '#8A4FE3'},
 'Cf': {'default': None,
  'vdw': 2.45,
  'isotopes': {237: {'mass': 237.062199272, 'abundance': None},
   238: {'mass': 238.06149, 'abundance': None},
   239: {'mass': 239.062482, 'abundance': None},
   240: {'mass': 240.062253447, 'abundance': None},
   241: {'mass': 241.06369, 'abundance': None},
   242: {'mass': 242.063754544, 'abundance': None},
   243: {'mass': 243.065475, 'abundance': None},
   244: {'mass': 244.065999447, 'abundance': None},
   245: {'mass': 245.068046755, 'abundance': None},
   246: {'mass': 246.068803685, 'abundance': None},
   247: {'mass': 247.070971348, 'abundance': None},
   248: {'mass': 248.072182905, 'abundance': None},
   249: {'mass': 249.074850428, 'abundance': None},
   250: {'mass': 250.076404494, 'abundance': None},
   251: {'mass': 251.079587171, 'abundance': None},
   252: {'mass': 252.081626507, 'abundance': None},
   253: {'mass': 253.085133723, 'abundance': None},
   254: {'mass': 254.087323575, 'abundance': None},
   255: {'mass': 255.091046, 'abundance': None},
   256: {'mass': 256.093442, 'abundance': None}},
  'color': '#A136D4'},
 'Es': {'default': None,
  'vdw': 2.45,
  'isotopes': {239: {'mass': 239.06831, 'abundance': None},
   240: {'mass': 240.068949, 'abundance': None},
   241: {'mass': 241.068592, 'abundance': None},
   242: {'mass': 242.069567, 'abundance': None},
   243: {'mass': 243.069508, 'abundance': None},
   244: {'mass': 244.070881, 'abundance': None},
   245: {'mass': 245.071192, 'abundance': None},
   246: {'mass': 246.072806474, 'abundance': None},
   247: {'mass': 247.073621929, 'abundance': None},
   248: {'mass': 248.075469, 'abundance': None},
   249: {'mass': 249.076409, 'abundance': None},
   250: {'mass': 250.078611, 'abundance': None},
   251: {'mass': 251.079991431, 'abundance': None},
   252: {'mass': 252.082979173, 'abundance': None},
   253: {'mass': 253.084821241, 'abundance': None},
   254: {'mass': 254.088024337, 'abundance': None},
   255: {'mass': 255.090273504, 'abundance': None},
   256: {'mass': 256.093597, 'abundance': None},
   257: {'mass': 257.095979, 'abundance': None},
   258: {'mass': 258.09952, 'abundance': None}},
  'color': '#B31FD4'},
 'Fm': {'default': None,
  'vdw': 2.45,
  'isotopes': {241: {'mass': 241.074311, 'abundance': None},
   242: {'mass': 242.07343, 'abundance': None},
   243: {'mass': 243.074414, 'abundance': None},
   244: {'mass': 244.074036, 'abundance': None},
   245: {'mass': 245.075354, 'abundance': None},
   246: {'mass': 246.075353334, 'abundance': None},
   247: {'mass': 247.076944, 'abundance': None},
   248: {'mass': 248.077185451, 'abundance': None},
   249: {'mass': 249.078926042, 'abundance': None},
   250: {'mass': 250.079519765, 'abundance': None},
   251: {'mass': 251.08154513, 'abundance': None},
   252: {'mass': 252.082466019, 'abundance': None},
   253: {'mass': 253.085180945, 'abundance': None},
   254: {'mass': 254.086852424, 'abundance': None},
   255: {'mass': 255.089963495, 'abundance': None},
   256: {'mass': 256.091771699, 'abundance': None},
   257: {'mass': 257.095105419, 'abundance': None},
   258: {'mass': 258.097077, 'abundance': None},
   259: {'mass': 259.100596, 'abundance': None},
   260: {'mass': 260.102809, 'abundance': None}},
  'color': '#B31FBA'},
 'Md': {'default': None,
  'vdw': 2.46,
  'isotopes': {244: {'mass': 244.081157, 'abundance': None},
   245: {'mass': 245.080864, 'abundance': None},
   246: {'mass': 246.081713, 'abundance': None},
   247: {'mass': 247.08152, 'abundance': None},
   248: {'mass': 248.082607, 'abundance': None},
   249: {'mass': 249.082857155, 'abundance': None},
   250: {'mass': 250.084164934, 'abundance': None},
   251: {'mass': 251.084774287, 'abundance': None},
   252: {'mass': 252.086385, 'abundance': None},
   253: {'mass': 253.087143, 'abundance': None},
   254: {'mass': 254.08959, 'abundance': None},
   255: {'mass': 255.091081702, 'abundance': None},
   256: {'mass': 256.093888, 'abundance': None},
   257: {'mass': 257.095537343, 'abundance': None},
   258: {'mass': 258.098433634, 'abundance': None},
   259: {'mass': 259.100445, 'abundance': None},
   260: {'mass': 260.10365, 'abundance': None},
   261: {'mass': 261.105828, 'abundance': None},
   262: {'mass': 262.109144, 'abundance': None}},
  'color': '#B30DA6'},
 'No': {'default': None,
  'vdw': 2.46,
  'isotopes': {248: {'mass': 248.086623, 'abundance': None},
   249: {'mass': 249.087802, 'abundance': None},
   250: {'mass': 250.087565, 'abundance': None},
   251: {'mass': 251.088942, 'abundance': None},
   252: {'mass': 252.08896607, 'abundance': None},
   253: {'mass': 253.09056278, 'abundance': None},
   254: {'mass': 254.090954211, 'abundance': None},
   255: {'mass': 255.093196439, 'abundance': None},
   256: {'mass': 256.094281912, 'abundance': None},
   257: {'mass': 257.096884203, 'abundance': None},
   258: {'mass': 258.098205, 'abundance': None},
   259: {'mass': 259.100998364, 'abundance': None},
   260: {'mass': 260.102641, 'abundance': None},
   261: {'mass': 261.105696, 'abundance': None},
   262: {'mass': 262.107463, 'abundance': None},
   263: {'mass': 263.110714, 'abundance': None},
   264: {'mass': 264.112734, 'abundance': None}},
  'color': '#BD0D87'},
 'Lr': {'default': None,
  'vdw': 2.46,
  'isotopes': {251: {'mass': 251.094289, 'abundance': None},
   252: {'mass': 252.095048, 'abundance': None},
   253: {'mass': 253.09503385, 'abundance': None},
   254: {'mass': 254.096238813, 'abundance': None},
   255: {'mass': 255.096562399, 'abundance': None},
   256: {'mass': 256.098494024, 'abundance': None},
   257: {'mass': 257.09948, 'abundance': None},
   258: {'mass': 258.101753, 'abundance': None},
   259: {'mass': 259.1029, 'abundance': None},
   260: {'mass': 260.105504, 'abundance': None},
   261: {'mass': 261.106879, 'abundance': None},
   262: {'mass': 262.109615, 'abundance': None},
   263: {'mass': 263.111293, 'abundance': None},
   264: {'mass': 264.114198, 'abundance': None},
   265: {'mass': 265.116193, 'abundance': None},
   266: {'mass': 266.119874, 'abundance': None}},
  'color': '#C70066'},
 'Rf': {'default': None,
  'vdw': None,
  'isotopes': {253: {'mass': 253.100528, 'abundance': None},
   254: {'mass': 254.100055, 'abundance': None},
   255: {'mass': 255.101267, 'abundance': None},
   256: {'mass': 256.101151464, 'abundance': None},
   257: {'mass': 257.102916796, 'abundance': None},
   258: {'mass': 258.103429895, 'abundance': None},
   259: {'mass': 259.105601, 'abundance': None},
   260: {'mass': 260.10644, 'abundance': None},
   261: {'mass': 261.108769591, 'abundance': None},
   262: {'mass': 262.109923, 'abundance': None},
   263: {'mass': 263.112461, 'abundance': None},
   264: {'mass': 264.113876, 'abundance': None},
   265: {'mass': 265.116683, 'abundance': None},
   266: {'mass': 266.118236, 'abundance': None},
   267: {'mass': 267.121787, 'abundance': None},
   268: {'mass': 268.123968, 'abundance': None}},
  'color': '#CC0059'},
 'Db': {'default': None,
  'vdw': None,
  'isotopes': {255: {'mass': 255.106919, 'abundance': None},
   256: {'mass': 256.107674, 'abundance': None},
   257: {'mass': 257.107520042, 'abundance': None},
   258: {'mass': 258.108972995, 'abundance': None},
   259: {'mass': 259.109491859, 'abundance': None},
   260: {'mass': 260.111297, 'abundance': None},
   261: {'mass': 261.111979, 'abundance': None},
   262: {'mass': 262.114067, 'abundance': None},
   263: {'mass': 263.114987, 'abundance': None},
   264: {'mass': 264.117297, 'abundance': None},
   265: {'mass': 265.1185, 'abundance': None},
   266: {'mass': 266.121032, 'abundance': None},
   267: {'mass': 267.122399, 'abundance': None},
   268: {'mass': 268.125669, 'abundance': None},
   269: {'mass': 269.127911, 'abundance': None},
   270: {'mass': 270.131399, 'abundance': None}},
  'color': '#D1004F'},
 'Sg': {'default': None,
  'vdw': None,
  'isotopes': {258: {'mass': 258.11304, 'abundance': None},
   259: {'mass': 259.114353, 'abundance': None},
   260: {'mass': 260.114383435, 'abundance': None},
   261: {'mass': 261.115948135, 'abundance': None},
   262: {'mass': 262.116338978, 'abundance': None},
   263: {'mass': 263.118299, 'abundance': None},
   264: {'mass': 264.11893, 'abundance': None},
   265: {'mass': 265.121089, 'abundance': None},
   266: {'mass': 266.121973, 'abundance': None},
   267: {'mass': 267.124323, 'abundance': None},
   268: {'mass': 268.125389, 'abundance': None},
   269: {'mass': 269.128495, 'abundance': None},
   270: {'mass': 270.130362, 'abundance': None},
   271: {'mass': 271.133782, 'abundance': None},
   272: {'mass': 272.135825, 'abundance': None},
   273: {'mass': 273.139475, 'abundance': None}},
  'color': '#D90045'},
 'Bh': {'default': None,
  'vdw': None,
  'isotopes': {260: {'mass': 260.121443, 'abundance': None},
   261: {'mass': 261.121395733, 'abundance': None},
   262: {'mass': 262.122654688, 'abundance': None},
   263: {'mass': 263.122916, 'abundance': None},
   264: {'mass': 264.124486, 'abundance': None},
   265: {'mass': 265.124955, 'abundance': None},
   266: {'mass': 266.12679, 'abundance': None},
   267: {'mass': 267.127499, 'abundance': None},
   268: {'mass': 268.129584, 'abundance': None},
   269: {'mass': 269.130411, 'abundance': None},
   270: {'mass': 270.133366, 'abundance': None},
   271: {'mass': 271.135115, 'abundance': None},
   272: {'mass': 272.138259, 'abundance': None},
   273: {'mass': 273.140294, 'abundance': None},
   274: {'mass': 274.143599, 'abundance': None},
   275: {'mass': 275.145766, 'abundance': None},
   276: {'mass': 276.149169, 'abundance': None},
   277: {'mass': 277.151477, 'abundance': None},
   278: {'mass': 278.154988, 'abundance': None}},
  'color': '#E00038'},
 'Hs': {'default': None,
  'vdw': None,
  'isotopes': {263: {'mass': 263.128479, 'abundance': None},
   264: {'mass': 264.12835633, 'abundance': None},
   265: {'mass': 265.129791744, 'abundance': None},
   266: {'mass': 266.130048783, 'abundance': None},
   267: {'mass': 267.131678, 'abundance': None},
   268: {'mass': 268.132011, 'abundance': None},
   269: {'mass': 269.133649, 'abundance': None},
   270: {'mass': 270.134313, 'abundance': None},
   271: {'mass': 271.137082, 'abundance': None},
   272: {'mass': 272.138492, 'abundance': None},
   273: {'mass': 273.141458, 'abundance': None},
   274: {'mass': 274.143217, 'abundance': None},
   275: {'mass': 275.14653, 'abundance': None},
   276: {'mass': 276.148348, 'abundance': None},
   277: {'mass': 277.151772, 'abundance': None},
   278: {'mass': 278.153753, 'abundance': None},
   279: {'mass': 279.157274, 'abundance': None},
   280: {'mass': 280.159335, 'abundance': None}},
  'color': '#E6002E'},
 'Mt': {'default': None,
  'vdw': None,
  'isotopes': {265: {'mass': 265.135937, 'abundance': None},
   266: {'mass': 266.137062253, 'abundance': None},
   267: {'mass': 267.137189, 'abundance': None},
   268: {'mass': 268.138649, 'abundance': None},
   269: {'mass': 269.138809, 'abundance': None},
   270: {'mass': 270.140322, 'abundance': None},
   271: {'mass': 271.140741, 'abundance': None},
   272: {'mass': 272.143298, 'abundance': None},
   273: {'mass': 273.144695, 'abundance': None},
   274: {'mass': 274.147343, 'abundance': None},
   275: {'mass': 275.148972, 'abundance': None},
   276: {'mass': 276.151705, 'abundance': None},
   277: {'mass': 277.153525, 'abundance': None},
   278: {'mass': 278.156487, 'abundance': None},
   279: {'mass': 279.158439, 'abundance': None},
   280: {'mass': 280.161579, 'abundance': None},
   281: {'mass': 281.163608, 'abundance': None},
   282: {'mass': 282.166888, 'abundance': None}},
  'color': '#EB0026'},
 'Ds': {'default': None,
  'vdw': None,
  'isotopes': {267: {'mass': 267.143726, 'abundance': None},
   268: {'mass': 268.143477, 'abundance': None},
   269: {'mass': 269.144750965, 'abundance': None},
   270: {'mass': 270.14458662, 'abundance': None},
   271: {'mass': 271.145951, 'abundance': None},
   272: {'mass': 272.146091, 'abundance': None},
   273: {'mass': 273.148455, 'abundance': None},
   274: {'mass': 274.149434, 'abundance': None},
   275: {'mass': 275.152085, 'abundance': None},
   276: {'mass': 276.153022, 'abundance': None},
   277: {'mass': 277.155763, 'abundance': None},
   278: {'mass': 278.157007, 'abundance': None},
   279: {'mass': 279.159984, 'abundance': None},
   280: {'mass': 280.161375, 'abundance': None},
   281: {'mass': 281.164545, 'abundance': None},
   282: {'mass': 282.166174, 'abundance': None},
   283: {'mass': 283.169437, 'abundance': None},
   284: {'mass': 284.171187, 'abundance': None}},
  'color': 'pink'},
 'Rg': {'default': None,
  'vdw': None,
  'isotopes': {272: {'mass': 272.153273, 'abundance': None},
   273: {'mass': 273.153393, 'abundance': None},
   274: {'mass': 274.155247, 'abundance': None},
   275: {'mass': 275.156088, 'abundance': None},
   276: {'mass': 276.158226, 'abundance': None},
   277: {'mass': 277.159322, 'abundance': None},
   278: {'mass': 278.16159, 'abundance': None},
   279: {'mass': 279.16288, 'abundance': None},
   280: {'mass': 280.165204, 'abundance': None},
   281: {'mass': 281.166757, 'abundance': None},
   282: {'mass': 282.169343, 'abundance': None},
   283: {'mass': 283.171101, 'abundance': None},
   284: {'mass': 284.173882, 'abundance': None},
   285: {'mass': 285.175771, 'abundance': None},
   286: {'mass': 286.178756, 'abundance': None}},
  'color': 'pink'},
 'Cn': {'default': None,
  'vdw': None,
  'isotopes': {276: {'mass': 276.161418, 'abundance': None},
   277: {'mass': 277.163535, 'abundance': None},
   278: {'mass': 278.164083, 'abundance': None},
   279: {'mass': 279.166422, 'abundance': None},
   280: {'mass': 280.167102, 'abundance': None},
   281: {'mass': 281.169563, 'abundance': None},
   282: {'mass': 282.170507, 'abundance': None},
   283: {'mass': 283.173202, 'abundance': None},
   284: {'mass': 284.17436, 'abundance': None},
   285: {'mass': 285.177227, 'abundance': None},
   286: {'mass': 286.178691, 'abundance': None},
   287: {'mass': 287.181826, 'abundance': None},
   288: {'mass': 288.183501, 'abundance': None}},
  'color': 'pink'},
 'Nh': {'default': None,
  'vdw': None,
  'isotopes': {278: {'mass': 278.170725, 'abundance': None},
   279: {'mass': 279.171187, 'abundance': None},
   280: {'mass': 280.173098, 'abundance': None},
   281: {'mass': 281.17371, 'abundance': None},
   282: {'mass': 282.17577, 'abundance': None},
   283: {'mass': 283.176666, 'abundance': None},
   284: {'mass': 284.178843, 'abundance': None},
   285: {'mass': 285.180106, 'abundance': None},
   286: {'mass': 286.182456, 'abundance': None},
   287: {'mass': 287.184064, 'abundance': None},
   288: {'mass': 288.186764, 'abundance': None},
   289: {'mass': 289.188461, 'abundance': None},
   290: {'mass': 290.191429, 'abundance': None}},
  'color': 'pink'},
 'Fl': {'default': None,
  'vdw': None,
  'isotopes': {284: {'mass': 284.181192, 'abundance': None},
   285: {'mass': 285.183503, 'abundance': None},
   286: {'mass': 286.184226, 'abundance': None},
   287: {'mass': 287.18672, 'abundance': None},
   288: {'mass': 288.187781, 'abundance': None},
   289: {'mass': 289.190517, 'abundance': None},
   290: {'mass': 290.191875, 'abundance': None},
   291: {'mass': 291.194848, 'abundance': None}},
  'color': 'pink'},
 'Mc': {'default': None,
  'vdw': None,
  'isotopes': {287: {'mass': 287.19082, 'abundance': None},
   288: {'mass': 288.192879, 'abundance': None},
   289: {'mass': 289.193971, 'abundance': None},
   290: {'mass': 290.196235, 'abundance': None},
   291: {'mass': 291.197725, 'abundance': None},
   292: {'mass': 292.200323, 'abundance': None}},
  'color': 'pink'},
 'Lv': {'default': None,
  'vdw': None,
  'isotopes': {289: {'mass': 289.198023, 'abundance': None},
   290: {'mass': 290.198635, 'abundance': None},
   291: {'mass': 291.201014, 'abundance': None},
   292: {'mass': 292.201969, 'abundance': None},
   293: {'mass': 293.204583, 'abundance': None}},
  'color': 'pink'},
 'Ts': {'default': None,
  'vdw': None,
  'isotopes': {291: {'mass': 291.205748, 'abundance': None},
   292: {'mass': 292.207861, 'abundance': None},
   293: {'mass': 293.208727, 'abundance': None},
   294: {'mass': 294.21084, 'abundance': None}},
  'color': 'pink'},
 'Og': {'default': None,
  'vdw': None,
  'isotopes': {293: {'mass': 293.213423, 'abundance': None},
   294: {'mass': 294.213979, 'abundance': None},
   295: {'mass': 295.216178, 'abundance': None}},
  'color': 'pink'}}



if __name__ == '__main__':
    parser = argparse.ArgumentParser(prog='Moments Calculator',description='Computes rotational constants and optionally internal rotation constants from xyz coordinates.',epilog='For additional documentation, see https://github.com/kncrabtree/moments.\nAuthor: Kyle N. Crabtree, kncrabtree@ucdavis.edu')
    
    parser.add_argument('filename',help='Name of xyz file (JMOLplot format)')
    
    opt_group = parser.add_argument_group('Input/output options')
    opt_group.add_argument('-b','--bohr',dest='bohr',action='store_true',help='Atomic coordinates in the input file are in Bohr')
    opt_group.add_argument('-q','--quiet',dest='quiet',action='store_true',help='Do not print text; only write output files')
    opt_group.add_argument('-3d','--3d-plots',dest='plot3d',action='store_true',help='Generate 3D plots instead of 2D. WARNING: 3D plotting is very slow!')
    opt_group.add_argument('-s','--no-plots',dest='noplots',action='store_true',help='Do not generate atomic coordinate plots')
    opt_group.add_argument('-d','--no-csv',dest='nocsv',action='store_true',help='Do not generate output csv file')
    opt_group.add_argument('-n','--name',dest='molname',help='Molecule name (optional, if omitted it is read from line 2 of the input file or the input filename)')
    opt_group.add_argument('-r','--rotor',dest='rotor_atoms',type=str,help='Indices of atoms in rotor. Atoms are indexed from 0. (optional, example -r 0,2,3,4). First atom must be the rotor atom closest to the rest of the molecular frame.')
    opt_group.add_argument('-ra','--rotor-axis',dest='rotor_axis_def',default='auto',choices=['auto','com-frame','principal','bond','centroid','normal'],help='Definition of the internal rotation axis. auto (default): principal for rotors with 4 or more atoms, com-frame otherwise. com-frame: through the rotor center of mass and the frame atom nearest the first rotor atom. principal: unique principal axis of the rotor atoms through their center of mass (symmetric tops; 3 or more rotor atoms). bond: along the bond between the nearest frame atom and the first rotor atom. centroid: from the first rotor atom to the centroid of the other rotor atoms (BELGI MOMENTS). normal: normal to the plane of the other rotor atoms (e.g. the H3 plane), through their centroid. The axis line is always built with the masses of the most abundant isotopes, so it is the same for all isotopologues. The angles between the chosen axis and the other definitions are also reported.')
    opt_group.add_argument('-o','--outfile',dest='outfile',help='Name of output file. If not specified, will use {input_filebase}-moments.csv')
    opt_group.add_argument('-p','--plotfile',dest='plotfile',help='Base filename for atomic coordindate plots. If not specified, will use {input_filebase}-ab.png, etc')
    opt_group.add_argument('-bo','--batch-outfile',dest='boutfile',help='Name of output file for a batch calculation. If not specified, will use {input_filebase}-all.csv. This argument has no effect if only a single isotopologue is calculated')
    opt_group.add_argument('-bf','--batch-folder',dest='boutfolder',help='If provided, output files for each individual calculation in a batch will be generated and stored in the indidated folder. The folder will be created if it does not exist')
    
    isogroup = parser.add_mutually_exclusive_group()
    isogroup.add_argument('-i','--isotopes',dest='isotopes',help='Use nonstandard isotopes. Specify as list of index-massnumber (example: -i 0-18,1-2,2-2,3-13 for ^18O,D,D,^13C, if those are the first 4 atoms in the file). Alternatively, add the mass number to the end of the respective line in the input file. Isotopes specified on the command line will supersede those specified in the input file. An atom may only appear once (if the same atom is indicated multiple times, only the last entry will be used).')
    isogroup.add_argument('-t','--threshold-subs',type=float,dest='thresholdsubs',help='Perform calculation for parent and every isotopologue whose natural abundance is above the indicated threshold. The threshold may be entered in either floating point or scientific notation. Note that the fractional abundance calculation is for the whole molecule, not the individual nucleus. For instance, for a hydrocarbon, a threshold of 0.01 will include all single-13C substitutions, while for a Cl-containing molecule it would not include any 13-C substitutions owing to the abundances of the two primary Cl isotopes. This mode implies --no-csv and --no-plots; to override this behavior, provide the --batch-folder option, and the results from each calculation will be stored there. A single csv output file will be generated (see --batch-outfile).')
    isogroup.add_argument('-a','--auto-single-subs',dest='autosubs',help='Perform calculation for parent and all singly-subsituted isotopologues involving the listed elements (case sensitive). The substitution will be the second-most naturally abundant isotopologue. This mode implies --no-csv and --no-plots; to override this behavior, provide the --batch-folder option, and the results from each calculation will be stored there. A single csv output file will be generated (see --batch-outfile). For example, to generate all D and ^13C singly-substituted isotopologues, use -a H,C.')
    isogroup.add_argument('-m','--manual-single-subs',dest='manualsubs',help='Perform calculation for parent and the specified single isotope substitutions. The format is the same as for --isotopes, with the exception that the same atom may apper multiple times. This mode implies --no-csv and --no-plots; to override this behavior, provide the --batch-folder option, and the results from each calculation will be stored there. A single csv output file will be generated (see --batch-outfile). For example, assume atom 10 is S; to compute the parent (32S) as well as 33S and 34S, use -m 10-33,10-34.')
    isogroup.add_argument('-e','--explicit-subs',dest='explicitsubs',help='Perform calculation for parent and the specified substitutions. The format is similar to --isotopes, with each set of substitutions separated by semicolons. The list must be contained in quotes. This mode implies --no-csv and --no-plots; to override this behavior, provide the --batch-folder option, and the results from each calculation will be stored there. A single csv output file will be generated (see --batch-outfile). For example, assume atoms 1 and 3 are C and atom 2 is O. Passing -e "1-13;3-13;1-13,3-13;2-18;1-13,2-18" would perform the following sets of calculations: 12-16-12, 13-16-12, 13-16-13, 12-16-13, 12-18-12, and 13-18-12.')
    isogroup.add_argument('-c','--combo-subs',dest='combosubs',help='Perform calculation for parent and every combination of the indicated substitutions. The format is the same as for --isotopes, with the exception that the same atom may apper multiple times. This mode implies --no-csv and --no-plots; to override this behavior, provide the --batch-folder option, and the results from each calculation will be stored there. A single csv output file will be generated (see --batch-outfile). For example, assume atom 0 is C, atom 1 is D, and atom 2 is S. Passing -c 0-13,1-2,2-33,2-34 will perform the calculations 12-1-32 (parent), 13-1-32, 12-2-32, 12-1-33, 12-1-34, 13-2-32, 13-1-33, 13-1-34, 12-2-33, 12-2-34, 13-2-33, and 13-2-34.')

    
    args = parser.parse_args()
    
    #construct rotor_atoms and isotopes if needed
    rotor_atoms = args.rotor_atoms
    if rotor_atoms is not None:
        rotor_atoms = np.asarray(rotor_atoms.split(','),dtype=np.int64)
        
    def calculate(*a,**kw):
        """moments_calc; an invalid input (rotor validation raises ValueError)
        exits with a message and status 2 instead of a traceback."""
        try:
            return moments_calc(*a,**kw)
        except ValueError as e:
            parser.error(str(e))

    batch_mode = args.autosubs is not None or args.manualsubs is not None or args.explicitsubs is not None or args.combosubs is not None or args.thresholdsubs is not None
    
    if not batch_mode:
        isotopes = None
        if args.isotopes is not None:
            isotopes = {}
            ll = args.isotopes.split(',')
            for l in ll:
                #isotope should be specifed as index-massnum
                i = l.split('-')
                isotopes[int(i[0])]=int(i[1])

        calculate(args.filename,
                     rotor_atoms=rotor_atoms,
                     rotor_axis_def=args.rotor_axis_def,
                     isotopes=isotopes,
                     outfile=args.outfile,
                     nooutfile=args.nocsv,
                     quiet=args.quiet,
                     plot3d=args.plot3d,
                     noplots=args.noplots,
                     plotfile=args.plotfile,
                     bohr=args.bohr,
                     molname=args.molname)
        
    else:
        #generate a list of isotopes, perform calculation for each; collecting output.
        isotopes = []
        name,atoms,_,_ = readjmol(args.filename)
        if args.autosubs is not None:
            for i,a in enumerate(atoms):
                if a.symbol in [s.strip() for s in args.autosubs.split(',')]:
                    k = a.element_dict['isotopes'].keys()
                    abundances = [ x['abundance'] for x in a.element_dict['isotopes'].values() if x['abundance'] is not None ]
                    mns = [ key for key in k if a.element_dict['isotopes'][key]['abundance'] is not None ]
                    if len(abundances) < 2:
                        raise Exception(f'{a.symbol} has fewer than 2 naturally occurring isotopes. Try --manual-subs instead.')
                    iso_mn = mns[np.argsort(np.asarray(abundances))[-2]]
                    isotopes.append({ i : iso_mn})
        elif args.manualsubs is not None:
            ll = args.manualsubs.split(',')
            for l in ll:
                #isotope should be specifed as index-massnum
                i = l.split('-')
                isotopes.append({int(i[0]):int(i[1])})
        elif args.explicitsubs is not None:
            il = args.explicitsubs.split(';')
            for ii in il:
                idict = {}
                ll = ii.split(',')
                for l in ll:
                    i = l.split('-')
                    idict[int(i[0])]=int(i[1])
                isotopes.append(idict)
        elif args.combosubs is not None:
            #every combination with at most one substitution per atom,
            #ordered by number of substitutions
            per_atom = {}
            for l in args.combosubs.split(','):
                idx,mn = (int(x) for x in l.split('-'))
                if mn not in per_atom.setdefault(idx,[]):
                    per_atom[idx].append(mn)
            for nsub in range(1,len(per_atom)+1):
                for idxs in itertools.combinations(per_atom,nsub):
                    for mns in itertools.product(*(per_atom[x] for x in idxs)):
                        isotopes.append(dict(zip(idxs,mns)))
        elif args.thresholdsubs is not None:
            for i,a in enumerate(atoms):
                k = a.element_dict['isotopes'].keys()
                abundances = [ x['abundance']/100 for x in a.element_dict['isotopes'].values() if x['abundance'] is not None and x['abundance'] > args.thresholdsubs*100 ]
                mns = np.asarray([ key for key in k if a.element_dict['isotopes'][key]['abundance'] is not None
                                  and a.element_dict['isotopes'][key]['abundance'] > args.thresholdsubs*100 ])
                if len(mns) < 2:
                    continue

                mns = mns[np.argsort(np.asarray(abundances))][::-1][1:]
                for iso_mn in mns:
                    for d in isotopes:
                        if i not in d.keys():
                            new_d = d.copy()
                            new_d[i] = iso_mn
                            if np.prod(np.asarray([Atom(a.symbol,new_d[x]).abundance if x in new_d else Atom(a.symbol).abundance for x,a in enumerate(atoms)])) > args.thresholdsubs:
                                isotopes.append(new_d)
                    if np.prod(np.asarray([Atom(a.symbol,iso_mn).abundance if x==i else Atom(a.symbol).abundance for x,a in enumerate(atoms)])) > args.thresholdsubs:
                        isotopes.append({ i : iso_mn})

        
        if args.molname:
            basename = args.molname
        else:
            basename = name

        # Ensure basename has no file extension when used for batch folder output
        if args.boutfolder and '.' in basename and basename.rsplit('.', 1)[-1].lower() not in ['xyz', '']:
            basename = basename.rsplit('.', 1)[0]

        if args.boutfile is None:
            boutfile = basename+'-all.csv'
        else:
            boutfile = args.boutfile
            
        nocsv = args.nocsv
        noplots = args.noplots
        
        if args.boutfolder is None:
            nocsv = True
            noplots = True
            ofbase = None
            pfbase = None
        else:
            p = Path(args.boutfolder)
            p.mkdir(parents=True, exist_ok=True)
            if args.outfile:
                ofbase = str(p / args.outfile)
            else:
                ofbase = str(p / basename)
            if args.plotfile:
                pfbase = str(p / args.plotfile)
            else:
                pfbase = str(p / basename)
            
        # Strip extension and add numbering using Path for consistent behavior
        of = None
        pf = None
        if ofbase:
            of = str(p / f'{Path(ofbase).stem}1.csv')
        if pfbase:
            pf = str(p / f'{Path(pfbase).stem}1')

        df,figs,_ = calculate(args.filename,
                     rotor_atoms=rotor_atoms,
                     rotor_axis_def=args.rotor_axis_def,
                     isotopes=None,
                     outfile=of,
                     quiet=True,
                     noplots=noplots,
                     plot3d=args.plot3d,
                     nooutfile = nocsv,
                     plotfile=pf,
                     bohr=args.bohr,
                     molname=args.molname)
        out_dfs = [df]
        for f in figs:
            plt.close(f)
        for n,i in enumerate(isotopes):
            of = str(p / f'{Path(ofbase).stem}{n+2}.csv') if ofbase else None
            pf = str(p / f'{Path(pfbase).stem}{n+2}') if pfbase else None
            df,figs,_ = calculate(args.filename,
                     rotor_atoms=rotor_atoms,
                     rotor_axis_def=args.rotor_axis_def,
                     isotopes=i,
                     outfile=of,
                     quiet=True,
                     noplots=noplots,
                     plot3d=args.plot3d,
                     nooutfile = nocsv,
                     plotfile=pf,
                     bohr=args.bohr,
                     molname=args.molname)
            out_dfs.append(df)
            for f in figs:
                plt.close(f)
        
        isotope_labels = ["Parent"]
        for i in isotopes:
            thisl = []
            for key,val in i.items():
                thisl.append(f'{atoms[key].symbol}{key}-{val}')
            isotope_labels.append(str.join(",",thisl))
            
        total_df = pd.DataFrame()
        total_df.insert(0,'param',out_dfs[0].param[1:])
        for il,df in zip(isotope_labels,out_dfs):
            total_df.insert(len(total_df.columns),il,df.value[1:])
        total_df.insert(len(total_df.columns),'unit',out_dfs[0].unit[1:])
        
        if not args.nocsv:
            total_df.to_csv(boutfile,index=False)
        
        if not args.quiet:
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
                    
                    
                    
                
        
                
            
                    
        
    
    
