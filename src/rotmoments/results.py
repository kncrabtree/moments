"""compute: rotational and internal-rotation constants for one geometry, held
in a Result; to_dataframe and moments_calc turn it into tables, text and plots."""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.linalg as la
import pandas as pd

from .elements import Atom
from .inertia import abc, amuMHz, com, distance, vec_align
from .inertia import bohr as bohr_radius
from .io import readjmol
from .plot import plot_result, save_figures
from .report import print_result
from .rotor import rotor_axis_definitions, rotor_kinetics, vec_angle, xiam_angles

#MHz per cm-1
CM1 = 29979.2458

#XIAM axis representations: the (x,y,z) axes as indices into (a,b,c)
REPRESENTATIONS = { 'Ir' : [1,2,0], 'IIr' : [2,0,1], 'IIIr' : [0,1,2], 'Il' : [2,1,0], 'IIl' : [0,2,1], 'IIIl' : [1,0,2] }


@dataclass
class XiamRepresentation:
    """XIAM/CAM quantities in one axis representation: BJ, BK and B- in MHz,
    the angles in rad."""
    BJ: float
    BK: float
    B_minus: float
    delta: float
    epsilon: float
    beta: float
    gamma: float


def rho_direction(rho):
    """Unit vector along rho, signed so that its a component is nonnegative
    (the RAM a axis is the line along rho)."""
    rho_norm = rho/np.sqrt(np.sum(rho**2))
    if rho_norm[0] < 0:
        rho_norm = -rho_norm
    return rho_norm


@dataclass
class RotorResult:
    """Internal-rotor quantities for rigid rotation about the rotor axis.
    All vectors are in the principal axis system (a,b,c), in angstrom;
    rotational constants are in MHz and I_alpha in amu A^2.

    rotor_atoms: tuple of the rotor atom indices (first is bonded to the frame)
    frame_atom: index of the frame atom nearest the first rotor atom
    axis_definition: the axis definition used ('auto' is resolved)
    axis: unit direction lambda, from the frame toward the rotor
    axis_point: a point on the axis line
    axis_angles: angle (deg) between the chosen axis and each other definition
    i_alpha: moment of inertia of the rotor about the axis
    F0: h/(8 pi^2 I_alpha) (MHz)
    F: RAM torsion-rotation constant (MHz)
    r: I_red/I_alpha
    rho: the rho vector
    F_xiam_model: F with rho parallel to lambda_g I_alpha/I_g (XIAM)
    rho_model_angle: angle (deg) between rho and that XIAM-model rho
    ram_rotation: rotation taking a onto the rho line (PAM to RAM)
    ram_constants: rotational-constant tensor in the RAM frame
    xiam: XiamRepresentation for each of the six axis representations
    """
    rotor_atoms: tuple
    frame_atom: int
    axis_definition: str
    axis: np.ndarray
    axis_point: np.ndarray
    axis_angles: dict
    i_alpha: float
    F0: float
    F: float
    r: float
    rho: np.ndarray
    F_xiam_model: float
    rho_model_angle: float
    ram_rotation: np.ndarray
    ram_constants: np.ndarray
    xiam: dict = field(default_factory=dict)

    @property
    def rho_magnitude(self):
        return np.sqrt(np.sum(self.rho**2))

    @property
    def rho_direction(self):
        return rho_direction(self.rho)

    @property
    def A_ram(self):
        return np.abs(self.ram_constants[0,0])

    @property
    def B_ram(self):
        return np.abs(self.ram_constants[1,1])

    @property
    def C_ram(self):
        return np.abs(self.ram_constants[2,2])

    @property
    def D_ab(self):
        return (self.ram_constants[0,1]+self.ram_constants[1,0])/2

    @property
    def D_bc(self):
        return (self.ram_constants[1,2]+self.ram_constants[2,1])/2

    @property
    def D_ac(self):
        return (self.ram_constants[0,2]+self.ram_constants[2,0])/2


@dataclass
class Result:
    """Geometry and spectroscopic parameters of one isotopologue.

    name: molecule name
    atoms: list of Atom
    masses: atomic masses (amu)
    coords: coordinates (angstrom) as read from the input file (after any
        Bohr conversion), in the input orientation and origin
    pas_coords: coordinates (n x 3, angstrom) in the principal axis system,
        columns in (a,b,c) order, after the sign convention
    rotational_constants: (A,B,C) in MHz
    principal_moments: principal moments of inertia in ascending order (amu A^2)
    principal_axes: columns are the principal axes in the input frame
    abundance: fractional natural abundance of this isotopologue
    rotor: RotorResult, or None if no rotor was given
    """
    name: str
    atoms: list
    masses: np.ndarray
    coords: np.ndarray
    pas_coords: np.ndarray
    rotational_constants: np.ndarray
    principal_moments: np.ndarray
    principal_axes: np.ndarray
    abundance: float
    rotor: RotorResult = None

    @property
    def second_moments(self):
        """(Paa, Pbb, Pcc) in amu A^2."""
        p = self.principal_moments
        return ((p[1]+p[2]-p[0])/2,(p[2]+p[0]-p[1])/2,(p[0]+p[1]-p[2])/2)

    @property
    def inertial_defect(self):
        p = self.principal_moments
        return p[2]-p[1]-p[0]

    @property
    def distance_matrix(self):
        """Interatomic distances (angstrom)."""
        return distance(self.pas_coords[None,:,:],self.pas_coords[:,None,:])


def compute(xyzfile,rotor_atoms=None,isotopes=None,bohr=False,molname=None,rotor_axis_def='auto'):
    """
    Computes spectroscopic parameters from atomic coordinates with up to one
    internal rotor. Prints nothing, plots nothing and writes no files.

    Parameters are those of moments_calc with the same names.

    Returns
    -------
    Result
    """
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
    abundance = np.prod([x.abundance for x in a])

    rotor = None
    if rotor_atoms is not None:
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
        #plotting bond test, which misses e.g. Se-C)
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

        #the RAM a axis is the line along rho; fix its sign (rho_a >= 0) so the
        #RAM frame, which is the minimal rotation taking a onto that axis, does
        #not depend on the sign convention of the rotor axis direction
        rho_norm = rho_direction(rho)
        ram_rot_matrix = vec_align([1,0,0],rho_norm)
        inv_rot_matrix = la.inv(ram_rot_matrix)
        ram_rc = inv_rot_matrix @ np.eye(3)*rc @ ram_rot_matrix

        xiam = {}
        for rep,ax in REPRESENTATIONS.items():
            XYZ_rep = rc[ax]
            BJ = (XYZ_rep[0]+XYZ_rep[1])/2.
            BK = XYZ_rep[2]-BJ
            Bm = (XYZ_rep[0]-XYZ_rep[1])/2.
            rho_rep = rho_sym[ax] #XIAM model rho; [0] = rho_a, 1=b, 2=c
            lambda_rep = rotor_axis[ax]
            delta,epsilon,beta,gamma = xiam_angles(lambda_rep,rho_rep)
            xiam[rep] = XiamRepresentation(BJ,BK,Bm,delta,epsilon,beta,gamma)

        rotor = RotorResult(rotor_atoms=tuple(int(i) for i in rotor_atoms),frame_atom=nearest,axis_definition=rotor_axis_def,
                            axis=rotor_axis,axis_point=axis_point,axis_angles=axis_angles,
                            i_alpha=i_alpha,F0=F0,F=F,r=r,rho=rho,F_xiam_model=F_sym,
                            rho_model_angle=rho_model_angle,ram_rotation=ram_rot_matrix,
                            ram_constants=ram_rc,xiam=xiam)

    return Result(name=name,atoms=list(a),masses=m,coords=c,pas_coords=pcoords,
                  rotational_constants=rc,principal_moments=pmoi,principal_axes=pax,
                  abundance=abundance,rotor=rotor)


def to_dataframe(result):
    """Long-format table of a Result with columns param, value, unit, comment."""
    rc = result.rotational_constants
    pmoi = result.principal_moments
    rows = []
    rows.append(['',result.name,'',''])
    rows.append(['A',rc[0],'MHz','PAM Rotational Constant'])
    rows.append(['B',rc[1],'MHz','PAM Rotational Constant'])
    rows.append(['C',rc[2],'MHz','PAM Rotational Constant'])
    rows.append(['A',rc[0]/CM1,'cm-1','PAM Rotational Constant'])
    rows.append(['B',rc[1]/CM1,'cm-1','PAM Rotational Constant'])
    rows.append(['C',rc[2]/CM1,'cm-1','PAM Rotational Constant'])
    rows.append(['Paa',(pmoi[1]+pmoi[2]-pmoi[0])/2,'amu A^2','PAM Second Moment'])
    rows.append(['Pbb',(pmoi[2]+pmoi[0]-pmoi[1])/2,'amu A^2','PAM Second Moment'])
    rows.append(['Pcc',(pmoi[0]+pmoi[1]-pmoi[2])/2,'amu A^2','PAM Second Moment'])
    rows.append(['Delta',pmoi[2]-pmoi[1]-pmoi[0],'amu A^2','PAM Inertial Defect'])

    rot = result.rotor
    if rot is not None:
        rho = rot.rho
        rows.append(['Rotor',str(np.asarray(rot.rotor_atoms)),'index','Atoms in rotor'])
        rows.append(['F0',rot.F0,'MHz','CAM Rotor Rotational Constant'])
        rows.append(['F0',rot.F0/1000.0,'GHz','CAM Rotor Rotational Constant (XIAM)'])
        rows.append(['F0',rot.F0/CM1,'cm-1','CAM Rotor Rotational Constant'])
        rows.append(['I_alpha',rot.i_alpha,'amu A^2','Rotor Moment of Inertia about the rotor axis'])
        rows.append(['Rotor axis',rot.axis_definition,'','Rotor axis definition'])
        for k,v in rot.axis_angles.items():
            rows.append([f'angle({k})',v,'deg',f'Angle between {rot.axis_definition} and {k} rotor axes'])
        rows.append(['lambda_a',rot.axis[0],'','Direction Cosine of Rotor'])
        rows.append(['lambda_b',rot.axis[1],'','Direction Cosine of Rotor'])
        rows.append(['lambda_c',rot.axis[2],'','Direction Cosine of Rotor'])
        rows.append(['rho_a',rho[0],'','Component of rho Axis'])
        rows.append(['rho_b',rho[1],'','Component of rho Axis'])
        rows.append(['rho_c',rho[2],'','Component of rho Axis'])
        rows.append(['r',rot.r,'','r Parameter for F Calculation' ])
        rows.append(['rho',rot.rho_magnitude,'','Magnitude of rho Vector'])
        rows.append(['F',rot.F,'MHz','RAM Torsion-Rotational Constant'])
        rows.append(['F (XIAM model)',rot.F_xiam_model,'MHz','F0/r with rho parallel to lambda_g*I_alpha/I_g (as XIAM)'])
        rows.append(['rho model angle',rot.rho_model_angle,'deg','Angle between exact rho and the XIAM-model rho'])
        rows.append(['A_ram',rot.A_ram,'MHz','RAM Rotational Constant'])
        rows.append(['B_ram',rot.B_ram,'MHz','RAM Rotational Constant'])
        rows.append(['C_ram',rot.C_ram,'MHz','RAM Rotational Constant'])
        rows.append(['D_ab',rot.D_ab,'MHz','RAM Off-Diagonal Rotational Constant'])
        rows.append(['D_bc',rot.D_bc,'MHz','RAM Off-Diagonal Rotational Constant'])
        rows.append(['D_ac',rot.D_ac,'MHz','RAM Off-Diagonal Rotational Constant'])
        rows.append(['F',rot.F/CM1,'cm-1','RAM Torsion-Rotational Constant'])
        rows.append(['A_ram',rot.A_ram/CM1,'cm-1','RAM Rotational Constant'])
        rows.append(['B_ram',rot.B_ram/CM1,'cm-1','RAM Rotational Constant'])
        rows.append(['C_ram',rot.C_ram/CM1,'cm-1','RAM Rotational Constant'])
        rows.append(['D_ab',rot.D_ab/CM1,'cm-1','RAM Off-Diagonal Rotational Constant'])
        rows.append(['D_bc',rot.D_bc/CM1,'cm-1','RAM Off-Diagonal Rotational Constant'])
        rows.append(['D_ac',rot.D_ac/CM1,'cm-1','RAM Off-Diagonal Rotational Constant'])

        for rep,x in rot.xiam.items():
            rows.append([f'BJ{rep}',x.BJ/1000.,'GHz',f'XIAM (Bx+By)/2 ({rep} representation)'])
            rows.append([f'BK{rep}',x.BK/1000.,'GHz',f'XIAM Bz-(Bx+By)/2 ({rep} representation)'])
            rows.append([f'B-{rep}',x.B_minus/1000.,'GHz',f'XIAM (Bx-By)/2 ({rep} representation)'])
            rows.append([f'd{rep}',x.delta,'rad',f'CAM delta angle ({rep} representation)'])
            rows.append([f'e{rep}',x.epsilon,'rad',f'CAM epsilon angle ({rep} representation)'])
            rows.append([f'b{rep}',x.beta,'rad',f'CAM beta angle ({rep} representation)'])
            rows.append([f'g{rep}',x.gamma,'rad',f'CAM gamma angle ({rep} representation)'])
            rows.append([f'BJ{rep}',x.BJ/CM1,'cm-1',f'XIAM (Bx+By)/2 ({rep} representation)'])
            rows.append([f'BK{rep}',x.BK/CM1,'cm-1',f'XIAM Bz-(Bx+By)/2 ({rep} representation)'])
            rows.append([f'B-{rep}',x.B_minus/CM1,'cm-1',f'XIAM (Bx-By)/2 ({rep} representation)'])
            rows.append([f'd{rep}',x.delta*180/np.pi,'deg',f'CAM delta angle ({rep} representation)'])
            rows.append([f'e{rep}',x.epsilon*180/np.pi,'deg',f'CAM epsilon angle ({rep} representation)'])
            rows.append([f'b{rep}',x.beta*180/np.pi,'deg',f'CAM beta angle ({rep} representation)'])
            rows.append([f'g{rep}',x.gamma*180/np.pi,'deg',f'CAM gamma angle ({rep} representation)'])

    pcoords = result.pas_coords
    for i,x in enumerate(result.atoms):
        rows.append([f'{x.symbol}{i}',x.mass,'amu',f'{pcoords[i,0]:.8f},{pcoords[i,1]:.8f},{pcoords[i,2]:.8f}'])

    rows.append(['f_a',result.abundance,'','Fractional abundance of this isotopologue'])
    return pd.DataFrame(rows,columns=['param','value','unit','comment'],dtype=object)


def moments_calc(xyzfile,rotor_atoms=None,isotopes=None,quiet=False,noplots=False,plot3d=False,nooutfile=False,outfile=None,plotfile=None,bohr=False,molname=None,rotor_axis_def='auto'):
    """
    Computes spectroscopic parameters from atomic coordinates
    with up to one internal rotor.
    
    Prints a report, writes a csv file containing the parameters, and
    generates figures showing molecular geometry and rotor axes. The
    computation itself is compute(); this wraps it with the output steps.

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
    
    result = compute(xyzfile,rotor_atoms=rotor_atoms,isotopes=isotopes,bohr=bohr,molname=molname,rotor_axis_def=rotor_axis_def)
    if not quiet:
        print_result(result)
    figs,axes = [],[]
    if not noplots:
        figs,axes = plot_result(result,plot3d)
    df = to_dataframe(result)

    if outfile is None:
        outfile = str(Path(xyzfile).with_suffix(''))+"-moments.csv"

    if not noplots:
        if plotfile is None:
            plotfile = str(Path(xyzfile).with_suffix(''))
        save_figures(figs,plotfile)

    if not nooutfile:
        df.to_csv(outfile,index=False)
    return df,figs,axes
