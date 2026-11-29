"""compute: rotational and internal-rotation constants for one geometry, held
in a Result; moments_calc turns it into tables, files, text and plots."""
import numbers
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.linalg as la

from .elements import Atom, IsotopeWarning, elements, unabundant_isotopes
from .inertia import abc, amuMHz, com, distance, vec_align
from .inertia import bohr as bohr_radius
from .geometry import Geometry, GeometryWarning, read_geometry
from .plot import plot_result, save_figures
from .render import DEFAULT_OVERLAYS
from .report import print_files_written, print_result
from .rotor import (MIN_AXIS_OFFSET, MIN_I_ALPHA, MIN_NORMALIZED_I_RED, line_angle_a, rotor_axis_definitions, rotor_kinetics, torsion_coupling, vec_angle, xiam_angles,
                    xiam_model_coupling)
from .rotortypes import UNMATCHED, RotorSymmetryWarning, adjacency, match_rotor_type, symmetry_diagnostic, unmatched_axis, warn_symmetry
from .tidy import output_paths, to_json, to_record, to_table, write_csv

#the warnings a calculation records in its output files
RECORDED_WARNINGS = (GeometryWarning, IsotopeWarning, RotorSymmetryWarning)

#(A - C)/A below this makes a top spherical for Ray's kappa
SPHERICAL_TOL = 1e-9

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
    axis_definition_requested: the definition asked for ('auto' if not given)
    rotor_type: the matched rotor type name (`rotortypes.PATTERNS`), 'unmatched' for a group of no type
    rotor_sigma: the type's nominal symmetry number, 0 when unmatched
    auto_axis_definition: what 'auto' resolves to for this rotor
    axis: unit direction lambda, from the frame toward the rotor
    axis_point: a point on the axis line
    axis_angles: angle (deg) between the chosen axis and each other definition
    i_alpha: moment of inertia of the rotor about the axis
    F0: h/(8 pi^2 I_alpha) (MHz)
    F: RAM torsion-rotation constant (MHz), exact kinetics with the other tops frozen
    i_red: reduced moment of inertia I_red = I_alpha - L.I^-1.L (amu A^2)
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
    i_red: float
    r: float
    rho: np.ndarray
    F_xiam_model: float
    rho_model_angle: float
    ram_rotation: np.ndarray
    ram_constants: np.ndarray
    xiam: dict = field(default_factory=dict)
    axis_definition_requested: str = 'auto'
    rotor_type: str = UNMATCHED
    rotor_sigma: int = 0
    auto_axis_definition: str = ''

    @property
    def rho_magnitude(self):
        return np.sqrt(np.sum(self.rho**2))

    @property
    def rho_direction(self):
        return rho_direction(self.rho)

    @property
    def axis_angle_a(self):
        """Angle (deg, in [0, 90]) between the rotor axis line and the a axis."""
        return line_angle_a(self.axis)

    @property
    def theta_ram(self):
        """Angle (deg) between the rho line (the RAM a axis) and the principal a axis:
        arccos of R_aa, in [0, 90]."""
        return float(np.degrees(np.arccos(np.clip(self.ram_rotation[0,0],-1.0,1.0))))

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
class TorsionCoupling:
    """Kinetic coupling of N >= 2 torsions: rigid tops about their axis lines,
    molecular center of mass fixed. Indices follow Result.rotors; matrices are
    N x N and symmetric.

    i_alpha: K, sum_i m_i u_ti.u_t'i (amu A^2); the diagonal is each rotor's i_alpha
    i_red: S = K - L^T I^-1 L (amu A^2); the diagonal is each rotor's I_red,
        with the other tops frozen
    F: hbar^2/2 S^-1 (MHz). The torsion-rotation Hamiltonian is
        sum_tt' F_tt' (p_t - rho_t.J)(p_t' - rho_t'.J), so F[0,1] is XIAM's F12
        (BELGI-2tops' f12 is 2*F[0,1]); F[t,t] is the coupled F_t, larger than
        RotorResult.F, which holds the other tops frozen
    F_xiam_model: the same matrix from XIAM's symmetric-top model (MHz)
    """
    i_alpha: np.ndarray
    i_red: np.ndarray
    F: np.ndarray
    F_xiam_model: np.ndarray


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
    rotors: tuple of RotorResult in input order, empty if no rotor was given
    input_file: the path of the input file as given to compute
    input_format: the reader format name ('xyz', 'orca', ...), '' if unknown
    input_frame: 0-based index of the frame read from the input file, None if unknown
    input_nframes: number of frames in the input file, None if unknown
    input_units: 'angstrom' or 'bohr', the units of the input coordinates
    coupling: TorsionCoupling of two or more rotors, else None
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
    rotors: tuple = ()
    input_file: str = ''
    input_units: str = 'angstrom'
    input_format: str = ''
    input_frame: int = None
    input_nframes: int = None
    coupling: TorsionCoupling = None

    @property
    def rotor(self):
        """The RotorResult of a one-rotor calculation, None if there is no
        rotor. Raises ValueError for two or more rotors: use rotors."""
        if len(self.rotors) > 1:
            raise ValueError(f'this Result has {len(self.rotors)} rotors; use Result.rotors')
        return self.rotors[0] if self.rotors else None

    @property
    def second_moments(self):
        """(Paa, Pbb, Pcc) in amu A^2."""
        p = self.principal_moments
        return ((p[1]+p[2]-p[0])/2,(p[2]+p[0]-p[1])/2,(p[0]+p[1]-p[2])/2)

    @property
    def kappa(self):
        """Ray's asymmetry parameter (2B - A - C)/(A - C). A linear molecule (A infinite)
        is the prolate limit -1; a spherical top, whose A - C is round-off, is NaN."""
        A,B,C = self.rotational_constants
        if np.isinf(A):
            return -1.0
        if A - C <= SPHERICAL_TOL*A:
            return float('nan')
        return float((2*B - A - C)/(A - C))

    @property
    def inertial_defect(self):
        p = self.principal_moments
        return p[2]-p[1]-p[0]

    @property
    def distance_matrix(self):
        """Interatomic distances (angstrom)."""
        return distance(self.pas_coords[None,:,:],self.pas_coords[:,None,:])


def _is_ordered(x):
    """True for an ordered sequence (list, tuple, range, array); the first
    rotor atom must be well defined, so sets and dicts are refused."""
    return isinstance(x,(Sequence,np.ndarray)) and not isinstance(x,(str,bytes))


def _rotor_lists(rotor_atoms):
    """The rotors as a list of lists of int: a flat ordered sequence of
    integers is one rotor, a sequence of such sequences is several. TypeError
    for anything else, including unordered containers."""
    def is_int(x):
        return isinstance(x,(int,np.integer)) and not isinstance(x,(bool,np.bool_))
    if not _is_ordered(rotor_atoms):
        raise TypeError('rotor_atoms must be an ordered sequence (list, tuple, range or array), not '
                        f'{type(rotor_atoms).__name__}: the first rotor atom must be well defined')
    seq = list(rotor_atoms)
    if not seq:
        raise ValueError('rotor_atoms is empty')
    if all(is_int(x) for x in seq):
        return [[int(x) for x in seq]]
    if all(_is_ordered(x) and np.ndim(x) == 1 for x in seq):
        out = []
        for x in seq:
            if len(x) == 0:
                raise ValueError('a rotor has no atoms')
            if not all(is_int(i) for i in x):
                raise TypeError(f'rotor atoms must be integers; got {list(x)!r}')
            out.append([int(i) for i in x])
        return out
    if any(isinstance(x,(set,frozenset,dict)) for x in seq):
        raise TypeError('each rotor must be an ordered sequence, not a set or dict: the first rotor atom must be '
                        'well defined')
    raise TypeError('rotor_atoms must be a sequence of integers (one rotor) or a sequence of such sequences; '
                    f'got {rotor_atoms!r}')


AXIS_DEFINITION_NAMES = ('auto','com-frame','bond','principal','centroid','normal')


def _axis_definitions_per_rotor(rotor_axis_def,n):
    """One axis definition per rotor from a string (all rotors) or a sequence."""
    if isinstance(rotor_axis_def,str):
        defs = [rotor_axis_def]*n
    elif _is_ordered(rotor_axis_def):
        defs = list(rotor_axis_def)
        if len(defs) != n:
            raise ValueError(f'rotor_axis_def has {len(defs)} entries for {n} rotor{"s" if n != 1 else ""}')
    else:
        defs = [None]
    for d in defs:
        if not isinstance(d,str):
            raise ValueError('rotor_axis_def must be a string or a sequence of strings from '
                             f'{", ".join(AXIS_DEFINITION_NAMES)}; got {rotor_axis_def!r}')
    return defs


def _check_rotor_set(rotor_lists,natoms):
    """Reject repeated and out-of-range indices within a rotor, and rotors that
    share atoms."""
    multi = len(rotor_lists) > 1
    for n,rot in enumerate(rotor_lists,1):
        label = f'Rotor {n}: ' if multi else ''
        if len(rot) < 2:
            raise ValueError(f'{label}A rotor needs at least 2 atoms; got {rot}')
        counts = {}
        for r in rot:
            counts[r] = counts.get(r,0)+1
        repeated = sorted(r for r,c in counts.items() if c > 1)
        if repeated:
            raise ValueError(f'{label}Rotor atom indices must be unique; repeated: {repeated}')
        for r in rot:
            if r < 0 or r >= natoms:
                raise ValueError(f'{label}Rotor atom index out of range: {r} (the molecule has {natoms} atoms, '
                                 f'indexed from 0)')
    for i in range(len(rotor_lists)):
        for j in range(i+1,len(rotor_lists)):
            si,sj = set(rotor_lists[i]),set(rotor_lists[j])
            if si < sj or sj < si:
                raise ValueError(f'Rotors {i+1} and {j+1} are nested (one is part of the other); '
                                 'nested rotors are not supported.')
            if si & sj:
                raise ValueError(f'Rotors {i+1} and {j+1} share atoms {sorted(si & sj)}; rotors must be disjoint.')


#a pair is covalently bonded when its distance is below this fraction of the sum of the vdW radii
COVALENT_FACTOR = 0.6


def covalent_bonds(distance_matrix,vdw):
    """Boolean bond matrix from the distance matrix (A) and the vdW radii (A): distance <
    COVALENT_FACTOR*(sum of radii). Looser than the plotting bond test, which misses e.g. Se-C.
    The diagonal is True."""
    return distance_matrix < COVALENT_FACTOR*(vdw[None,:]+vdw[:,None])


def auto_axis_definition(symbols,conn,rotor_atoms,frame_atom):
    """(rotor type, axis definition) that 'auto' resolves to: the matched rotor type's axis rule, else
    'com-frame' for fewer than 4 rotor atoms and 'bond' for 4 or more. The type is None when unmatched."""
    t = match_rotor_type(symbols,adjacency(conn),rotor_atoms,rotor_atoms[0],frame_atom)
    return t,(t.axis if t is not None else unmatched_axis(len(rotor_atoms)))


def _rotor_result(n,rotor_lists,axis_def,frame_idx,a,pcoords,m,m_parent,conn,pmoi,rc):
    """(RotorResult, rotor_kinetics tuple) of rotor n (0-based). The frame is
    every atom in no rotor, so each rotor is built with the other rotors'
    atoms excluded from it."""
    rotor_atoms = rotor_lists[n]
    multi = len(rotor_lists) > 1
    label = f'Rotor {n+1}: ' if multi else ''
    other_idx = frame_idx

    #a rotor whose first atom is bonded to another rotor and not to the frame
    if multi:
        first = rotor_atoms[0]
        if not any(conn[first,j] for j in other_idx):
            for k,rot in enumerate(rotor_lists):
                if k != n and any(conn[first,j] for j in rot):
                    raise ValueError(f'{label}The first rotor atom ({a[first].symbol}{first}) is bonded to rotor {k+1}, '
                                     'not to the frame; a rotor attached to another rotor is not supported.')

    #the first rotor atom must be the rotor atom closest to the frame
    frame_dist = [np.min(la.norm(pcoords[other_idx]-pcoords[r],axis=1)) for r in rotor_atoms]
    if int(np.argmin(frame_dist)) != 0:
        closest = rotor_atoms[int(np.argmin(frame_dist))]
        raise ValueError(f'{label}The first rotor atom ({a[rotor_atoms[0]].symbol}{rotor_atoms[0]}) must be the rotor atom '
                         f'bonded to the frame; {a[closest].symbol}{closest} is closer to the frame. '
                         f'Reorder the rotor atoms so that {closest} is first.')
    #frame atom nearest the first (attachment) rotor atom
    nearest = other_idx[np.argmin(np.sum((pcoords[rotor_atoms[0]]-pcoords[other_idx])**2,axis=1))]

    #rotor connectivity: rotor atoms must form one bonded group, and the
    #first rotor atom must be bonded to the frame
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
        raise ValueError(f'{label}Rotor atoms {loose} are not bonded to the rest of the rotor.')
    if not conn[rotor_atoms[0],nearest]:
        raise ValueError(f'{label}The first rotor atom ({a[rotor_atoms[0]].symbol}{rotor_atoms[0]}) is not bonded to the frame.')
    #exactly one bond leaves the rotor: from its first atom to a frame atom
    in_rotor = set(rotor_atoms)
    bonds = [(i,j) for i in rotor_atoms for j in range(len(a)) if j not in in_rotor and conn[i,j]]
    if len(bonds) != 1:
        owner = {j:k for k,rot in enumerate(rotor_lists,1) for j in rot}
        pairs = ', '.join(f'{a[i].symbol}{i}-{a[j].symbol}{j}' + (f' (rotor {owner[j]})' if j in owner else '')
                          for i,j in bonds)
        raise ValueError(f'{label}A rotor must have exactly one bond to the rest of the molecule, from its first '
                         f'atom to a frame atom; found {len(bonds)}: {pairs}. The rotor is incomplete, closed '
                         'into a ring, or bonded to another rotor.')

    #candidate rotor axes, each a (unit direction, point on axis) pair.
    #convention: the axis direction points from the frame toward the rotor.
    #The axis line is a geometric property of the torsional motion, which
    #(Born-Oppenheimer) does not depend on isotopes, so it is always built
    #with the masses of the most abundant isotopes; the isotopologue's own
    #masses enter only through the kinetic parameters below.
    axes_def = rotor_axis_definitions(pcoords,m_parent,rotor_atoms,nearest)
    requested_axis_def = axis_def
    rtype,auto_def = auto_axis_definition([x.symbol for x in a],conn,rotor_atoms,nearest)
    if axis_def == 'auto':
        axis_def = auto_def
    if rtype is not None and rtype.sigma >= 2:
        sym_axis,sym_point = axes_def['principal'] if 'principal' in axes_def else axes_def['bond']
        _,sym_angle = symmetry_diagnostic(pcoords,[x.symbol for x in a],rotor_atoms,sym_axis,sym_point,rtype.sigma)
        warn_symmetry(f'{label}{rtype.name}',rtype.sigma,sym_angle)
    if axis_def not in axes_def:
        raise ValueError(f"{label}Rotor axis definition '{axis_def}' is not available for this rotor "
                         f"(available: {', '.join(axes_def)})")
    rotor_axis, axis_point = axes_def[axis_def]
    #zero direction cosines that are only round-off (e.g. lambda_c of a
    #planar molecule) so their sign cannot flip D_ac, D_bc or the angles
    rotor_axis = np.where(np.abs(rotor_axis) < 1e-10, 0.0, rotor_axis)
    rotor_axis /= la.norm(rotor_axis)

    #angles between the chosen axis and the other definitions (deg)
    axis_angles = {k : np.degrees(np.arctan2(la.norm(np.cross(v[0],rotor_axis)),abs(v[0]@rotor_axis)))
                   for k,v in axes_def.items() if k != axis_def}

    #a linear (or nearly linear) group has no atom off the axis to turn
    rel = pcoords[rotor_atoms]-axis_point
    offset = la.norm(rel-np.outer(rel @ rotor_axis,rotor_axis),axis=1)
    if offset.max() < MIN_AXIS_OFFSET:
        raise ValueError(f'{label}Every rotor atom lies within {MIN_AXIS_OFFSET:g} A of the rotor axis (largest '
                         f'offset {offset.max():.3f} A); a linear or nearly linear group such as C#N or C#CH '
                         'cannot be an internal rotor.')

    #exact rigid-rotation kinetics about the chosen line (see rotor_kinetics)
    kinetics = rotor_kinetics(pcoords,m,rotor_atoms,rotor_axis,axis_point)
    i_alpha,L_tors,rho,i_red = kinetics
    rho = np.where(np.abs(rho) < 1e-12, 0.0, rho)
    if not i_alpha >= MIN_I_ALPHA:
        raise ValueError(f'{label}The rotor has no moment of inertia about the rotor axis (I_alpha = {i_alpha:.3g} '
                         f'amu A^2, below {MIN_I_ALPHA:g}); a linear group such as C#N or C#CH cannot be an '
                         'internal rotor.')
    F0 = amuMHz/i_alpha
    r = i_red/i_alpha
    if not r >= MIN_NORMALIZED_I_RED:
        raise ValueError(f'{label}The reduced moment of inertia is degenerate: I_red/I_alpha = {r:.3g} '
                         f'(below {MIN_NORMALIZED_I_RED:g}); the rotor axis is nearly a principal axis of a frame '
                         'with no inertia about it, so the torsion is not an internal rotation.')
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

    rotor = RotorResult(rotor_atoms=tuple(int(i) for i in rotor_atoms),frame_atom=nearest,axis_definition=axis_def,
                        axis=rotor_axis,axis_point=axis_point,axis_angles=axis_angles,
                        i_alpha=i_alpha,F0=F0,F=F,i_red=i_red,r=r,rho=rho,F_xiam_model=F_sym,
                        rho_model_angle=rho_model_angle,ram_rotation=ram_rot_matrix,
                        ram_constants=ram_rc,xiam=xiam,
                        axis_definition_requested=requested_axis_def,
                        rotor_type=rtype.name if rtype is not None else UNMATCHED,
                        rotor_sigma=rtype.sigma if rtype is not None else 0,auto_axis_definition=auto_def)
    return rotor,kinetics


def _read_input(xyzfile,bohr,frame,input_format):
    """The Geometry for compute: xyzfile itself, or the frame read from a path."""
    if isinstance(xyzfile,Geometry):
        if frame is not None or input_format is not None:
            raise ValueError('frame and input_format apply only when reading a file; '
                             'a Geometry is already one frame of a file')
        if bohr and xyzfile.units != 'bohr':
            raise ValueError('bohr=True but the Geometry is in angstrom; read it with '
                             "units='bohr' or pass bohr=False")
        return xyzfile
    return read_geometry(xyzfile,input_format,frame,units='bohr' if bohr else 'angstrom')


def _isotope_atoms(geometry,isotopes):
    """The atoms of geometry with the mass numbers in isotopes (atom index ->
    mass number) applied on top of the geometry's own. An IsotopeWarning names
    each requested isotope that has no natural abundance."""
    mass_numbers = list(geometry.mass_numbers)
    n = len(mass_numbers)
    for idx,mn in (isotopes or {}).items():
        if isinstance(idx,bool) or not isinstance(idx,numbers.Integral):
            raise ValueError(f'isotope atom index must be an integer, got {idx!r}')
        if not 0 <= idx < n:
            raise ValueError(f'isotope atom index {idx} is out of range for {n} atoms (0-{n-1})')
        sym = geometry.symbols[idx]
        if isinstance(mn,bool) or not isinstance(mn,numbers.Integral) or int(mn) not in elements[sym]['isotopes']:
            raise ValueError(f'{sym} has no isotope with mass number {mn!r} (atom {idx})')
        mass_numbers[idx] = int(mn)
    for msg in unabundant_isotopes(geometry.symbols, {i: mass_numbers[i] for i in (isotopes or {})}):
        warnings.warn(IsotopeWarning(msg), stacklevel=3)
    return [Atom(s,mn) for s,mn in zip(geometry.symbols,mass_numbers)]


def compute(xyzfile,rotor_atoms=None,isotopes=None,bohr=False,molname=None,rotor_axis_def='auto',frame=None,input_format=None):
    """
    Computes spectroscopic parameters from atomic coordinates with any
    number of internal rotors. Prints nothing, plots nothing and writes no files.

    Parameters are those of moments_calc with the same names.

    Returns
    -------
    Result
    """
    geometry = _read_input(xyzfile,bohr,frame,input_format)
    a = _isotope_atoms(geometry,isotopes)
    m = np.asarray([x.mass for x in a])
    name = geometry.name if molname is None else molname
    c = np.array(geometry.coords,dtype=np.float64)
    if geometry.units == 'bohr':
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

    rotors = ()
    coupling = None
    if rotor_atoms is not None:
        rotor_lists = _rotor_lists(rotor_atoms)
        axis_defs = _axis_definitions_per_rotor(rotor_axis_def,len(rotor_lists))
        _check_rotor_set(rotor_lists,len(pcoords))
        in_rotor = {i for r in rotor_lists for i in r}
        frame_idx = [x for x in range(len(pcoords)) if x not in in_rotor]
        if not frame_idx:
            raise ValueError('Every atom is in a rotor; the frame needs at least one atom.')
        conn = covalent_bonds(distance_matrix,vdw)
        m_parent = np.asarray([Atom(x.symbol).mass for x in a])
        built = [_rotor_result(n,rotor_lists,axis_defs[n],frame_idx,a,pcoords,m,m_parent,conn,pmoi,rc)
                 for n in range(len(rotor_lists))]
        rotors = tuple(x[0] for x in built)
        if len(rotors) > 1:
            tops = [(list(r.rotor_atoms),r.axis,r.axis_point) for r in rotors]
            K,S,F = torsion_coupling(pcoords,m,tops,[x[1] for x in built])
            Fx = xiam_model_coupling(rc,[r.axis for r in rotors],[r.F0 for r in rotors])
            coupling = TorsionCoupling(i_alpha=K,i_red=S,F=F,F_xiam_model=Fx)

    return Result(name=name,atoms=list(a),masses=m,coords=c,pas_coords=pcoords,
                  rotational_constants=rc,principal_moments=pmoi,principal_axes=pax,
                  abundance=abundance,rotors=rotors,
                  input_file=geometry.path,input_units=geometry.units,
                  input_format=geometry.format,input_frame=int(geometry.frame),
                  input_nframes=int(geometry.nframes),coupling=coupling)


def moments_calc(xyzfile,rotor_atoms=None,isotopes=None,quiet=False,noplots=False,plot3d=False,nooutfile=False,outfile=None,plotfile=None,bohr=False,molname=None,rotor_axis_def='auto',formats=('csv','json'),frame=None,input_format=None,plot_layout=None,plot_oblique=False,plot_formats=('png',),plot_preset='double',plot_labels='auto',plot_overlays=DEFAULT_OVERLAYS,plot_index_base=0,plot_dpi=300,plot_transparent=False,plot_shading='flat',command=None,one_based=False,distances=None,written=None,notes=(),run_warnings=()):
    """
    Computes spectroscopic parameters from atomic coordinates
    with any number of internal rotors.
    
    Prints a report, writes the parameters to csv and/or json files, and
    generates figures showing molecular geometry and rotor axes. The
    computation itself is compute(); this wraps it with the output steps.

    Parameters
    ----------
    xyzfile : string or Geometry
        File containing elements and xyz coordinates, or a Geometry already
        read (see read_geometry); the outputs are then named from its path
    rotor_atoms : array-like (1D) or sequence of them
        Indices of rotor atoms: a flat sequence for one rotor, a sequence of
        sequences for several (rotor n is XIAM top n). The rotors must be
        disjoint, and the frame is every atom in no rotor.
    isotopes : dict
        Dictionary containing nonstandard isotope mass numbers.
        Keys are atom indices, values are desired mass numbers.
    quiet : bool
        If true, text output is not printed.
    noplots : bool
        If true, no figures are generated
    plot3d : bool
        If true, tilt every panel (azimuth -15, elevation 20 degrees); the
        panels are then separate figures unless plot_layout says otherwise
    nooutfile : bool
        If true, no output data files are generated
    outfile : string
        If provided, the output csv file has this name; the json file is
        beside it (.csv replaced by .json, .json appended, or the name itself
        if it ends in .json).
        Default: {xyzfile without extension}-moments.csv
    formats : iterable of str
        Data files to write: any of 'csv', 'json' (default both)
    plotfile : string
        If provided, the output plot files will be named [plotfile]-planes.png,
        [plotfile]-ab.png etc, and [plotfile]-oblique.png
    plot_layout : str
        'row': ab, ac and bc panels in one figure; 'grid': third-angle
        arrangement with the oblique view in the fourth cell; 'separate': one
        figure per panel on a common scale. Default: 'row', or 'grid' for an
        elongated molecule whose row panels would be very flat
    plot_shading : str
        'flat' (default; element colors with outlines), 'layers' or 'highlight'
    plot_oblique : bool or (azim, elev)
        Also draw an oblique view: the automatic one for True, else the ab
        view turned by azim and elev (degrees)
    plot_formats : iterable of str
        Plot file formats: any of 'png', 'pdf', 'svg' (default png)
    plot_preset : str
        'single', 'double' (default) or 'screen': figure width and fonts
    plot_labels : str
        Atom labels: 'auto' (default; crowded labels dropped, every atom
        labeled in at least one panel), 'all', 'inside' or 'none'
    plot_overlays : str or iterable
        From principal, axis, rho, com, angles; default principal, axis, rho
    plot_index_base : int
        Number the atom labels from this base (1 for one-based labels)
    plot_dpi : int
        Resolution of PNG files
    plot_transparent : bool
        Transparent figure background
    command : string
        The command line shown in the header of the printed report; omitted
        from the header if None
    one_based : bool
        Show the input frame number counted from 1 in the header of the report
    distances : bool
        Print the interatomic distance matrix in the report. Default None:
        only for at most 15 atoms (the bond list is always printed)
    notes : sequence of str
        Lines printed under the input summary in the header of the report
    run_warnings : sequence of str
        Warnings of the run before this calculation (reading the input, the
        isotope threshold); they head the record's warnings, followed by the
        warnings compute issues here. The warnings are re-issued unchanged
    written : list
        Receives the paths of the files written, and the report then leaves
        listing them to the caller. Default None: the report ends with the
        list
    bohr : bool
        If true, coordinates in xyzfile are converted from Bohr to Angstrom.
        Only xyz input can be in Bohr; a Geometry carries its own units, and
        bohr=True with an angstrom Geometry is an error
    frame : int
        Frame to use from a file with several (0-based, negative counts from
        the end); default the last. Not valid with a Geometry
    input_format : string
        'xyz', ... or 'auto' (default, detected); not valid with a Geometry
    molname : string
        If provided, this is used as the molecule name instead of the second
        line of the input file (or the name of the input file if that line is
        blank)
    rotor_axis_def : string or sequence of strings
        Definition of the internal rotation axis (one string for every rotor,
        or one per rotor; see rotor_axis_definitions):
        'auto' (default): the axis rule of the rotor's supported type
            ('principal' for methyl, CF3, SiH3, t-Bu, SF5 and the other tops
            with a symmetry axis; 'com-frame' for NO2, OH, SH, SeH, TeH); a group
            of no type (phenyl, NH2, ethyl, acetyl) gets 'com-frame' with
            fewer than 4 atoms and 'bond' with 4 or more
        'com-frame': through the rotor center of mass and the frame
            atom nearest the first rotor atom
        'principal': the rotor's principal axis most nearly along the bond to
            the frame, through its center of mass (the symmetry axis of a
            methyl or SF5, the C2 axis of NO2 or phenyl; 3 or more rotor atoms)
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
        Table from to_table: index key, columns value, unit, description;
        the metadata is in df.attrs['metadata']
    list
        The Figure objects: one ('planes') for the default layout, three for
        separate panels, plus one for an oblique view. Empty if noplots is True
    list
        The ab, ac and bc Axes objects. Empty if noplots is True
    """
    
    unknown = set(formats)-{'csv','json'}
    if unknown:
        raise ValueError(f'unknown output formats {sorted(unknown)}; use csv and/or json')
    input_path = xyzfile.path if isinstance(xyzfile,Geometry) else xyzfile
    outfile_default = str(Path(input_path).with_suffix(''))+"-moments.csv" if outfile is None else outfile
    csv_path,json_file = output_paths(outfile_default,formats)
    #the warnings are re-issued after the recording block closes, for the caller's own handling
    caught = []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            result = compute(xyzfile,rotor_atoms=rotor_atoms,isotopes=isotopes,bohr=bohr,molname=molname,rotor_axis_def=rotor_axis_def,frame=frame,input_format=input_format)
    finally:
        for w in caught:
            warnings.warn_explicit(w.message,w.category,w.filename,w.lineno)
    record = to_record(result)
    record.warnings = [*run_warnings,*(str(w.message) for w in caught if issubclass(w.category,RECORDED_WARNINGS))]
    if not quiet:
        print_result(result,command,one_based,distances,notes)
    figs,axes = [],[]
    if not noplots:
        figs,axes = plot_result(result,plot3d,layout=plot_layout,oblique=plot_oblique,preset=plot_preset,
                                labels=plot_labels,index_base=plot_index_base,overlays=plot_overlays,shading=plot_shading)
    df = to_table(record)

    paths = []
    if not noplots:
        if plotfile is None:
            plotfile = str(Path(input_path).with_suffix(''))
        paths += save_figures(figs,plotfile,plot_formats,plot_dpi,plot_transparent)

    if not nooutfile:
        if csv_path:
            write_csv(record,csv_path)
            paths.append(csv_path)
        if json_file:
            to_json(record,json_file)
            paths.append(json_file)
    if written is not None:
        written.extend(paths)
    elif not quiet:
        print_files_written(paths)
    return df,figs,axes
