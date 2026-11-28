"""Internal-rotor axis definitions, exact kinetics and XIAM angles."""
import numpy as np
import numpy.linalg as la

from .inertia import amuMHz, calc_I, com


#smallest allowed eigenvalue of the normalized reduced torsional matrix; real
#rotors score 0.87-0.98
MIN_NORMALIZED_I_RED = 1e-3

#smallest allowed I_alpha (amu A^2); a top whose atoms all lie on the axis (C#N, C#CH) has
#round-off inertia, which the relative I_red test cannot catch. The smallest real top (the
#phenol hydroxyl) has 0.8
MIN_I_ALPHA = 1e-3

#a top whose atoms all lie within this distance (A) of the rotor axis is a linear group (C#N, C#CH)
#up to a bend that an optimization can leave; the smallest real top has an atom 0.5 A or more off
#the axis (the hydroxyl hydrogen)
MIN_AXIS_OFFSET = 0.15


class DependentTorsionsError(ValueError):
    """The torsions of several rotors are not independent (singular kinetic matrix)."""


def vec_angle(u,v):
    """Angle between vectors u and v (rad), accurate over the full range 0 to pi."""
    return np.arctan2(la.norm(np.cross(u,v)),np.dot(u,v))


def line_angle_a(u):
    """Angle in degrees, in [0, 90], between the line along u and the a axis."""
    return float(np.degrees(np.arccos(min(1.0,abs(u[0])/la.norm(u)))))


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
    'principal' : the principal axis of the rotor atoms, through their center
                  of mass (3+ atoms), most nearly parallel to the bond line
                  (frame_atom -> first rotor atom) for 4+ atoms and to
                  'com-frame' for 3. That is the symmetry axis of a symmetric
                  top (CH3, CF3, SF5) and the C2 axis of NO2 or a phenyl group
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
        ref = out['bond'][0] if len(rotor_atoms) >= 4 else out['com-frame'][0]
        d = evec[:,int(np.argmax(np.abs(evec.T @ ref)))]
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


def torsion_displacements(coords,masses,tops):
    """
    Displacement of every atom per unit torsion of each top, with the
    center-of-mass drift removed. tops is a list of (atoms, direction, point);
    returns an array (len(tops), natoms, 3). Built exactly as in rotor_kinetics.
    """
    u = np.zeros((len(tops),)+coords.shape)
    for t,(atoms,direction,point) in enumerate(tops):
        u[t][atoms] = np.cross(direction[None,:],coords[atoms]-point[None,:])
        u[t] -= (masses @ u[t])/np.sum(masses)
    return u


def torsion_coupling(coords,masses,tops,kinetics):
    """
    Kinetic coupling of N >= 2 rigid tops, each turning about its own
    frame-fixed line, with the molecular center of mass fixed.

    tops: list of (atoms, direction, point), the arguments of rotor_kinetics;
    kinetics: the matching rotor_kinetics tuples (I_alpha, L, rho, I_red).
    coords must be principal-axis coordinates about the center of mass.
    Returns (K, S, F) as N x N arrays:

      K_tt'  = sum_i m_i u_ti.u_t'i     (K_tt = I_alpha of top t)
      S      = K - L^T I^-1 L           (S_tt = I_red of top t, the others frozen)
      F      = hbar^2/2 S^-1            (MHz)

    For t != t', K_tt' = -P_t.P_t'/M with P_t the momentum of the top's center
    of mass per unit torsion, so it vanishes for axes through the top's center
    of mass. The torsion-rotation Hamiltonian is
    sum_tt' F_tt' (p_t - rho_t.J)(p_t' - rho_t'.J) with rho_t = I^-1 L_t. F_tt
    exceeds the one-top F of top t (the others frozen); F_12 is XIAM's F12,
    and BELGI-2tops' f12 is 2 F_12. The diagonals of K and S are taken from
    `kinetics` unchanged. DependentTorsionsError (a ValueError) if the smallest eigenvalue of
    D^-1/2 S D^-1/2, D = diag(K), is below 1e-3 (e.g. two tops on one line with
    no frame inertia about it, where only the relative torsion exists).
    """
    n = len(tops)
    u = torsion_displacements(coords,masses,tops)
    K = np.zeros((n,n))
    S = np.zeros((n,n))
    for t in range(n):
        K[t,t] = kinetics[t][0]
        S[t,t] = kinetics[t][3]
        for s in range(t+1,n):
            K[t,s] = K[s,t] = np.sum(masses*np.einsum('ij,ij->i',u[t],u[s]))
            S[t,s] = S[s,t] = K[t,s]-kinetics[t][1] @ kinetics[s][2]
    d = 1/np.sqrt(np.diag(K))
    lam_min = la.eigvalsh(S*np.outer(d,d))[0]
    if not lam_min >= MIN_NORMALIZED_I_RED:
        raise DependentTorsionsError('The torsional kinetic matrix of the rotors is singular: its smallest normalized '
                         f'eigenvalue is {lam_min:.3g} (below {MIN_NORMALIZED_I_RED:g}), so the torsions are not '
                         'independent, e.g. two rotors on one line with no frame inertia about it. Treat the '
                         'relative torsion as a single rotor.')
    F = amuMHz*la.inv(S)
    F = (F+F.T)/2
    return K,S,F


def xiam_model_coupling(rotational_constants,axes,F0):
    """
    F matrix (MHz) of XIAM's symmetric-top model for N tops.

    rotational_constants: (A,B,C) in MHz; axes: the (N, 3) rotor directions in
    the principal axis system; F0: the N values h/(8 pi^2 I_alpha) in MHz.
    XIAM inverts fmat_tt' = (delta_tt' F0_t - sum_g B_g lambda_tg lambda_t'g)/(F0_t F0_t'),
    which is the exact S/(hbar^2/2) when each top's L is I_alpha lambda and
    the displacement drift vanishes.
    """
    axes = np.asarray(axes)
    F0 = np.asarray(F0)
    fm = (np.diag(F0)-(axes*rotational_constants[None,:]) @ axes.T)/np.outer(F0,F0)
    F = la.inv(fm)
    return (F+F.T)/2
