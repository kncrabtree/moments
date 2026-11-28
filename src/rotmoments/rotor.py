"""Internal-rotor axis definitions, exact kinetics and XIAM angles."""
import numpy as np
import numpy.linalg as la

from .inertia import calc_I, com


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
