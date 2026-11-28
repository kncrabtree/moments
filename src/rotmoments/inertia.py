"""Inertia tensors, principal axes and geometry helpers."""
import numpy as np
import numpy.linalg as la

# CODATA 2022 values (as in scipy.constants 1.17)
amu = 1.66053906892e-27                 # atomic mass constant (kg)
hbar = 6.62607015e-34/(2*np.pi)         # reduced Planck constant (J s)
bohr = 5.29177210544e-11                # Bohr radius (m)
amuMHz = hbar/4/np.pi/amu/1e-20*1e-6    # B (MHz) = amuMHz / I (amu A^2)


def calc_I(coords,masses):
    #work on a center-of-mass-shifted copy; the caller's array is untouched
    coords = coords - com(coords,masses)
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

