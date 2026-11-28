"""rotmoments: rotational constants and internal-rotation parameters from
molecular geometries."""
try:
    from ._version import __version__
except ImportError:  # running from a source tree without a build
    __version__ = '0+unknown'

from .elements import Atom, elements
from .inertia import abc, amu, amuMHz, bohr, calc_I, com, distance, hbar, vec_align
from .io import readjmol
from .results import Result, RotorResult, XiamRepresentation, compute, moments_calc, to_dataframe
from .rotor import rotor_axis_definitions, rotor_kinetics, xiam_angles

__all__ = ['Atom', 'elements', 'abc', 'amu', 'amuMHz', 'bohr', 'calc_I', 'com',
           'distance', 'hbar', 'vec_align', 'readjmol', 'moments_calc',
           'compute', 'Result', 'RotorResult', 'XiamRepresentation', 'to_dataframe',
           'rotor_axis_definitions', 'rotor_kinetics', 'xiam_angles', '__version__']
