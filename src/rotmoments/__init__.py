"""rotmoments: rotational constants and internal-rotation parameters from
molecular geometries."""
try:
    from ._version import __version__
except ImportError:  # running from a source tree without a build
    __version__ = '0+unknown'

from .detect import RotorCandidate, RotorSearch, find_rotors, rotor_spec, search_to_json
from .elements import Atom, IsotopeWarning, elements
from .fitinput import (BELGI_MIRROR_TOL, ERHAM_EQUIV_TOL, ERHAM_ISCD, ERHAM_PLANE_TOL, belgi_block, belgi_blocks,
                       belgi_variant, erham_block, erham_blocks, erham_symmetry, xiam_block, xiam_blocks,
                       xiam_representation)
from .geometry import Geometry, GeometryError, GeometryWarning, read_frames, read_geometry
from .inertia import abc, amu, amuMHz, bohr, calc_I, com, distance, hbar, vec_align
from .io import readjmol
from .results import Result, RotorResult, TorsionCoupling, XiamRepresentation, compute, moments_calc
from .rotortypes import RotorSymmetryWarning
from .rotor import rotor_axis_definitions, rotor_kinetics, torsion_coupling, xiam_angles
from .tidy import (PARAMS, ROTOR_PARAMS, Record, atoms_table, batch_table, from_json, read_csv, to_json,
                   to_record, to_table, upgrade_v1, write_csv)

__all__ = ['Atom', 'elements', 'abc', 'amu', 'amuMHz', 'bohr', 'calc_I', 'com',
           'distance', 'hbar', 'vec_align', 'readjmol', 'Geometry', 'GeometryError', 'GeometryWarning', 'IsotopeWarning',
           'RotorSymmetryWarning',
           'read_frames', 'read_geometry', 'moments_calc',
           'compute', 'Result', 'RotorResult', 'TorsionCoupling', 'XiamRepresentation',
           'PARAMS', 'ROTOR_PARAMS', 'Record', 'atoms_table', 'batch_table', 'from_json', 'read_csv', 'to_json',
           'to_record', 'to_table', 'upgrade_v1', 'write_csv',
           'xiam_block', 'xiam_blocks', 'xiam_representation',
           'belgi_block', 'belgi_blocks', 'belgi_variant', 'BELGI_MIRROR_TOL',
           'erham_block', 'erham_blocks', 'erham_symmetry', 'ERHAM_PLANE_TOL', 'ERHAM_EQUIV_TOL', 'ERHAM_ISCD',
           'RotorCandidate', 'RotorSearch', 'find_rotors', 'rotor_spec', 'search_to_json',
           'rotor_axis_definitions', 'rotor_kinetics', 'torsion_coupling', 'xiam_angles', '__version__']
