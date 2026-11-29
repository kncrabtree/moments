"""Command-line interface (rotmoments / moments)."""
import argparse
import dataclasses
import json
import re
import shlex
import sys
import warnings
from pathlib import Path

from .fitinput import (BELGI_C1_FRAMES, BELGI_MIRROR_TOL, ERHAM_ISCD, ERHAM_PLANE_TOL, KINETICS, belgi_block, belgi_blocks,
                       erham_block, erham_blocks, xiam_block, xiam_blocks, xiam_representation)
from .detect import combined_command, find_rotors, format_rotor_search, search_to_json
from .geometry import INPUT_FORMATS, GeometryError, GeometryWarning, read_geometry
from .isotopologues import batch_isotopes
from .report import print_batch_table, print_files_written, print_header
from .results import compute, moments_calc
from .selection import SelectionError, atom_label, resolve_atoms, resolve_isotope_sets, resolve_isotopes, uses_labels
from .tidy import REPRESENTATIONS, batch_table, isotopologue_label, output_paths, to_json, write_csv
from .elements import Atom, IsotopeWarning
from .rotortypes import RotorSymmetryWarning
from .plot import FORMATS, split_plot_name
from .render import DEFAULT_OVERLAYS, LABEL_MODES, LAYOUTS, PRESETS, SHADINGS, parse_overlays


def close_figures(figs):
    if figs:
        from matplotlib import pyplot as plt
        for f in figs:
            plt.close(f)


def unique_isotopologues(atoms,isotopes,one_based=False):
    """The entries of a batch isotope list that differ from the parent (the
    input file's own isotopes) and from every earlier entry. Each skipped entry
    is named on stderr, with atom numbers in the base the user chose."""
    seen = {isotopologue_label(atoms): 'the parent'}
    keep = []
    base = int(bool(one_based))
    for iso in isotopes:
        subbed = list(atoms)
        for idx,mn in iso.items():
            subbed[idx] = Atom(atoms[idx].symbol,mn)
        label = isotopologue_label(subbed)
        spec = ','.join(f'{k+base}-{v}' for k,v in iso.items())
        if label in seen:
            print(f'warning: skipping {spec}: identical to {seen[label]}',file=sys.stderr)
        else:
            seen[label] = f'entry {spec}'
            keep.append(iso)
    return keep


def xiam_tops(text):
    """argparse type of --xiam-tops: 'i,j' as the pair (i, j)."""
    try:
        i,j = (int(x) for x in text.split(','))
    except ValueError:
        raise argparse.ArgumentTypeError(f'expected two rotor numbers i,j, not {text!r}')
    return (i,j)


def erham_tops(text):
    """argparse type of --erham-tops: 'i' or 'i,j' as a tuple of rotor numbers."""
    try:
        tops = tuple(int(x) for x in text.split(','))
    except ValueError:
        tops = ()
    if len(tops) not in (1,2):
        raise argparse.ArgumentTypeError(f'expected one or two rotor numbers i or i,j, not {text!r}')
    return tops


def erham_iscd(text):
    """argparse type of --erham-iscd: 'auto' or an ISCD value."""
    if text == 'auto':
        return text
    try:
        value = int(text)
    except ValueError:
        value = None
    if value not in ERHAM_ISCD:
        raise argparse.ArgumentTypeError(f'expected auto or one of {", ".join(map(str,ERHAM_ISCD))}, not {text!r}')
    return value


def rotor_folds(text):
    """argparse type of --rotor-folds: a comma list of integers >= 1, or 'all' (returned as None)."""
    if text.strip().lower() == 'all':
        return None
    try:
        folds = tuple(int(x) for x in text.split(','))
    except ValueError:
        folds = ()
    if not folds or any(f < 1 for f in folds):
        raise argparse.ArgumentTypeError(f'expected integers >= 1 separated by commas, or all, not {text!r}')
    return folds


def join_negative_view(argv):
    """argv with a space-separated '--oblique-view -30,25' joined into one '--oblique-view=-30,25'
    token: argparse would otherwise read the negative azimuth as an option."""
    out, i = [], 0
    while i < len(argv):
        if argv[i] == '--oblique-view' and i + 1 < len(argv) and re.match(r'-[\d.]', argv[i + 1]):
            out.append(f'{argv[i]}={argv[i + 1]}')
            i += 2
        else:
            out.append(argv[i])
            i += 1
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(prog='Moments Calculator',description='Computes rotational constants and optionally internal rotation constants from xyz coordinates.',epilog='For additional documentation, see https://github.com/kncrabtree/moments.\nAuthor: Kyle N. Crabtree, kncrabtree@ucdavis.edu')

    parser.add_argument('filename',help='Name of the input geometry file: xyz or JMOLplot, or the output of ORCA, CFOUR or Gaussian (log, fchk), or a Molden file; with --input-format cclib, the output of any program cclib parses')

    opt_group = parser.add_argument_group('Input/output options')
    opt_group.add_argument('-b','--bohr',dest='bohr',action='store_true',help='Atomic coordinates in the input file are in Bohr (xyz input only; other formats state their units)')
    opt_group.add_argument('--frame',dest='frame',type=int,help='Frame to use from an input file with several, counted from 0 (from 1 with --one-based); negative values count from the end (-1 = last). Default: the last frame')
    opt_group.add_argument('--input-format',dest='input_format',default='auto',choices=INPUT_FORMATS,help='Input file format. Default auto: from the file extension, else from the contents. cclib (never chosen automatically) reads the outputs of programs without a native reader and needs the optional cclib package')
    opt_group.add_argument('--one-based',dest='one_based',action='store_true',help='Atom numbers in -r, -i, -m, -e and -c (bare or in labels such as C5) and --frame count from 1 instead of 0. Output keys stay 0-based. --xiam-tops is unaffected: it holds rotor numbers')
    opt_group.add_argument('--distances',dest='distances',action='store_true',help='Print the full interatomic distance matrix in the report. Without it the matrix is printed only for molecules of at most 15 atoms; the bonded distances are always printed')
    opt_group.add_argument('-q','--quiet',dest='quiet',action='store_true',help='Do not print text; only write output files (see also --json)')
    opt_group.add_argument('-3d','--3d-plots',dest='plot3d',action='store_true',help='Tilt every plot panel (azimuth -15, elevation 20 degrees) instead of the exact plane views. The panels are written as separate files {base}-ab, -ac and -bc unless --plot-layout says otherwise')
    opt_group.add_argument('--json',dest='json',action='store_true',help='Print the result as one JSON document on stdout and nothing else: schema rotmoments-result/2 for one calculation (the same text as the -f json file), rotmoments-batch/2 for a batch, rotmoments-rotor-search/1 with --find-rotors. Implies -q. Warnings are also listed in the document, and requested --xiam, --belgi and --erham blocks are embedded under fit_blocks (batch: one block per isotopologue label). Writes no data files, plots or fit-block files unless an option names them: -o, -f or -bo for data files; -p, -3d, -bf or a plot option for plots; --xiam-out, --belgi-out or --erham-out PATH for fit blocks (- is not accepted with --json); -bf also writes its per-calculation fit-block files. -d and -s still win. Warnings and errors go to stderr; on an error stdout is empty and the exit status is 2')
    opt_group.add_argument('-s','--no-plots',dest='noplots',action='store_true',help='Do not generate atomic coordinate plots')
    opt_group.add_argument('-d','--no-csv',dest='nocsv',action='store_true',help='Do not write data files (csv, json)')
    opt_group.add_argument('-f','--format',dest='formats',default=None,help='Comma-separated data file formats to write: csv, json, or csv,json (default)')
    opt_group.add_argument('-n','--name',dest='molname',help='Molecule name (optional, if omitted it is read from line 2 of the input file or the input filename)')
    opt_group.add_argument('-r','--rotor',dest='rotor_atoms',type=str,action='append',help='Atoms of the rotor, as numbers, element labels, or inclusive ranges of either; atoms are indexed from 0 (--one-based: from 1). Example: -r 0,2,3,4 or -r C0,H2-H4 (a label such as H2 asserts that atom 2 is hydrogen; a label range asserts every atom in it). First atom must be the rotor atom closest to the rest of the molecular frame. Repeat the option for several rotors, e.g. -r 1,2,3,4 -r 5,6,7,8 (rotor n is the nth -r); the rotors must not share atoms, and the torsional coupling between them is reported.')
    opt_group.add_argument('-ra','--rotor-axis',dest='rotor_axis_def',action='append',default=None,choices=['auto','com-frame','principal','bond','centroid','normal'],help='Definition of the internal rotation axis. auto (default): the axis rule of the type of the rotor (principal for methyl, CF3, SiH3, t-Bu, SF5 and the other tops with a symmetry axis; com-frame for NO2, OH, SH, SeH, TeH); a group of no supported type (phenyl, NH2, ethyl, acetyl) gets com-frame with fewer than 4 atoms and bond with 4 or more. com-frame: through the rotor center of mass and the frame atom nearest the first rotor atom. principal: the principal axis of the rotor atoms through their center of mass that lies nearest the bond to the frame (the symmetry axis of a methyl or SF5, the C2 axis of NO2 or phenyl; 3 or more rotor atoms). bond: along the bond between the nearest frame atom and the first rotor atom. centroid: from the first rotor atom to the centroid of the other rotor atoms (BELGI MOMENTS). normal: normal to the plane of the other rotor atoms (e.g. the H3 plane), through their centroid. The axis line is always built with the masses of the most abundant isotopes, so it is the same for all isotopologues. The angles between the chosen axis and the other definitions are also reported. Give the option once to use one definition for every rotor, or once per rotor, in the order of the -r options (e.g. -ra principal -ra bond); any other count is an error. Default: auto.')
    opt_group.add_argument('--find-rotors',dest='find_rotors',action='store_true',help='List the internal-rotor candidates of the geometry and exit; nothing is computed or written. A candidate is the group on one side of an acyclic bond that matches a supported rotor type (methyl, trifluoromethyl, trichloromethyl, silyl, germyl, stannyl, trifluorosilyl, ammonio (NH3), boranyl (BH3), tert-butyl, SF5, NO2, OH, SH, SeH, TeH); the listing gives its type, -r option, nominal symmetry number n, the deviation of the group from that symmetry (dev/deg, with a warning from 10 degrees), the estimated periodicity V (est.) of its torsional potential, bond type, I_alpha, F and axis, one line for each would-be candidate that was rejected (an NH2 top, an acid C(=O)-X bond, a failed validation), and the -r options that put the tops together in one calculation. Groups of no type (CHO, vinyl, acetyl, ethyl, phenyl, NH2) are never listed; give them with -r. Allowed with -i, --frame, --input-format, -b, --one-based, -q (print only the combined -r options), --json, -n and --rotor-folds; not with -r, -ra, -o, -p, -s, -d, -f, the plot options, -bo, -bf, the batch modes or the fit-block options.')
    opt_group.add_argument('--rotor-folds',dest='rotor_folds',metavar='N[,M]|all',type=rotor_folds,default=(3,),help='With --find-rotors, the top symmetry numbers to list: a comma list (3 = CH3, CF3, CCl3, SiH3, GeH3, SnH3, SiF3, NH3, BH3, t-Bu; 4 = SF5; 2 = NO2; 1 = OH, SH, SeH, TeH) or all. The fold is the nominal symmetry number of the type of the top, not the periodicity of the torsional potential, which also depends on the frame (V (est.)). Default: 3.')
    opt_group.add_argument('-o','--outfile',dest='outfile',help='Name of the csv output file; the json file is written beside it (.csv replaced by .json, .json appended, or the name itself if it ends in .json). If not specified, will use {input_filebase}-moments.csv. A single - is not accepted: use --json to print on stdout')
    opt_group.add_argument('-p','--plotfile',dest='plotfile',help='Base filename for atomic coordinate plots. If not specified, will use {input_filebase}-planes.png, etc. A trailing .png, .pdf or .svg is stripped and sets the format (unless --plot-format is given)')
    plot_group = parser.add_argument_group('Plot options','Appearance of the plots (not allowed with -s).')
    plot_group.add_argument('--plot-format',dest='plot_format',metavar='LIST',help='Comma-separated plot file formats: png, pdf, svg. Default: png')
    plot_group.add_argument('--dpi',dest='dpi',type=int,help='Resolution of PNG plots. Default: 300')
    plot_group.add_argument('--transparent',dest='transparent',action='store_true',help='Transparent plot background')
    plot_group.add_argument('--plot-preset',dest='plot_preset',choices=list(PRESETS),help='Figure width and font sizes: single (3.37 in), double (7 in) or screen (11 in). Default: double')
    plot_group.add_argument('--plot-layout',dest='plot_layout',choices=list(LAYOUTS),help='row: the ab, ac and bc panels in one figure, written to {base}-planes; grid: third-angle arrangement with the oblique view in the fourth cell (not with -3d); separate: {base}-ab, {base}-ac and {base}-bc on one scale. Default: row, or grid for an elongated molecule whose row panels would be very flat')
    plot_group.add_argument('--plot-shading',dest='plot_shading',choices=list(SHADINGS),help='flat: element colors with outlines (default); layers or highlight: shaded balls and sticks lit from the upper left')
    plot_group.add_argument('--oblique',dest='oblique',action='store_true',default=None,help='Also write an oblique view to {base}-oblique, in the view with the least overlap')
    plot_group.add_argument('--oblique-view',dest='oblique_view',metavar='AZ,EL',help='Also write an oblique view to {base}-oblique, the ab view turned by AZ about the screen y axis, then by EL about the screen x axis (degrees). A negative azimuth may be written with a space or an equals sign: --oblique-view -30,25')
    plot_group.add_argument('--plot-labels',dest='plot_labels',choices=list(LABEL_MODES),help='Atom labels: auto (crowded labels dropped, every atom labeled in at least one panel; default), all, inside (on the ball) or none')
    plot_group.add_argument('--plot-overlays',dest='plot_overlays',metavar='LIST',help='Comma-separated overlays from principal, axis, rho, com (rotor center of mass) and angles (line angles in the legend), or none. Default: principal,axis,rho')
    opt_group.add_argument('-bo','--batch-outfile',dest='boutfile',help='Name of the csv output file for a batch calculation; the json file is written beside it. If not specified, will use {input_filebase}-all.csv. This argument has no effect if only a single isotopologue is calculated. A single - is not accepted: use --json to print on stdout')
    opt_group.add_argument('-bf','--batch-folder',dest='boutfolder',help='If provided, output files for each individual calculation in a batch will be generated and stored in the indidated folder. The folder will be created if it does not exist')

    xiam_group = parser.add_argument_group('XIAM parameter block','Write the XIAM block-3 parameter lines (BJ BK B- and, for a rotor, F0_1 delta_1 epsil_1).')
    xiam_group.add_argument('--xiam',dest='xiam',action='store_true',help='Write the XIAM parameter block to {input_filebase}-xiam.txt, or for a batch to the batch output name with -xiam.txt in place of .csv (default {input_filebase}-all-xiam.txt). With --batch-folder, each calculation also gets {base}N-xiam.txt. Nothing is written unless this option or --xiam-out is given')
    xiam_group.add_argument('--xiam-out',dest='xiam_out',metavar='PATH',help='Write the XIAM parameter block to PATH instead of the default path; "-" prints it to stdout (not with --json). Implies --xiam')
    xiam_group.add_argument('--xiam-rep',dest='xiam_rep',default='auto',choices=['auto',*REPRESENTATIONS],help='Axis representation of the XIAM block. auto (default): the right-handed representation whose z axis is nearest the rho vector (Ir for a rigid molecule); in a batch it is chosen from the parent and used for every isotopologue')
    xiam_group.add_argument('--xiam-kinetics',dest='xiam_kinetics',default='model',choices=KINETICS,help="model (default): write F0_1, delta_1 and epsil_1 and let XIAM derive F, rho, beta and gamma with its symmetric-top model. exact: write the exact F_1, rho_1, beta_1 and gamma_1 instead")
    xiam_group.add_argument('--xiam-tops',dest='xiam_tops',metavar='I,J',type=xiam_tops,help='For three or more rotors, the pair of rotors (rotor numbers, always counted from 1 whatever --one-based says, in the order given to -r) written as top 1 and top 2 of the XIAM block; the other rotors are frozen')

    belgi_group = parser.add_argument_group('BELGI parameter block','Write the BELGI &CSTE parameter lines (OA B C DAB RHORHO F, and DACI DBCI for BELGI-C1) in cm-1 for one rotor. Needs -r.')
    belgi_group.add_argument('--belgi',dest='belgi',action='store_true',help='Write the BELGI parameter block to {input_filebase}-belgi.txt, or for a batch to the batch output name with -belgi.txt in place of .csv (default {input_filebase}-all-belgi.txt). With --batch-folder, each calculation also gets {base}N-belgi.txt. Nothing is written unless this option or --belgi-out is given')
    belgi_group.add_argument('--belgi-out',dest='belgi_out',metavar='PATH',help='Write the BELGI parameter block to PATH instead of the default path; "-" prints it to stdout (not with --json). Implies --belgi')
    belgi_group.add_argument('--belgi-variant',dest='belgi_variant',default='auto',choices=['auto','cs','c1'],help=f'BELGI-Cs or BELGI-C1 block. auto (default): Cs when the isotopologue (with its own masses) has a mirror plane containing the top axis, every atom within {BELGI_MIRROR_TOL} A of the mirror image of a like atom; C1 otherwise. Decided separately for each isotopologue')
    belgi_group.add_argument('--belgi-rotor',dest='belgi_rotor',metavar='N',type=int,help='The rotor (rotor number, always counted from 1 whatever --one-based says, in the order given to -r) the block covers; the other rotors are frozen. Required with two or more -r')
    belgi_group.add_argument('--belgi-c1-frame',dest='belgi_c1_frame',default='reduced',choices=BELGI_C1_FRAMES,help='Frame of a C1 block. reduced (default): a along rho, rotated about a so that DBCI is zero; minimal: the RAM frame, writing DAB, DACI and DBCI')

    erham_group = parser.add_argument_group('ERHAM parameter lines','Write the ERHAM input lines RHO, BETA and ALPHA per top (one or two tops) and A B C in MHz. Needs -r. ERHAM decks have no comment syntax: delete the header lines that start with ! before pasting.')
    erham_group.add_argument('--erham',dest='erham',action='store_true',help='Write the ERHAM parameter lines to {input_filebase}-erham.txt, or for a batch to the batch output name with -erham.txt in place of .csv (default {input_filebase}-all-erham.txt). With --batch-folder, each calculation also gets {base}N-erham.txt. Nothing is written unless this option or --erham-out is given')
    erham_group.add_argument('--erham-out',dest='erham_out',metavar='PATH',help='Write the ERHAM parameter lines to PATH instead of the default path; "-" prints them to stdout (not with --json). Implies --erham')
    erham_group.add_argument('--erham-tops',dest='erham_tops',metavar='I[,J]',type=erham_tops,help='The rotor (I) or pair of rotors (I,J) written as top 1 and top 2 (rotor numbers, always counted from 1 whatever --one-based says, in the order given to -r); the other rotors are frozen. Required with three or more -r')
    erham_group.add_argument('--erham-iscd',dest='erham_iscd',metavar='ISCD',default='auto',type=erham_iscd,help=f'ISCD of input 2: auto (default) or one of {", ".join(map(str,ERHAM_ISCD))}. auto: for one top -1 when rho lies in the ab plane (within {ERHAM_PLANE_TOL} deg) and 1 otherwise; for two tops the symmetry-equivalent case (-2, 2, 3) when rho_2 is a principal-axis image of rho_1, else the non-equivalent -1 or 1. Decided separately for each isotopologue. +-4 is never chosen automatically')
    erham_group.add_argument('--erham-n',dest='erham_n',metavar='N',type=int,help='Periodicity N of the torsional potential written for every top. Default: 3 for a methyl-type top (first atom plus three atoms of one element); any other top needs this option')

    isogroup = parser.add_mutually_exclusive_group()
    isogroup.add_argument('-i','--isotopes',dest='isotopes',help='Use nonstandard isotopes. Specify as list of atoms-massnumber (example: -i 0-18,1-2,2-2,3-13 for ^18O,D,D,^13C, if those are the first 4 atoms in the file). Atoms may be labels or ranges, split from the mass number at the last dash: -i O0-18,H1-H2-2 or -i 1-2-2. Alternatively, add the mass number to the end of the respective line in the input file. Isotopes specified on the command line will supersede those specified in the input file. An atom may only appear once (if the same atom is indicated multiple times, only the last entry will be used).')
    isogroup.add_argument('-t','--threshold-subs',type=float,dest='thresholdsubs',help='Perform calculation for parent and every isotopologue whose natural abundance is above the indicated threshold. The threshold may be entered in either floating point or scientific notation. The parent is the most abundant isotope of every atom; isotopes stated in the input file are ignored, with a warning. Note that the fractional abundance calculation is for the whole molecule, not the individual nucleus. For instance, for a hydrocarbon, a threshold of 0.01 will include all single-13C substitutions, while for a Cl-containing molecule it would not include any 13-C substitutions owing to the abundances of the two primary Cl isotopes. This mode implies --no-csv and --no-plots; to override this behavior, provide the --batch-folder option, and the results from each calculation will be stored there. A single csv output file will be generated (see --batch-outfile).')
    isogroup.add_argument('-a','--auto-single-subs',dest='autosubs',help='Perform calculation for parent and all singly-subsituted isotopologues involving the listed elements (case insensitive). The substitution will be the second-most naturally abundant isotopologue. This mode implies --no-csv and --no-plots; to override this behavior, provide the --batch-folder option, and the results from each calculation will be stored there. A single csv output file will be generated (see --batch-outfile). For example, to generate all D and ^13C singly-substituted isotopologues, use -a H,C.')
    isogroup.add_argument('-m','--manual-single-subs',dest='manualsubs',help='Perform calculation for parent and the specified single isotope substitutions. The format is the same as for --isotopes, with the exception that the same atom may apper multiple times. This mode implies --no-csv and --no-plots; to override this behavior, provide the --batch-folder option, and the results from each calculation will be stored there. A single csv output file will be generated (see --batch-outfile). For example, assume atom 10 is S; to compute the parent (32S) as well as 33S and 34S, use -m 10-33,10-34.')
    isogroup.add_argument('-e','--explicit-subs',dest='explicitsubs',help='Perform calculation for parent and the specified substitutions. The format is similar to --isotopes, with each set of substitutions separated by semicolons. The list must be contained in quotes. This mode implies --no-csv and --no-plots; to override this behavior, provide the --batch-folder option, and the results from each calculation will be stored there. A single csv output file will be generated (see --batch-outfile). For example, assume atoms 1 and 3 are C and atom 2 is O. Passing -e "1-13;3-13;1-13,3-13;2-18;1-13,2-18" would perform the following sets of calculations: 12-16-12, 13-16-12, 13-16-13, 12-16-13, 12-18-12, and 13-18-12.')
    isogroup.add_argument('-c','--combo-subs',dest='combosubs',help='Perform calculation for parent and every combination of the indicated substitutions. The format is the same as for --isotopes, with the exception that the same atom may apper multiple times. This mode implies --no-csv and --no-plots; to override this behavior, provide the --batch-folder option, and the results from each calculation will be stored there. A single csv output file will be generated (see --batch-outfile). For example, assume atom 0 is C, atom 1 is D, and atom 2 is S. Passing -c 0-13,1-2,2-33,2-34 will perform the calculations 12-1-32 (parent), 13-1-32, 12-2-32, 12-1-33, 12-1-34, 13-2-32, 13-1-33, 13-1-34, 12-2-33, 12-2-34, 13-2-33, and 13-2-34.')


    raw_args = sys.argv[1:] if argv is None else list(argv)
    command = shlex.join([Path(sys.argv[0]).name if argv is None else 'moments', *raw_args])
    args = parser.parse_args(join_negative_view(raw_args))

    finding = args.find_rotors
    if not finding and any(tok.startswith('--rotor-folds') for tok in raw_args):
        parser.error('--rotor-folds needs --find-rotors')
    if finding:
        #the search computes nothing for the molecule, so every option that asks for a calculation or file is refused
        refused = [name for name,given in (('-r',args.rotor_atoms),('-ra',args.rotor_axis_def),('-o',args.outfile),
                                           ('-p',args.plotfile),('-bo',args.boutfile),('-bf',args.boutfolder),
                                           ('-a',args.autosubs),('-m',args.manualsubs),('-e',args.explicitsubs),
                                           ('-c',args.combosubs),('-t',args.thresholdsubs)) if given is not None]
        refused += sorted({tok.split('=')[0] for tok in raw_args if tok.startswith(('--xiam','--belgi','--erham'))})
        refused += [name for name,given in (('-s',args.noplots),('-d',args.nocsv),('-3d',args.plot3d),
                                            ('--transparent',args.transparent)) if given]
        refused += sorted({tok.split('=')[0] for tok in raw_args if tok in ('-f','--format') or tok.startswith('--format=')})
        refused += ['--'+n.replace('_','-') for n in ('plot_format','dpi','plot_preset','plot_layout','plot_shading','oblique',
                                                      'oblique_view','plot_labels','plot_overlays') if getattr(args,n) is not None]
        if refused:
            parser.error(f'--find-rotors only lists candidates and cannot be combined with {", ".join(refused)}')

    for name,given in (('-o',args.outfile),('-bo',args.boutfile)):
        if given == '-':
            parser.error(f'{name} -: use --json to print the result on stdout')
    if args.json:
        for name,given in (('--xiam-out',args.xiam_out),('--belgi-out',args.belgi_out),('--erham-out',args.erham_out)):
            if given == '-':
                parser.error(f'--json prints the result on stdout; {name} - would print there too: give a file')
        args.quiet = True
    #with --json, a data output exists only when an option names one
    data_named = args.outfile is not None or args.boutfile is not None or args.formats is not None
    formats = tuple(x.strip() for x in (args.formats or 'csv,json').split(','))
    if not formats or set(formats) - {'csv','json'}:
        parser.error(f'--format must be csv, json or csv,json (got {args.formats!r})')
    for given in (args.outfile,args.boutfile):
        if given is not None:
            try:
                output_paths(given,formats)
            except ValueError as e:
                parser.error(str(e))

    if args.xiam_tops is not None:
        #reject before any calculation: the pair must be two different rotors from -r
        nr = 0 if args.rotor_atoms is None else len(args.rotor_atoms)
        if nr < 2 or args.xiam_tops[0] == args.xiam_tops[1] or not all(1 <= t <= nr for t in args.xiam_tops):
            parser.error(f'--xiam-tops must name two different rotors from 1 to {nr} (N = number of -r options)')

    want_belgi = args.belgi or args.belgi_out is not None
    if want_belgi:
        nr = 0 if args.rotor_atoms is None else len(args.rotor_atoms)
        if nr == 0:
            parser.error('--belgi needs a rotor: give -r')
        if args.belgi_rotor is None and nr > 1:
            parser.error(f'--belgi-rotor is required with two or more -r (N = {nr})')
        if args.belgi_rotor is not None and not 1 <= args.belgi_rotor <= nr:
            parser.error(f'--belgi-rotor must be a rotor from 1 to {nr} (N = number of -r options)')

    want_erham = args.erham or args.erham_out is not None
    if want_erham:
        nr = 0 if args.rotor_atoms is None else len(args.rotor_atoms)
        if nr == 0:
            parser.error('--erham needs a rotor: give -r')
        if args.erham_tops is not None and (len(set(args.erham_tops)) != len(args.erham_tops)
                                            or not all(1 <= t <= nr for t in args.erham_tops)):
            parser.error(f'--erham-tops must name different rotors from 1 to {nr} (N = number of -r options)')
        if args.erham_tops is None and nr > 2:
            parser.error(f'--erham-tops is required with more than two -r (N = {nr})')
        if args.erham_n is not None and args.erham_n < 1:
            parser.error('--erham-n must be a positive integer')

    #plot options are checked before any calculation
    plot_given = [n for n in ('plot_format','dpi','plot_preset','plot_layout','plot_shading','oblique','oblique_view',
                              'plot_labels','plot_overlays') if getattr(args,n) is not None]
    if args.transparent:
        plot_given.append('transparent')
    if args.plot3d and args.plot_layout == 'grid':
        parser.error('--plot-layout grid needs exact plane views and cannot be combined with -3d')
    if args.noplots and plot_given:
        parser.error('plot options are not allowed with -s: '+', '.join('--'+n.replace('_','-') for n in plot_given))
    plots_named = args.plotfile is not None or args.plot3d or bool(plot_given)
    plotfile,ext_format = split_plot_name(args.plotfile) if args.plotfile else (None,None)
    if args.plot_format is not None:
        plot_formats = tuple(x.strip() for x in args.plot_format.split(','))
        bad = [x for x in plot_formats if x not in FORMATS]
        if bad:
            parser.error(f'--plot-format: unknown format {bad[0]!r}; choose from {", ".join(FORMATS)}')
        if ext_format is not None and ext_format not in plot_formats:
            parser.error(f'-p {args.plotfile} names the {ext_format} format but --plot-format asks for '
                         f'{",".join(plot_formats)}')
    else:
        plot_formats = (ext_format or 'png',)
    oblique = bool(args.oblique)
    if args.oblique_view is not None:
        try:
            oblique = tuple(float(x) for x in args.oblique_view.split(','))
            if len(oblique) != 2:
                raise ValueError
        except ValueError:
            parser.error(f'--oblique-view: expected AZ,EL in degrees, not {args.oblique_view!r}')
    if args.dpi is not None and args.dpi < 1:
        parser.error('--dpi must be a positive integer')
    try:
        plot_overlays = parse_overlays(args.plot_overlays) if args.plot_overlays is not None else DEFAULT_OVERLAYS
    except ValueError as e:
        parser.error(f'--plot-overlays: {e}')
    plot_kw = dict(plot3d=args.plot3d,plotfile=plotfile,plot_layout=args.plot_layout,plot_oblique=oblique,
                   plot_formats=plot_formats,plot_preset=args.plot_preset or 'double',
                   plot_labels=args.plot_labels or 'auto',plot_overlays=plot_overlays,
                   plot_index_base=int(bool(args.one_based)),plot_dpi=args.dpi or 300,
                   plot_transparent=args.transparent,plot_shading=args.plot_shading or 'flat')

    frame = args.frame
    if args.one_based and frame is not None and frame >= 0:
        if frame == 0:
            parser.error('--frame 0 with --one-based: frames count from 1 (negative values count from the end)')
        frame -= 1

    #read the file once; every calculation of the run uses this frame
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always',GeometryWarning)
        try:
            geometry = read_geometry(args.filename,args.input_format,frame,
                                     units='bohr' if args.bohr else 'angstrom',
                                     one_based=args.one_based)
        except ValueError as e:
            parser.error(str(e))
    #the warnings of the run itself, recorded in every calculation's output
    run_warnings = []
    for w in caught:
        if issubclass(w.category,GeometryWarning):
            print(f'warning: {w.message}',file=sys.stderr)
            run_warnings.append(str(w.message))
        else:
            warnings.showwarning(w.message,w.category,w.filename,w.lineno)

    if finding:
        isotopes = None
        try:
            if args.isotopes is not None:
                isotopes = dict(resolve_isotopes(args.isotopes,geometry.symbols,args.one_based))
        except SelectionError as e:
            parser.error(f'-i: {e}')
        told = {}
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always',IsotopeWarning)
                search = find_rotors(geometry,args.rotor_folds,isotopes)
        except ValueError as e:
            parser.error(str(e))
        for w in caught:
            if issubclass(w.category,IsotopeWarning):
                if str(w.message) not in told:
                    told[str(w.message)] = None
                    print(f'warning: {w.message}',file=sys.stderr)
            else:
                warnings.showwarning(w.message,w.category,w.filename,w.lineno)
        if args.json:
            sys.stdout.write(search_to_json(search,geometry,args.molname,isotopes,args.one_based,[*run_warnings,*told]))
        elif args.quiet:
            cmd = combined_command(search,args.one_based)
            if cmd:
                print(cmd)
        else:
            print_header(geometry.path,geometry.format,geometry.frame,geometry.nframes,geometry.units,
                         args.molname or geometry.name,command=command,one_based=args.one_based)
            print(format_rotor_search(search,Path(geometry.path).name,args.one_based))
        return

    want_xiam = args.xiam or args.xiam_out is not None
    if want_xiam:
        #fail before any calculation output or file is written
        try:
            xiam_block(compute(geometry))
        except ValueError as e:
            parser.error(str(e))

    def emit_text(text,path):
        """Print the block (path '-') or write it to path and list the file as written."""
        if path == '-':
            print(text,end='')
        else:
            Path(path).write_text(text)
            written.append(path)

    fit_blocks = {}

    def fit_output(name,out,default,text,embedded=None):
        """Deliver a fit block. With --json it goes into the document (embedded, else text) and its
        file is written only for an explicit --NAME-out PATH; otherwise the file is the default path
        or PATH. Returns whether the files are written."""
        if args.json:
            fit_blocks[name] = text if embedded is None else embedded
        if args.json and out is None:
            return False
        emit_text(text,out or default)
        return True

    #resolve every atom selection against the geometry before any calculation
    symbols = geometry.symbols
    rotor_lists = None
    if args.rotor_atoms is not None:
        try:
            rotor_lists = [resolve_atoms(r,symbols,args.one_based) for r in args.rotor_atoms]
        except SelectionError as e:
            parser.error(f'-r: {e}')
    rotor_atoms = rotor_lists[0] if rotor_lists is not None and len(rotor_lists) == 1 else rotor_lists
    nrotors = 0 if args.rotor_atoms is None else len(args.rotor_atoms)
    axis_defs = args.rotor_axis_def
    if axis_defs is None:
        axis_defs = 'auto'
    elif len(axis_defs) == 1:
        axis_defs = axis_defs[0]
    elif len(axis_defs) != nrotors:
        parser.error(f'-ra was given {len(axis_defs)} times for {nrotors} rotor{"s" if nrotors != 1 else ""}: '
                     'give it once for all rotors, or once per rotor')

    batch_mode = args.autosubs is not None or args.manualsubs is not None or args.explicitsubs is not None or args.combosubs is not None or args.thresholdsubs is not None

    if batch_mode and args.boutfolder is None and not args.noplots:
        ignored = ['--'+n.replace('_','-') for n in plot_given]
        ignored += (['-3d'] if args.plot3d else []) + (['-p'] if args.plotfile else [])
        if ignored:
            print(f'warning: plot options have no effect in a batch run without --batch-folder: '
                  f'{", ".join(ignored)}',file=sys.stderr)

    isotopes = None
    if args.isotopes is not None:
        try:
            isotopes = dict(resolve_isotopes(args.isotopes,symbols,args.one_based))
        except SelectionError as e:
            parser.error(f'-i: {e}')
    if args.thresholdsubs is not None:
        #-t is defined against the natural-abundance parent: the isotopes in the input file are dropped
        stated = [f'{a.symbol}{i}-{a.mass_number}' for i,a in enumerate(geometry.atoms())
                  if a.special_isotope and a.mass_number != a.element_dict['default']]
        if stated:
            msg = (f'-t uses the most abundant isotope of every atom as the parent; ignoring the '
                   f'isotopes in the input file ({", ".join(stated)})')
            print(f'warning: {msg}',file=sys.stderr)
            run_warnings.append(msg)
        geometry = dataclasses.replace(geometry,mass_numbers=(None,)*geometry.natoms)
    atoms = geometry.atoms()
    batch_list = []
    if batch_mode:
        try:
            batch_list = batch_isotopes(atoms,
                                        autosubs=args.autosubs,
                                        manualsubs=args.manualsubs,
                                        explicitsubs=args.explicitsubs,
                                        combosubs=args.combosubs,
                                        thresholdsubs=args.thresholdsubs,
                                        one_based=args.one_based)
        except ValueError as e:
            parser.error(str(e))

    if want_erham:
        #fail before any calculation output or file is written. A forced ISCD is checked for every
        #isotopologue: a substitution can break the symmetry that an equivalent-top ISCD needs.
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',IsotopeWarning)
                for iso in ([None,*batch_list] if batch_mode else [isotopes]):
                    erham_block(compute(geometry,rotor_atoms=rotor_atoms,rotor_axis_def=axis_defs,isotopes=iso),
                                args.erham_tops,args.erham_iscd,args.erham_n)
        except ValueError as e:
            parser.error(str(e))

    told = set()
    written = []

    def calculate(**kw):
        """moments_calc on the run's geometry. A ValueError (rotor validation)
        exits through parser.error; with --one-based it says that its atom
        labels are 0-based. Each IsotopeWarning and RotorSymmetryWarning is
        printed once per run."""
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always',IsotopeWarning)
                warnings.simplefilter('always',RotorSymmetryWarning)
                try:
                    return moments_calc(geometry,run_warnings=run_warnings,**kw)
                finally:
                    for w in caught:
                        if issubclass(w.category,(IsotopeWarning,RotorSymmetryWarning)):
                            if str(w.message) not in told:
                                told.add(str(w.message))
                                print(f'warning: {w.message}',file=sys.stderr)
                        else:
                            warnings.showwarning(w.message,w.category,w.filename,w.lineno)
        except ValueError as e:
            parser.error(f'{e} (atom labels are 0-based)' if args.one_based else str(e))

    #name the resolved 0-based atoms when labels or one-based numbers were typed
    notes = []
    typed = [*(args.rotor_atoms or []),*(s for s in (args.isotopes,args.manualsubs,args.explicitsubs,args.combosubs) if s)]
    if not args.quiet and (args.one_based or any(uses_labels(t) for t in typed)):
        parts = [f'rotor {n+1} = {",".join(atom_label(symbols,i) for i in r)}' for n,r in enumerate(rotor_lists or [])]
        if isotopes:
            parts.append('isotopes '+','.join(f'{atom_label(symbols,i)}-{mn}' for i,mn in isotopes.items()))
        if args.manualsubs or args.combosubs or args.explicitsubs:
            parts.append('substitutions '+'; '.join(','.join(f'{atom_label(symbols,i)}-{mn}' for i,mn in d.items()) for d in batch_list))
        if parts:
            notes.append(f'Atoms (0-based, as in the output keys): {"; ".join(parts)}')

    if not batch_mode:
        df,figs,_ = calculate(
                     rotor_atoms=rotor_atoms,
                     rotor_axis_def=axis_defs,
                     isotopes=isotopes,
                     outfile=args.outfile,
                     nooutfile=args.nocsv or (args.json and not data_named),
                     formats=formats,
                     quiet=args.quiet,
                     noplots=args.noplots or (args.json and not plots_named),
                     molname=args.molname,
                     command=command,
                     one_based=args.one_based,
                     distances=args.distances or None,
                     notes=notes,
                     written=written,
                     **plot_kw)
        close_figures(figs)

        stem = str(Path(args.filename).with_suffix(''))
        if want_xiam:
            fit_output('xiam',args.xiam_out,stem+'-xiam.txt',xiam_block(df,args.xiam_rep,args.xiam_kinetics,args.xiam_tops))

        if want_belgi:
            fit_output('belgi',args.belgi_out,stem+'-belgi.txt',
                       belgi_block(df,args.belgi_variant,args.belgi_rotor,args.belgi_c1_frame))

        if want_erham:
            fit_output('erham',args.erham_out,stem+'-erham.txt',erham_block(df,args.erham_tops,args.erham_iscd,args.erham_n))
        document = df

    else:
        #generate a list of isotopes, perform calculation for each; collecting output.
        isotopes = unique_isotopologues(atoms,batch_list,args.one_based)

        #file names follow the input path, not the molecule name
        basename = Path(args.filename).stem

        if args.boutfile is None:
            boutfile = str(Path(args.filename).with_suffix(''))+'-all.csv'
        else:
            boutfile = args.boutfile

        nocsv = args.nocsv
        noplots = args.noplots
        #with --json the batch files, unlike the per-calculation files of -bf, need an option that names them
        no_batch_files = args.nocsv or (args.json and not data_named)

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
            if plotfile:
                pfbase = str(p / plotfile)
            else:
                pfbase = str(p / basename)

        # numbered per-calculation names: {base}1.csv, {base}1-ab.png, ...
        ofname = Path(args.outfile).stem if args.outfile else basename
        pfname = Path(plotfile).stem if plotfile else basename
        of = str(p / f'{ofname}1.csv') if ofbase else None
        pf = str(p / f'{pfname}1') if pfbase else None

        df,figs,_ = calculate(
                     rotor_atoms=rotor_atoms,
                     rotor_axis_def=axis_defs,
                     isotopes=None,
                     outfile=of,
                     quiet=True,
                     noplots=noplots,
                     nooutfile = nocsv,
                     formats=formats,
                     molname=args.molname,
                     written=written,
                     **{**plot_kw,'plotfile':pf})
        out_dfs = [df]
        close_figures(figs)
        for n,i in enumerate(isotopes):
            of = str(p / f'{ofname}{n+2}.csv') if ofbase else None
            pf = str(p / f'{pfname}{n+2}') if pfbase else None
            df,figs,_ = calculate(
                     rotor_atoms=rotor_atoms,
                     rotor_axis_def=axis_defs,
                     isotopes=i,
                     outfile=of,
                     quiet=True,
                     noplots=noplots,
                     nooutfile = nocsv,
                     formats=formats,
                     molname=args.molname,
                     written=written,
                     **{**plot_kw,'plotfile':pf})
            out_dfs.append(df)
            close_figures(figs)

        table = batch_table(out_dfs)

        if not no_batch_files:
            csv_path,json_file = output_paths(boutfile,formats)
            if csv_path:
                write_csv(out_dfs,csv_path)
                written.append(csv_path)
            if json_file:
                to_json(out_dfs,json_file)
                written.append(json_file)

        if not args.quiet:
            print_header(geometry.path,geometry.format,geometry.frame,geometry.nframes,geometry.units,
                         args.molname or geometry.name,isotopologues=len(out_dfs),command=command,
                         one_based=args.one_based,notes=notes)
            print_batch_table(table)

        #a batch document embeds one block per isotopologue label, each the text of that calculation's own
        #-bf file: the joined file text of a batch cannot be split by a program. -bf names its per-calculation
        #files, so they are written with --json too, like the -bf data files and plots
        labels = [d.attrs['metadata']['isotopologue'] for d in out_dfs]
        bstem = str(Path(boutfile).with_suffix(''))
        if want_xiam:
            rep = xiam_representation(out_dfs[0],args.xiam_kinetics,args.xiam_tops) if args.xiam_rep == 'auto' else args.xiam_rep
            each = [xiam_block(d,rep,args.xiam_kinetics,args.xiam_tops) for d in out_dfs]
            fit_output('xiam',args.xiam_out,bstem+'-xiam.txt',
                       xiam_blocks(out_dfs,args.xiam_rep,args.xiam_kinetics,args.xiam_tops),dict(zip(labels,each)))
            if ofbase:
                for n,text in enumerate(each):
                    emit_text(text,str(p / f'{ofname}{n+1}-xiam.txt'))

        if want_belgi:
            each = [belgi_block(d,args.belgi_variant,args.belgi_rotor,args.belgi_c1_frame) for d in out_dfs]
            fit_output('belgi',args.belgi_out,bstem+'-belgi.txt',
                       belgi_blocks(out_dfs,args.belgi_variant,args.belgi_rotor,args.belgi_c1_frame),dict(zip(labels,each)))
            if ofbase:
                for n,text in enumerate(each):
                    emit_text(text,str(p / f'{ofname}{n+1}-belgi.txt'))

        if want_erham:
            each = [erham_block(d,args.erham_tops,args.erham_iscd,args.erham_n) for d in out_dfs]
            fit_output('erham',args.erham_out,bstem+'-erham.txt',
                       erham_blocks(out_dfs,args.erham_tops,args.erham_iscd,args.erham_n),dict(zip(labels,each)))
            if ofbase:
                for n,text in enumerate(each):
                    emit_text(text,str(p / f'{ofname}{n+1}-erham.txt'))
        document = out_dfs

    if args.json:
        #one document, printed only after every calculation has succeeded
        text = to_json(document)
        if fit_blocks:
            text = json.dumps({**json.loads(text),'fit_blocks':fit_blocks},indent=2,allow_nan=False)+'\n'
        sys.stdout.write(text)
    elif not args.quiet:
        print_files_written(written)


if __name__ == '__main__':
    main()
