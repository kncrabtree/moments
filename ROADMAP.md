# Roadmap

Planned improvements, collected 2026-11-27. Keep dependencies minimal: numpy, scipy, matplotlib and pandas, plus optional extras.

## Packaging

- Make the code a pip-installable package with a `moments` console entry point.
- Move the `elements` isotope table out of the source into a data file (JSON/CSV) shipped with the package.
- Add a `.gitignore` covering `__pycache__/`, build artifacts and generated example outputs as appropriate.
- Add a test suite. The current regression check is to diff against `git show HEAD:moments.py` on the same inputs.

## Rendering and figures

The current renderer draws flat vdW/6 circles with z-order depth tricks (2D) and `plot_surface` spheres and cylinders (3D, slow; matplotlib has no depth buffer).

- **One renderer for 2D and 3D, still matplotlib only:**
  - Rotate into any view, then project orthographically. The a/b/c projections and oblique "3D" views are all special cases.
  - Draw back to front (painter's algorithm), with atoms as shaded discs (gradient or highlight) and bonds as split-color segments that stop at the atom surfaces.
  - Fast, with true vector output (PDF/SVG).
- **Optional overlays:**
  - principal axes;
  - rotor axis (point and direction);
  - ρ vector;
  - rotor center of mass;
  - the angle between the rotor axis and a;
  - atom labels (index, element, isotope or none).
- **Publication presets:** single- and double-column widths, matched font sizes, a combined three-panel ab/ac/bc figure, transparent background, choice of output format.
- **Library API:** `plot_molecule(result, view=..., ax=...)` that draws into a user-supplied `Axes`.
- **Optional extra `moments[viz]`:** py3Dmol for interactive notebook views.
- **Optional exports:** POV-Ray scene files, or a file VMD can read, for ray-traced figures.

## Input parsing

- **Formats:**
  - standard and multi-frame xyz, with frame selection;
  - ORCA `.out`/`.xyz`/`.allxyz`;
  - Gaussian `.log` (last standard or input orientation) and `.fchk`;
  - CFOUR, Molden, `.mol`/`.sdf`.

  Detect Bohr vs Å from the format where possible. cclib could be an optional reader.
- **Atom identifiers:** atomic numbers instead of symbols, any capitalization, and isotope labels (`13C`, `C13`, `D`, `T`).
- **Atom selection:** an option for 1-based indices, and selection by label (e.g. `-r C5,H13-H15`).
- **Automatic rotor detection:** find CH₃, OH and SH groups.
- **TOML input file** (stdlib `tomllib`): geometry, rotors, isotopologues and output options, for reproducible batch runs.
- **Batch over geometries:** multiple geometries or conformers per run.

## Output

- **Separate computing from reporting:** a compute-only function returns a `Result` dataclass. Printing, plotting and file writing become separate functions with no side effects in the compute path.
- **Tidy tables:**
  - a unique `(param, unit)` key per row and numeric values only;
  - metadata (molecule, input file, version, atoms, rotor definition, isotopes) kept separately, for example in a JSON header;
  - batch tables joined on the key, not on row position (the current approach breaks when isotopologues produce different rows).
- **Formats:**
  - CSV;
  - JSON, which round-trips;
  - Markdown and LaTeX tables for supplementary information, with sensible significant figures per unit.
- **Fitting-program snippets:** XIAM input blocks, SPFIT/SPCAT `.par` stubs, and PGOPHER, BELGI and RAM36 starting values.
- **File handling:** an output directory option, consistent naming, no silent overwrites, and verbosity levels instead of only `-q`.

## Rotor axis study (in progress, branch `rotor-axis`)

- The `-ra/--rotor-axis {com-frame,principal,bond}` option is implemented.
- Decide on the default with the PI once the benchmark is done.
