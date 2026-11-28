# Roadmap

Planned improvements, collected 2026-11-27. Keep dependencies minimal: numpy, scipy, matplotlib and pandas, plus optional extras.

## Packaging

Decisions made 2026-11-27:
- **Name:** `rotmoments`, for both the PyPI distribution and the import name. `moments` and `pymoments` are taken on PyPI; `moments` is a population-genetics package that is also imported as `moments`.
- **CLI:** `rotmoments`, with `moments` kept as an alias.
- **Dependencies:**
  - core: `numpy` and `pandas`;
  - `[plot]` extra: `matplotlib`;
  - `[viz]`, `[io]` and `[dev]` extras as needed;
  - drop scipy (three constants plus `Rotation`, both easy to replace with numpy);
  - removing pandas is a later goal: it is only used for data structures and CSV convenience.
- **Layout:** `src/rotmoments/` with modules `elements`, `io`, `inertia`, `rotor`, `isotopologues`, `results`, `report`, `plot` and `cli`.
  - Keep `moments_calc()` as a compatibility wrapper.
  - Keep a `moments.py` shim at the repo root so existing symlinks keep working.
- **Element data:** the isotope table came from another package, with Jmol colors merged in. Either depend on that package or maintain our own data file; whichever we choose, record where the data came from.
- **Order of work:**
  1. Settle the physics: the literature structure checks and the rotor-axis benchmark.
  2. Then freeze golden tests: example outputs plus property tests (invariance under rotation, translation and atom reordering; symmetric-top and linear limits; isotopologue round-trips).
  3. Then a mechanical split into the package, with output byte-identical to the goldens.
  4. Then `pyproject.toml` (version from git tags), CI (GitHub Actions) and trusted-publishing releases, with Zenodo DOIs from GitHub releases.
- **Python and versioning:** minimum Python 3.10; first release 0.9.0, with 1.0 once the output format is stable.
- Add a `.gitignore` covering `__pycache__/` and build artifacts.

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

- The `-ra/--rotor-axis {com-frame,principal,bond}` option is implemented and merged.
- Possible fourth definition: BELGI MOMENTS's axis from the methyl C to the centroid of the three H atoms.
- **Default decided 2026-11-27:** `principal` for rotors with 4 or more atoms (the `auto` option). Smaller rotors stay on `com-frame` until the frame-fixed-direction fix below.
- **Isotopologue dependence:** the `com-frame` axis direction moves with isotopic substitution in the rotor. For phenol-OD it gives F = 12.30 cm⁻¹; Larsen measured 12.02, and a direction fixed in the frame gives 12.03. The relaxed torsional motion is the same for OH and OD under the Born–Oppenheimer approximation, so the axis direction should not depend on rotor masses. `com-frame` may be getting the parent value right for the wrong reason. Options:
  - define the direction from the parent isotopologue, or from frame atoms only;
  - add an axis through the rotor center of mass with its direction taken from the frame.
- **C→H-centroid axis option** (used by BELGI MOMENTS and Pandey 1977): add it only if the benchmark shows it beats the other definitions in some class of rotors.
- **Multiple rotors:** not supported now. Consider it, since XIAM, BELGI-2tops and ERHAM inputs for two-top molecules need relative signs (now consistent with XIAM: λ points from the frame toward the rotor).
- **Documentation to add:** F vs F0 for 2-fold tops, and the RAM b/c axis choice for D_ac/D_bc in C1 molecules.
