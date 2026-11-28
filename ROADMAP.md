# Roadmap

Open work, in the intended order. Keep dependencies minimal: numpy and pandas in the core, everything else in optional extras.

## Order of work

1. `Result` dataclass (see Output).
2. Tidy output (see Output).
3. Fitting-program input files and multiple rotors (see Output and Internal rotors).
4. Input parsing.
5. Rendering and figures.
6. Documentation.
7. Merge `packaging` into `main` and release.

## Release

- **Distribution:** `rotmoments` on PyPI, for both the distribution and the import name (`moments` and `pymoments` are taken). CLI `rotmoments`, with `moments` as an alias. `moments_calc()` and the root `moments.py` shim stay for compatibility.
- **Versions** continue the existing tag sequence (v4.x), so GitHub, the Zenodo concept DOI and citations of moments 4.x share one increasing line.
  - The first PyPI release is 5.0.0.
  - Pre-releases (5.0.0b1, …) start only once most of the work above has landed, since it changes the output substantially.
  - Tag 5.0.0 once the output format is stable; after that, an output-format change is a major version bump.
  - A release is a `v5.0.0b1`-style tag plus a GitHub release; hatch-vcs derives the version from the tag.
- **One-time setup:** register `.github/workflows/release.yml` as a trusted publisher on PyPI and create the `pypi` environment on GitHub.
- **Dependencies:** removing pandas from the core is a later goal; it serves only as a table structure and for CSV writing.

## Rendering and figures

`plot.py` draws flat vdW/6 circles with z-order depth tricks (2D) and `plot_surface` spheres and cylinders (3D, slow; matplotlib has no depth buffer).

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
- **Optional extra `rotmoments[viz]`:** py3Dmol for interactive notebook views.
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
  - batch tables joined on the key, not on row position (joining by position breaks when isotopologues produce different rows).
- **Formats:**
  - CSV;
  - JSON, which round-trips;
  - Markdown and LaTeX tables for supplementary information, with sensible significant figures per unit.
- **Fitting-program input files:** XIAM first, then BELGI `&CSTE`, then ERHAM; also SPFIT/SPCAT `.par` stubs and PGOPHER and RAM36 starting values. Program conventions follow Kisiel's PROSPE (http://info.ifpan.edu.pl/~kisiel/prospe.htm); validate BELGI output against PROSPE's `abc.for` and the BELGI `TAPE5` example.
- **File handling:** an output directory option, consistent naming, no silent overwrites, and verbosity levels instead of only `-q`.

## Internal rotors

- **Multiple rotors:** coupled kinetics for two or more tops (the I_α matrix, one ρ per top, the F matrix), and two-top input for XIAM, BELGI-2tops and ERHAM, whose relative signs follow the XIAM convention that λ points from the frame toward the rotor.
- **3-atom rotors** (two-fold tops such as NO₂, BF₂ or XH₂): benchmark F against a published case, e.g. the ortho-fluoronitrobenzenes (Larsen & Nielsen, J. Mol. Struct. 1071, 111 (2014), doi:10.1016/j.molstruc.2014.04.076) or ethylamine NH₂ (Tsuboi et al., J. Chem. Phys. 63, 5177 (1975), doi:10.1063/1.431300). For planar AB₂ tops every axis definition gives the C₂ axis, so these cases test F, not the axis choice.

## Documentation

- README: the `-ra` options and the `auto` rule, sign conventions (λ, ε/γ, RAM frame, principal axes), every output row, the rotor validation errors, installation and the `rotmoments` command, and the element-data sources.
- F vs F0 for two-fold tops, and the RAM b/c axis choice for D_ac/D_bc in C1 molecules.
