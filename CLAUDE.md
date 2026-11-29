# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`rotmoments` (repo `moments`) computes rotational constants from an xyz geometry (JMOL format), handles nonstandard isotopologues, and optionally computes internal-rotation parameters (PAM/RAM/XIAM/CAM) for **one** internal rotor. The code is the package in `src/rotmoments/`; `moments.py` at the repo root is a compatibility shim, so `moments.py file.xyz` and `from moments import moments_calc` keep working from a checkout (see `moments-example.ipynb`). Installed entry points are `rotmoments` and `moments`.

Dependencies: numpy and pandas, plus matplotlib for plots (the `[plot]` extra).

## Commands

```bash
moments.py examples/acetaldehyde/acetaldehyde.xyz -r 1,4,5,6      # single calc with a rotor (0-indexed atoms)
moments.py file.xyz -i 0-13,2-18                                    # nonstandard isotopes
moments.py file.xyz -a H,C,O -bf outdir                             # batch: all single subs, per-calc files in outdir
moments.py -h                                                       # full option list
./run_examples.sh                                                   # regenerate everything under examples/
```

**Tests:** `python -m pytest tests` (about 35 s). `tests/test_invariance.py`, `test_physics.py`, `test_isotopologues.py`, `test_result.py`, `test_schema.py`, `test_multirotor.py`, `test_fitinput*.py`, `test_geometry.py`, `test_orca.py`, `test_input_plumbing.py`, `test_selection.py`, `test_detection.py`, `test_cfour.py`, `test_molden.py` and `test_gaussian.py` hold the property and unit tests: invariance, limits, textbook rotor kinetics, batch modes, and the record, CSV and JSON round trips. `tests/test_golden.py` is the regression check:
- It runs the CLI on the cases in `tests/golden/cases.py`. EXAMPLES mirror `run_examples.sh` and compare against `examples/`; the LITERATURE cases live in `tests/golden/<dir>/`.
- Each CSV and its JSON sibling is compared with the committed files, read through `rotmoments.read_csv` and `from_json`.
- Values are compared by key (per isotopologue column for batches) at rtol 1e-10, with an absolute floor per canonical unit: deg 1e-8, MHz 1e-6, amu A^2 1e-9, dimensionless 1e-10.
- Key sets, units and metadata (except `version`) must be identical, and the CSV and JSON of one run must hold the same values. Printed text and PNGs are not compared.
- `pyproject.toml` turns a stray `GeometryWarning` into a test error; tests that expect one assert it.
- The program prints its own header and command, so `run_examples.sh` only redirects the output. Regenerate the goldens (`./run_examples.sh`, `python tests/golden/regen.py`) only for an intended change in the numbers, and review the diff.

`run_examples.sh` must run from the repo root, with a `moments` command on PATH that runs this working tree. The program prints its own header and command, so the script only redirects the output.

## Layout of `src/rotmoments/`

- `elements.py`: loads `data/elements.json` into the `elements` dict (mass, abundance, color, vdW radius per element) and defines `Atom`. The JSON comes from `tools/element-data/build.py`: AME2020 masses, NIST SRD 144 abundances, CRC vdW radii and Jmol colors. Sources and provenance are in `tools/element-data/README.md`. Don't hand-edit the JSON. `parse_atom_token` reads geometry atom identifiers: symbols in any case, atomic numbers, `D`, `T` and leading mass numbers (`13C`); a trailing number (`C13`) is rejected as ambiguous.
- `io.py`: `readjmol`, the original JMOL reader, kept as public API. Line 2 is the molecule name. Atoms named `X`/`x` (dummies) are dropped. An optional 5th column gives the mass number.
- `geometry.py`: the reader `compute` and the CLI use. `read_geometry(path, input_format=None, frame=None, units='angstrom')` and `read_frames` return `Geometry` (frozen: symbols, mass numbers with None for the most abundant isotope, read-only coords in file units, units, name, path, format, frame, nframes, dropped atoms, converged frame, `displaced`, `program`). Formats: xyz/allxyz, ORCA `.out`, CFOUR output, Molden, Gaussian `.log` and `.fchk`. `READERS` maps a format name to its frame reader; `detect_format` goes by extension (`.xyz`, `.allxyz`, `.molden`, `.fchk`, `.fch`), then by content in the first 300 lines (the ORCA, Gaussian and CFOUR banners, a `[Molden Format]` first line, an fchk `Number of atoms` line, an xyz count line); zero or several matches raise. `GeometryError` (a ValueError with path and line) and `GeometryWarning`.
  - xyz/allxyz: count-delimited frames with optional `>` separators; the default frame is the last (negative indices count from the end), with a warning when there are several. A truncated last frame of a multi-frame file is skipped with a warning. Every tracked xyz outside `tests/data/inputs/` parses bit-identically to `readjmol`. Column 5 must agree with an isotope label. `units='bohr'` is valid only here.
  - ORCA `.out`: one frame per `CARTESIAN COORDINATES (ANGSTROEM)` block, paired with the A.U. block after it, whose ZA = 0 rows (ghosts, which print as plain symbols in the Å block, and `XX` dummies) are dropped; `read_geometry` warns with the ORCA indices dropped from the returned frame. Isotopes in ORCA output are ignored. A truncated final block is skipped with a warning; a missing A.U. block or a count mismatch raises. The default frame warns if it differs from the stationary-point frame.
  - Default frame, for every multi-frame format: the last, with a warning for multi-frame xyz and for a multi-frame program output without a convergence marker. A CFOUR finite-difference output (displaced geometries listed, `Geometry.displaced`) without a marker defaults to frame 0, the reference, with a note. With a marker, a default that differs from the converged frame warns.
  - Ghosts and dummies are dropped in every program format, and in xyz (`GH`, `GX`, `Bq`), with a warning naming the dropped atoms in the program's numbering. Isotopes stated in program output (ORCA, the CFOUR mass table, Gaussian `IAtWgt=` joined across its chunks, fchk atomic weights) are ignored, with a warning giving the matching `-i` spec.
  - CFOUR output: one frame per `Z-matrix Atomic Coordinates (in bohr)` table (1.x and 2.x), skipping the table under `@SYMMETRY-I, Reference coordinates`. AtNr 0 is a dummy, 998 and 999 are ghosts. The converged frame is the last before `Optimization completed`; the name is the `Job Title :` line. A 1.x output that reads masses from ZMAT without printing them warns. A real atom given mass 0 (e.g. by `%isotopes`) is dropped like a ghost, with a warning; CFOUR omits it from MOLDEN's `[FR-COORD]`, and the Molden reader pairs the sections by interatomic distances (within 0.01 Å) to drop it from `[Atoms]` too. JMOLplot is plain xyz (Å); like MOLDEN it holds only the last geometry CFOUR set up.
  - Molden: `[Atoms]` (its own unit) is frame 0 and `[FR-COORD]` (bohr) frame 1, the default when present. With the default, the two are compared by pairwise interatomic distances: within 1e-5 Å they agree, up to 0.01 Å a warning gives the difference, above it `GeometryError` asks for `--frame`. Labels `x`/`xx` or Z = 0 are dummies; `bq`/`gh`/`gx` or Z ≥ 998 are ghosts (ORCA writes a ghost H as `Bq 2 1`); a label naming another element than Z raises, and `[GEOMETRIES]` raises. A CFOUR-layout MOLDEN (uppercase `[ATOMS] AU`, repeated `[Molden Format]`, no `[Title]`; `Geometry.program == 'CFOUR'`) without `[FR-COORD]` always warns: finite-difference jobs leave a displaced geometry there, so read the output or JMOLplot.
  - Gaussian `.log`: an Input or Z-Matrix orientation table starts a step and a following Standard table supplies its coordinates, with an atom-count check. Z = −1 (dummy) and 0 (Bq) are dropped, Z = −2 (translation vector) raises. The converged frame is the last step before `-- Stationary point found.`. `.fchk`: one bohr frame; a nonpositive Z raises.
  - cclib (optional extra `rotmoments[cclib]`; https://github.com/cclib/cclib, doi:10.1002/jcc.21026): `input_format='cclib'` reads programs without a native reader through `cclib.io.ccread`. Never auto-detected; native readers stay authoritative. Frames are `atomcoords` (Å), symbols from `atomnos` (≤ 0 dropped with the standard warning), `converged_frame` the last index of `optdone` read with `optdone_as_list=True`, `program` from `metadata['package']`; cclib's isotope masses are ignored. Importing rotmoments never imports cclib. The real-cclib tests in `tests/test_cclib.py` skip without it; CI installs `.[dev,cclib]`.
  - Units: Å for xyz, ORCA and Gaussian logs; bohr for CFOUR output, fchk and `[FR-COORD]`, converted with CODATA 2022. A truncated last table is skipped with a warning for ORCA, CFOUR and Gaussian.
  - `one_based=True` sets only the base of frame numbers in messages; `frame` and `Geometry.frame` stay 0-based.
  - Fixtures for the readers live in `tests/data/inputs/`, made by the allowlist trim script `tools/fixtures/trim.py`, which asserts no paths, hosts or user names remain. Never copy raw program output into the tree. `tests/data/inputs/README.md` attributes the cclib-derived Gaussian and Molden fixtures (BSD-3).
- `inertia.py`: CODATA 2022 constants (`amuMHz`, `bohr`), `calc_I`, `com`, `abc` (principal moments → rotational constants in MHz plus the axes), `vec_align`, `rx/ry/rz`.
- `rotor.py`: `xiam_angles` (XIAM δ, ε, β, γ), `rotor_axis_definitions` (candidate axis lines) and `rotor_kinetics` (exact I_α, L, ρ, I_red). For two or more tops: `torsion_displacements`, `torsion_coupling` (the K, S and F matrices) and `xiam_model_coupling` (XIAM's symmetric-top F matrix).
- `rotortypes.py`: the supported rotor types. A type is a bond-graph pattern (elements and connectivity only) with a nominal symmetry number σ and an axis rule; `PATTERNS` is the table and `match_rotor_type` must cover the group exactly. A type is included only where the literature shows that group undergoing internal rotation (DOIs in the module): methyl (incl. CH₂D, CHD₂, CD₃), CF₃, CCl₃, SiH₃, GeH₃, SnH₃, SiF₃, NH₃/BH₃ (N or B of degree 4), t-Bu, SF₅ (σ 4), all with `principal`; NO₂ (σ 2), OH, SH, SeH, TeH (σ 1), with `com-frame`. Aryl (phenyl, p-X, 2,6-/3,5-X₂, C₆F₅, 4-pyridyl; σ 2, `principal`) is axis-only: it sets the `auto` axis for an explicit `-r` ring but is never auto-detected. Never types: NH₂, CBr₃, CI₃, SiMe₃, BX₂, CHO, vinyl, acetyl, ethyl, CH₃O, CH₂X. `symmetry_diagnostic` reports the worst rotation-angle error of a matched group about its axis by 2π/σ; `compute` emits `RotorSymmetryWarning` at ≥ `SYMMETRY_WARN_ANGLE` = 10°. The diagnostic never changes a type or an axis.
- `symmetry.py`: `rotate`, `rotation_error`, `symmetry_number` (used for the frame's symmetry in V (est.)), `SYM_TOL`.
- `detect.py`: `find_rotors(geometry, folds=(3,), ...)` → `RotorSearch` of `RotorCandidate`s (plain Python types, JSON-serializable), `rotor_spec`, `combined_command`, `format_rotor_search`. Candidates are acyclic bonds whose top side matches a detectable type; the top is the side matching a σ ≥ 3 type, else the smaller-moment side, listed only if it matches. Folds filter by nominal σ. Each candidate carries type, σ and the diagnostic angle, V (est.) = lcm(σ, σ_frame) with σ_frame about the frame's principal axis nearest the top axis when that axis is within 5° of it and within 0.1 Å of the frame atom (else 1; an estimate, not a measurement), I_α, F0, F, the `auto` axis, equivalence (whole-molecule symmetry operations), nesting and same-torsion flags. Acid/thioacid C(=O)–X tops and NH₂ get an `excluded:` line, as does any would-be candidate that fails validation. The combined command takes leaf tops by attached-atom index and keeps each only if `compute` accepts the set. `search_to_json(search, geometry, molname, isotopes, one_based, warnings)` gives a `rotmoments-rotor-search/1` document. Its atom numbers and list positions are 0-based, while `spec` and `combined_command` use the base given in `metadata.spec_base`. `from_json` does not read it.
- `results.py`: `compute()` holds all the physics and returns a `Result`. `Result.rotors` is a tuple of `RotorResult` (each holding one `XiamRepresentation` per axis representation), empty without a rotor; `Result.rotor` returns `None` or the single rotor, and raises for two or more. It prints nothing, plots nothing, writes nothing and does not import matplotlib. `Result` stores values in internal units (MHz, amu Å², Å, rad). `moments_calc()` is the compatibility wrapper: compute, print, plot and write data files, returning `(table, figs, axes)` with `table = to_table(result)`.
  - `rotor_atoms` is a flat list (one rotor) or a list of lists, and `rotor_axis_def` is one string or one per rotor. Each rotor goes through the one-rotor path unchanged, with the frame = every atom in no rotor, so `rotor1.*` of a multi-rotor run is bit-identical to the one-rotor run of that rotor.
  - For two or more rotors, `Result.coupling` is a `TorsionCoupling`; it is None otherwise.
- `tidy.py`: the output data model.
  - `PARAMS` holds the molecule-level keys and `ROTOR_PARAMS` the per-rotor keys without their `rotorN.` prefix, each with its canonical unit and description. Atom and rotor keys are matched by pattern.
  - `Record` holds a metadata dict plus an ordered `{key: float}` in canonical units; `to_record(result)` builds it.
  - `to_table` gives a DataFrame: index `key`, columns `value`, `unit` and `description`, with the metadata in `attrs`. `atoms_table` gives the per-atom table.
  - Readers and writers: `to_json`/`from_json` and `write_csv`/`read_csv`, all exact round trips.
  - Metadata holds `input_format` (the reader's format name) and `input_frame` (the 0-based frame read). They are optional in schema 2: files without them read back without them. Files are schema `rotmoments-result/2` (single) or `rotmoments-batch/2` (batch). Schema-1 files (flat rotor keys) are read and upgraded by `upgrade_v1`, which only renames; `tests/data/schema1/` keeps schema-1 fixtures for that path, and they must never be regenerated.
  - `batch_table` outer-joins records on key.
  - `Record.warnings` (list of str, empty by default, part of equality) holds a calculation's warnings in emission order.
    - It is written only when non-empty: a top-level `warnings` list in JSON (inside each isotopologue document of a batch) and a `# warnings: <json list>` CSV header line (a batch CSV holds the union of its records' warnings).
    - `read_csv` and `from_json` read it back, and `to_table` carries it in `df.attrs['warnings']`. No schema bump.
    - `moments_calc` records `GeometryWarning`, `IsotopeWarning` and `RotorSymmetryWarning` (`RECORDED_WARNINGS`) and re-issues them. `compute` is unchanged.
  - **Principal axes.** Axes are forced right-handed and columns are ordered (a,b,c). The signs of +a and +b come from the first atom whose a (b) coordinate exceeds 1e-6 Å.
  - **Bonds.** Bonds for plotting come from a vdW-radius cutoff. The rotor connectivity check uses its own looser criterion.
  - **Rotor block.** It runs, in order:
    1. Validate the rotor: ordering and connectivity.
    2. Build the axis line from parent masses (`-ra`, default `auto`).
    3. Compute the exact kinetics.
    4. Compute the RAM constants: the rotational-constant tensor rotated so the ρ line lies along x, with ρ_a ≥ 0.
    5. Compute the XIAM/CAM quantities (BJ, BK, B−, δ, ε, β, γ) for all six Ir…IIIl representations, using the symmetric-top ρ.

- `render.py`: the numpy-only renderer core (importable without matplotlib). Views are rotation matrices (rows: screen x, screen y, toward the viewer; det +1, so no mirror images): ab from +c, ac from −b, bc from +a; `-3d` tilts each (azim −15°, elev 20°). `auto_view` picks the oblique view with least overlap from a fixed grid at least 20° from every principal axis (deterministic, atom-order independent; ties go to the direction farthest from all three axes). `Scene` holds balls (0.25 × vdW radius) and half-bonds sorted back to front (painter's order; each half-bond starts where the stick leaves its ball, so bonds stop at ball surfaces without 2D clipping). `hidden`/`line_runs` give analytic occlusion of overlay lines. One 3-D light `LIGHT3` (screen projection `LIGHT`) shades balls and sticks in the shaded styles; `stick_shine` places a stick's stripe from the light's component perpendicular to the 3-D stick axis. Labels: `atom_label` (`C0`, `D4`, superscripted mass for other non-default isotopes), `label_groups` (coincident atoms share a label), `place_labels` (vectorized, keeps labels inside the axes, `fixed` obstacles such as spoke labels), `select_labels` (`auto` drops crowded labels and forces a label for an atom unlabeled everywhere only up to `FORCE_LABEL_COST`). Layouts `row_layout`/`grid_layout`, `tick_bins`, `legend_layout`, `PRESETS` (`single` 3.37 in, `double` 7 in (default, 300 dpi), `screen` 11 in; label size floored at 6 pt; per-preset outline width `edge`).
- `plot.py`: matplotlib, imported lazily. `plot_molecule(result, view, ax=None, ...)` draws into any Axes; `plot_result(result, plot3d, layout, oblique, preset, labels, index_base, overlays, shading)` builds the figures; `save_figures(figs, plotfile, formats, dpi, transparent)` names files by figure label (`{base}-planes`, `-ab`/`-ac`/`-bc`, `-oblique`). Balls and sticks are one PatchCollection (vector output, no rasters).
  - Shading `flat` (default: balls a flat fill with an outline, edge = 0.45 × fill; sticks a body 0.2 darker than the element color, stroked on all four sides at 0.875 × the ball outline width (no stroke at the midpoint of a bond between atoms of one element; `Scene` takes the symbols for this), with a lighter stripe toward the lit side from `stick_shine`), `layers` or `highlight` (`SHADINGS`).
  - Layouts: `row` (default; each box only as tall as its content; becomes `grid` when the row is flatter than `ROW_MIN_ASPECT`), `grid` (ab over ac, bc beside, oblique view in the fourth cell; not with `plot3d`), `separate` (three figures at one shared scale, labels selected as in the row). Every panel has equal aspect. `moments_calc` returns one combined figure and `axes` = [ab, ac, bc].
  - Overlays (lines carry gids such as `rotor1.axis`, `rotor1.rho`, `principal.a`): principal axes (frame lines in plane views; labeled spokes drawn above the molecule, faint where hidden, in oblique and tilted views), rotor axis and ρ (one rotor: blue axis, red dashed ρ; several: color n of `ROTOR_COLORS`, axis solid, ρ dashed), optional rotor COM (isotopologue masses) and angles (the line angle arccos|λ·a| as "∠(axis, a)" in the legend, not XIAM's δ). Overlays are computed over a widened extent and clipped by the axes, so changing the limits keeps them whole. The legend wraps to fit the preset.
- `isotopologues.py`: the isotopologue lists for the batch modes `-a/-m/-e/-c/-t`; `-m/-e/-c` take atom lists already resolved by `selection.py`.
- `selection.py`: atom selection for `-r/-i/-m/-e/-c`. `resolve_atoms`, `resolve_isotopes` and `resolve_isotope_sets` turn specs (numbers, element labels such as `C5`, inclusive ranges `a-b` or `H13-H15`) into 0-based indices against the geometry's symbols, raising `SelectionError`. A label asserts the element of every atom it names; isotope items split at the last `-` (`H13-H15-2`). `--one-based` shifts numbers, labels and `--frame`.
- `fitinput.py`: parameter blocks for fitting programs, built from a record, so any `Result`, table or read-back CSV/JSON gives the same text.
  - `xiam_block`, `xiam_blocks` and `xiam_representation` write XIAM block-3 lines: `BJ`, `BK`, `B-` in GHz and, for a rotor, `F0_1`, `delta_1`, `epsil_1`. XIAM derives F, ρ, β and γ from these.
  - The `auto` representation puts z nearest ρ, because XIAM's predictions depend on the representation under its default `woods 33`.
  - Barrier, distortion and spin terms are never written.
  - A warning line appears when the rho model angle exceeds `SYMMETRIC_TOP_TOL`.
  - Two rotors give a pair block.
    - Model mode writes F0_n, delta_n and epsil_n for both tops and no F12, so XIAM derives it.
    - Exact mode writes F_n, rho_n, beta_n, gamma_n and F12 = `coupling.F.1.2`.
  - Three or more rotors raise unless `tops=(i, j)` selects a pair: 1-based rotor numbers, top order is the selection order, and the other rotors are frozen in the frame. That gives the same result as a calculation that lists only the pair.
  - The `auto` representation for a pair maximizes the smaller |ρ_z|/|ρ| of the two tops.
  - When top 1 lies on z, a header line says to add `adjf 16` to block 2. Without it, XIAM silently drops top 2's angles.
  - Top order sets the sign of F12 and the labels of the (1,1) and (1,−1) EE species.
  - CLI: `--xiam`, `--xiam-out PATH` (`-` = stdout), `--xiam-rep`, `--xiam-kinetics` and `--xiam-tops i,j`.
  - The optional XIAM integration tests run when `ROTMOMENTS_XIAM` names a XIAM binary.
  - `belgi_block(obj, variant='auto', rotor=None, c1_frame='reduced')`, `belgi_blocks` and `belgi_variant` write one-top BELGI `&CSTE` lines in cm⁻¹ (MHz/29979.2458, for a `CM-1` units line): `OA B C DAB RHORHO F`, plus `DACI DBCI` for BELGI-C1.
    - `DAC`, `DBC` and `RHO` are never written: in BELGI they name torsion-dependent operators, not the static tensor elements.
    - `F` is `rotorN.F` (exact kinetics) and `RHORHO` is |ρ|. The tensor is built from the record's `A B C` and `rotorN.rho_*`, in a frame with a along ρ. Barrier and distortion terms are never written.
    - `auto` decides from the structure, per isotopologue: Cs when the isotopologue (its own masses, from the record's `atom.*` keys) has a mirror plane containing the top axis. Every atom must lie within `BELGI_MIRROR_TOL` = 0.01 Å of the mirror image of an atom with the same symbol and mass (the atom-image mismatch), the pairing must be one-to-one and map the top onto itself, and the axis must lie in the plane. Candidate normals are the principal axes, then normals built from the top's atoms (like-atom pair differences and λ × r), refined by a best fit to the candidate's pairing. A magnitude test on the D's would not work: the dropped terms of a structurally Cs molecule are structure noise.
    - Cs blocks take c along the mirror normal orthogonalized against a (a principal axis unless the moments are degenerate), b = c × a. For a Cs molecule whose plane is ab, this is the RAM frame and `DAB = rotorN.D_ab`. A forced `cs` without a mirror plane uses the principal axis nearest perpendicular to ρ and adds a warning naming the dropped D_ac and D_bc. For a C2v frame, which plane is chosen follows the methyl's conformation in the input, so B and C can swap between conformer inputs.
    - Every block has a `! symmetry:` header line. A record without atom keys raises for `auto` and `cs`; a forced `c1` writes the block and says the symmetry was not tested.
    - C1 blocks use `c1_frame='reduced'` (the default: turned about a so that DBCI = 0, choosing the solution with B ≥ C) or `'minimal'` (the RAM frame, all three D's, of which a fit determines two). The tensor is fixed only up to a rotation about a, so both give the same levels.
    - The rho-model-angle warning appears as for XIAM, because BELGI assumes a C3v top.
    - Several rotors: `rotor=n` selects one top, the others frozen; without it, ValueError. BELGI-2tops is not written.
    - Header lines start with `! ` (Fortran 95 namelist comments). BELGI keeps the last value of a repeated name, so the block goes after any earlier values.
    - CLI: `--belgi`, `--belgi-out PATH` (`-` = stdout), `--belgi-variant`, `--belgi-rotor N`, `--belgi-c1-frame`. Files follow `--xiam`'s naming with `-belgi.txt`.
    - The optional integration tests run when `ROTMOMENTS_BELGI_CS` / `ROTMOMENTS_BELGI_C1` name BELGI-Cs / BELGI-C1 executables built from PROSPE's sources. Every energy BELGI prints must be an eigenvalue of an independent principal-axis Hamiltonian.
  - `erham_block(obj, tops=None, iscd='auto', periodicity=None)`, `erham_blocks` and `erham_symmetry` write ERHAM's input lines for one or two tops (Groner, doi:10.1063/1.474810): per top N, RHO, BETA, ALPHA from the exact ρ, and A, B, C in MHz. No ε (it needs the barrier) and no F (ERHAM derives it).
    - ERHAM's frame is z = a, x = b, y = c with ρ = RHO·(cos BETA, sin BETA cos ALPHA, sin BETA sin ALPHA). ALPHA lies in [−90°, 90°] and BETA carries the sign, because ISCD < 0 forces ALPHA = 0 and XIAM's angle form would flip ρ_b.
    - Fit flags: RHO and BETA always, ALPHA only when ISCD > 0.
    - Non-equivalent tops use NC = −1 with BETA2 = 180° − β₂, so ERHAM's species labels and F12 follow rotmoments' frame→rotor convention. NC = +1 with ISCD 1 or 0 is never written: ERHAM's Hamiltonian there disagrees with its manual.
    - `auto` writes one data line (ERHAM builds top 2) when ρ₂ is a validated principal-axis image of ρ₁ within 0.01° and 1e-4 relative |ρ|, with equal I_α and N: C2(b) → (2, −1), C2(a) → (2, +1), σ(bc) → (3, −1), σ(ac) → (3, +1), planar C2v → (−2, ∓1). Otherwise the non-equivalent block, which is always exact; a header note names a relation missed by less than 1°. ISCD ±4 only when forced, for the inversion image, with a warning (ERHAM's printed derived values for ±4 use another image). ISCD is resolved per isotopologue.
    - N = 3 for a methyl-type top (four atoms, the last three of one element); otherwise `periodicity` is required.
    - ERHAM decks have no comment syntax: the `! ` header lines are deleted before pasting. Trailing labels after the seven items of a top line are safe; nothing may follow the A B C line.
    - ERHAM's own printed I_α and F read ρ as a symmetric top on its own axis, so for other axis definitions they differ from rotmoments' exact values; the block is exact.
    - CLI: `--erham`, `--erham-out PATH` (`-` = stdout), `--erham-tops i[,j]`, `--erham-iscd`, `--erham-n`; files `-erham.txt`. Options are checked against every isotopologue before anything is written.
    - The optional integration tests run when `ROTMOMENTS_ERHAM` names an ERHAM binary built from PROSPE's source (recipe in the test docstring): derived parameters, and levels against an independent Hamiltonian for one top, two non-equivalent tops and the equivalent-top cases.
- `report.py`: `print_header`, `print_result`, `print_batch_table` and `print_files_written`. The printout exists so users can type parameters into fitting programs: every value appears in the units each program takes (XIAM angles in rad and B's in GHz, BELGI cm⁻¹, RAM36/ERHAM MHz) alongside convenience units; never drop a program's unit.
  - `print_header`: program and version, author, citation (the Zenodo badge URL), Python and numpy versions, the command as invoked, and an input summary (file, format, frame only for multi-frame files in the active base, units, molecule, isotopologue, abundance), plus notes such as the resolved-atom echo. A batch report prints it once.
  - `print_result`, in order: structure (atom labels `C0`, `13C1`, `D4`; input and principal-axis coordinates; the bond list; the distance matrix for ≤ 15 atoms or with `--distances`), rotational constants with I and P, Δ and κ; one section per rotor (axis definition and angles to the alternatives, λ and ∠(axis, a), kinetics I_α, I_red, r, F0, F, the ρ vector and the XIAM-model comparison, the RAM frame with its convention (R's columns are the RAM axes in principal-axis components: r_RAM = Rᵀ r_PAM, B_RAM = Rᵀ B_PAM R) and θ_RAM, the RAM constants, the XIAM tables in rad, deg, GHz and cm⁻¹ with the representation `--xiam auto` picks; BJ/BK/B- only in rotor 1's table when there are several); then "Torsional coupling" for two or more rotors; then the files written.
- `cli.py`: argparse `main()`.
  - `-r` and `-ra` are repeatable (`-r 1,2,3,4 -r 5,6,7,8 -ra principal -ra bond`). One `-ra` applies to every rotor; otherwise one per rotor; no `-ra` means `auto`.
  - Writes CSV and/or JSON according to `-f`; `-d` writes no data files. `--distances` prints the full distance matrix for any size. A batch run with `-o` or `-p` and no `-bf` writes only the batch files.
  - `-t` always refers to the natural-abundance parent: isotopes stated in the input file are ignored, with one warning.
  - Batch modes build the isotopologue list, derive the labels and skip (with a warning) any entry identical to the parent or to an earlier entry, all before computing. They then run `moments_calc` once per isotopologue and join the records with `batch_table` into `<input stem>-all.csv/.json`.
  - Per-calculation files are written only with `-bf`, numbered `{base}1.csv`, `{base}2.csv`, ….
  - Default output names come from the input path without its extension; `-n` sets only the molecule name.
  - The geometry is read once (`--frame`, `--input-format`; `-b` for xyz only) and the same `Geometry` goes to every call. `GeometryWarning`s print as `warning: ...`; reader and selection errors exit through `parser.error`. With `--one-based`, frame and atom numbers in messages are 1-based too. `IsotopeWarning` (raised by `compute` for a requested isotope with no natural abundance, not for isotopes stated in the file) prints once per run.
  - Plots: one `{base}-planes.png` by default (`-s` none). Options `--plot-format` (png/pdf/svg, comma list), `--dpi`, `--transparent`, `--plot-preset`, `--plot-layout row|grid|separate`, `--plot-shading`, `--oblique` (adds the automatic oblique view) and `--oblique-view AZ,EL` (a fixed one; negative values work with a space), `--plot-labels auto|all|inside|none`, `--plot-overlays`. A `-p` extension sets the format and conflicts with a different `--plot-format`; `-3d` writes tilted `-ab/-ac/-bc` panels and refuses the grid. Plot options with `-s` are an error; in a batch without `-bf` they warn that they have no effect. Batch `-bf` writes `{base}N-planes.png`.
  - `--find-rotors` lists candidate rotors (paste-ready `-r` specs in label style and the active base, plus a combined command) and exits; `--rotor-folds N[,M]|all` (default 3) filters by the top's nominal σ. It is an error with `-r`/`-ra`, fit-block, output-file and plot options, and batch modes; `-q` prints only the combined command.
  - Atom selections are resolved against the geometry before any calculation. With labels or `--one-based` (and no `-q`), one line first echoes the resolved 0-based atoms.
  - `--json` prints the `to_json` document (or `search_to_json` with `--find-rotors`) on stdout once every calculation has succeeded, and implies `-q`.
    - Files: data files, plots and fit-block files are written only when an option names them (`-o/-f/-bo`; `-p/-3d/-bf` or a plot option; `--*-out PATH`). `-bf` also writes its per-calculation fit-block files. `-d` and `-s` win. `-f` defaults to None in argparse, so an explicit `-f` can be detected, and resolves to `csv,json` after parsing.
    - Fit blocks: requested blocks are embedded under `fit_blocks` (for a batch, per isotopologue label, the text of that calculation's `-bf` file) and never enter data files.
    - Refused with it: `--*-out -`, `-o -` and `-bo -`.
  - `calculate` turns every `ValueError` into `parser.error` (exit 2). Run-level warnings (geometry, `-t`) go to `moments_calc(run_warnings=)`.

Packaging: `pyproject.toml` (hatchling + hatch-vcs; version from git tags). CI is `.github/workflows/tests.yml` (Python 3.10–3.13); `release.yml` publishes to PyPI by trusted publishing when a GitHub release is published.

## Conventions

- Atom indices are 0-based everywhere (CLI, isotope specs, rotor lists, output keys) unless `--one-based` is given, which shifts every atom number the user types (bare or in a label) and `--frame`; output keys stay 0-based. `--xiam-tops` holds rotor numbers and ignores `--one-based`. The first rotor atom must be the one bonded to the frame.
- One canonical unit per output key: MHz (rotational constants, F, F0, the XIAM B values), deg (all angles), amu Å² (`amu A^2`), amu, Å (`A`) or dimensionless. cm⁻¹ (MHz/29979.2458) and GHz appear only in the printed report.
- Keys: molecule-level `A`, `Paa`, `I_a`, `Delta`, `kappa` (Ray's κ; −1 for a linear molecule, NaN for a spherical top), `abundance`, `xiam.<rep>.{BJ,BK,B_minus}` (written only when there is a rotor), `atom.<Sym><i>.{mass,a,b,c}`. Per-rotor keys carry the prefix `rotorN.`, with N counted from 1 as XIAM numbers its tops: `rotorN.F0`, `rotorN.I_alpha`, `rotorN.I_red`, `rotorN.r` (I_red/I_α), `rotorN.axis_angle_a` (line angle to a), `rotorN.theta_ram` (angle between the RAM a axis and the principal a axis), `rotorN.lambda_a`, `rotorN.rho_a`, `rotorN.F`, `rotorN.F_xiam_model`, `rotorN.rho_model_angle`, `rotorN.A_ram`, `rotorN.D_ab`, and the families `rotorN.axis_angle.<def>` and `rotorN.xiam.<rep>.{delta,epsilon,beta,gamma}`. Coupling keys, only for two or more rotors (rotor numbers 1-based, i ≤ j): `coupling.F.i.j`, `coupling.F_xiam_model.i.j`, `coupling.I_red.i.j`, and `coupling.I_alpha.i.j` for i < j. Metadata `rotors` holds one dict per rotor (`atoms`, `frame_atom`, `axis_definition`, `axis_definition_requested`, `type`). Descriptions must not contain `#` or newlines.
- CSV files start with `# field: <json>` metadata lines, then `key,value,unit,description`. Read them with `rotmoments.read_csv`, or `pd.read_csv(path, comment='#', float_precision='round_trip')` for exact values. JSON is `{"schema", "metadata", "parameters": {key: {"value", "unit"}}}`, with non-finite values as the strings `"inf"`, `"-inf"` and `"nan"`.
- To add an output quantity: store it on `Result`/`RotorResult` in `compute`, register its key in `PARAMS`, emit it in `to_record`, and add it to `report.print_result`. CSV, JSON and batch tables pick it up from the record.

## Rotor axis definitions

`-ra/--rotor-axis` (`rotor_axis_def=` in `moments_calc`) selects the internal-rotation axis; `rotor_axis_definitions()` builds all candidates:
- `auto` (default): the matched rotor type's axis rule (see `rotortypes.py`); an unmatched group gets `com-frame` below 4 atoms and `bond` at 4 or more. The type is stored as metadata `rotors[i].type` (or `unmatched`) and printed as a `Rotor type:` line.
- `principal`: the rotor principal axis through its center of mass nearest the bond line (4 or more atoms; for a symmetric top this is its unique axis) or nearest the `com-frame` line (3 atoms). Needs 3 or more rotor atoms.
- `com-frame`: through the rotor center of mass and the frame atom nearest the first rotor atom.
- `bond`: from the nearest frame atom to the first rotor atom.
- `centroid`: from the first rotor atom to the centroid of the other rotor atoms (BELGI MOMENTS); `normal`: normal to the plane of the other rotor atoms, through their centroid.

**Physics of the rotor block:**
- **Axis line from parent masses:** the axis line is always built with the most-abundant-isotope masses. Under the Born–Oppenheimer approximation the torsional motion doesn't depend on isotopes, so all isotopologues share one line.
- **Exact kinetics:** `rotor_kinetics()` then computes I_α, ρ = I⁻¹L and F = ħ²/2(I_α − L·I⁻¹·L) exactly for rigid rotation about that line, using the isotopologue's masses.
- **XIAM block:** keeps XIAM's symmetric-top model (ρ ∥ λ_g I_α/I_g). The deviation is reported as `rho model angle` and `F (XIAM model)`.
- **Validation** (ValueError, any number of rotors):
  - each rotor has at least 2 atoms;
  - the rotor atoms form one bonded group;
  - exactly one covalent bond leaves each rotor, from its first atom to a frame atom (distance < 0.6 × sum of vdW radii);
  - rotors don't overlap;
  - indices are valid and unique;
  - the group is not linear: some rotor atom lies at least `MIN_AXIS_OFFSET` = 0.15 Å from the axis, and I_α ≥ `MIN_I_ALPHA` = 1e-3 amu Å²;
  - the torsional kinetics is not degenerate: the smallest eigenvalue of D^-1/2 S D^-1/2 (D = diag(I_α); for one rotor r = I_red/I_α) must be at least `MIN_NORMALIZED_I_RED` = 1e-3. Real rotors score 0.69–0.996.
- **Several tops:** each top turns about its own frame-fixed line, with the molecular center of mass fixed.
  - K_tt' = Σ m u_t·u_t': K_tt = I_α,t, and K_tt' = −P_t·P_t'/M, which is zero for axes through the top's center of mass.
  - S = K − Lᵀ I⁻¹ L, and F = amuMHz·S⁻¹.
  - `rotorN.F` is the F with the other tops frozen (S_tt); the coupled values are `coupling.F.i.j`.
  - `coupling.F.1.2` is XIAM's F12; BELGI-2tops' f12 is 2·F(1,2).
  - With `principal` axes and parent masses, `coupling.F` equals XIAM's model `coupling.F_xiam_model` to round-off.

The chosen definition, and its angles to the other definitions, are always written to the printed output and the CSV.

Sign conventions:
- **Rotor axis (λ):** points from the frame toward the rotor. XIAM fixes no direction: for one top the sign is not observable, and for two tops reversing one top only swaps the labels of the (1,1) and (1,−1) EE species. Frame→rotor for both tops matches the convention of the two-top example `aceton2.xi` distributed with XIAM.
- **XIAM angles:** ε and γ follow XIAM: `atan2(λ_y, λ_x)`.
- **RAM frame:** the minimal rotation taking a onto the ρ line, with ρ_a ≥ 0.
- **Principal axes:** the first atom with a nonzero a (b) coordinate fixes +a (+b), using a 1e-6 Å tolerance.

The first rotor atom must be the rotor atom closest to the frame, and moments raises an error otherwise.

Non-default choices add the angles to the other definitions to the printed output and the CSV. The default numbers must not change; the golden tests check this.

## Working rules

- The user is the PI and decides physics defaults and conventions. No silent physics decisions: anything that can't be verified is raised with the PI, not auto-resolved.
- Validate physics against the literature before freezing or regenerating goldens.

## Comments, docstrings, docs and commit messages

- **Timeless.** A comment states what the code is, an invariant, or why a tempting simplification is wrong. It never says how the code got here. No "now", "previously", "was changed to", dates of decisions, or phase/task numbers. "For now" or "in the future" may appear only inside a `TODO:` that says what must change and why.
- **No work-tracking markers** in code, docstrings, runtime or test strings, docs or commit messages. State the invariant instead.
- **Provenance** cites the primary source: a paper DOI, or a program's home page (XIAM, BELGI, ERHAM → Kisiel's PROSPE, http://info.ifpan.edu.pl/~kisiel/prospe.htm).
- **Self-contained tree.** Tracked files, and commit messages, reference nothing outside the repository: no machine paths and no pointers to files or folders elsewhere on disk. Cite external material by DOI or URL.
- **Planning docs carry status and the future; git carries the past.** In `ROADMAP.md`, delete an item when it lands; don't annotate it as done. "What happened?" is answered by `git log`.
- American English everywhere.
- Commit subjects ≤ 72 characters. One focused change per commit; a doc change that belongs to a code change goes in the same commit.

## Delegation

The main session orchestrates; briefed units of work go to agents defined in `.claude/agents/`:
- `rm-sonnet`: the default implementer, for a briefed module, refactor or fix with its tests.
- `rm-opus`: adversarial review of physics and numerics, and design before implementation.
- `rm-haiku`: fully specified mechanical edits and known command sequences.

Rules:
- Each agent works in its own git worktree on `agent/<name>`. The orchestrator integrates with `git cherry-pick <base>..agent/<name>` onto the target branch, never a rebase.
- A new worktree starts from the remote's default branch, not the orchestrator's branch. Every brief names its base branch, and the agent's first step is `git merge --ff-only <base>`. If that isn't a fast-forward, the agent stops and reports.
- Agents never edit `README.md`, `CLAUDE.md` or `ROADMAP.md`. They draft doc text in `scratch/` or their report, and the orchestrator folds it in.
- A brief states the goal, the files to read, what is settled and what is not, the Python interpreter to use, and how the result is verified. Briefs and other ephemeral files live in the gitignored `scratch/`.
- The orchestrator reviews every agent's diff and reruns the tests before integrating. Physics-bearing changes get an `rm-opus` review.

## Git

- Bug fixes go on `main`; larger work goes on a branch. Commit only when asked or as part of an agreed task. Ask before pushing.
- No history-rewriting or tree-wide git: no `stash`, `rebase`, `reset`, `commit --amend`, `clean` or force push. Bring branches together with `merge` or `cherry-pick`, and correct a commit with a new commit.
