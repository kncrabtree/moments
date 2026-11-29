# Changelog

User-visible changes by release. Version numbers follow the git tags.

## 5.0.0 (unreleased)

Rotational constants agree with v4.2.1 at the printed precision (physical constants are CODATA 2022 and masses AME2020); the abundance row changes (see Changed). The output files, figure names and the Python return value change in format, so scripts that read moments 4.x output need updating. Internal-rotation values also change where the Unreleased section says so; recompute any rotor result from 4.x.

### Breaking changes

- **Package.** The code is now the `rotmoments` package (`pip install rotmoments`; Python 3.10 or later; numpy and pandas are the only core dependencies, matplotlib is the optional `rotmoments[plot]` extra, and scipy is no longer needed). The commands `moments` and `rotmoments` are installed. `moments.py` stays at the repo root as a compatibility shim, so `moments.py file.xyz` and `from moments import moments_calc` still work from a checkout. Code that imported other names from the old single-file `moments.py` must now import them from `rotmoments`.
- **Data files.** Each run writes a CSV and a JSON file (`-f csv`, `-f json` or `-f csv,json`, the default; `-d` writes neither). `-o` names the CSV and the JSON goes beside it. Both formats use the schema `rotmoments-result/2` (single calculation) or `rotmoments-batch/2` (batch), read back exactly with `rotmoments.read_csv` and `rotmoments.from_json`.
  - Every number has one key and one canonical unit: MHz (rotational constants, F, F0, the XIAM B values), deg (all angles), amu Å² (`amu A^2`), amu, Å or dimensionless. The cm⁻¹ and GHz rows are gone from the files and appear only in the printed report.
  - The CSV is `# field: <json>` metadata lines, then `key,value,unit,description`. It replaces the `param,value,unit,comment` layout and its Rotor, angle(...) and text rows. Metadata (molecule, input file, format, frame and units, isotopologue, atoms, rotors) moves to the header lines.
  - Keys are machine names, not row labels: `A`, `Paa`, `Delta`, `abundance` (was `f_a`), `atom.<Sym><i>.{mass,a,b,c}`, `xiam.<rep>.{BJ,BK,B_minus}` (written only with a rotor) and, per rotor, `rotorN.F0`, `rotorN.I_alpha`, `rotorN.rho_a`, `rotorN.F`, `rotorN.A_ram`, `rotorN.D_ab`, `rotorN.axis_angle.<def>`, `rotorN.xiam.<rep>.{delta,epsilon,beta,gamma}` and so on. The `F (XIAM model)` and `rho model angle` rows are `rotorN.F_xiam_model` and `rotorN.rho_model_angle`. N counts from 1, as XIAM numbers its tops, even for one rotor.
  - Batch files have one row per key and one column per isotopologue, joined on key, with the unit column right after the key.
  - `rotmoments.read_csv` and `from_json` upgrade schema-1 files (flat `rotor.` keys) on read. Neither reads the v4.2.1 `param,value,unit,comment` CSV.
- **Figure file names.** The default figure is one combined figure with the ab, ac and bc panels in a row (a grid for an elongated molecule), written to `{base}-planes.png`. Separate files `{base}-ab`, `-ac` and `-bc` are written only with `--plot-layout separate` or `-3d`. Scripts that look for `-ab.png` must change.
- **`moments_calc` return value.** It returns `(table, figs, axes)` as before, but `table` is the keyed table of the new output (index `key`, columns `value`, `unit`, `description`, metadata in `table.attrs`) instead of the old `param` table. `figs` and `axes` hold the single combined figure unless separate panels are requested. The new `compute()` returns a `Result` without printing, plotting or writing, for code that wants the numbers only.
- **Default axis.** `-ra auto` follows the type of the rotor (see Added): `principal` for methyl, CF₃, SiH₃, t-Bu, SF₅ and the other tops with a symmetry axis, `com-frame` for NO₂, OH, SH, SeH and TeH. A group of no supported type (NH₂, ethyl, acetyl, ...) gets `com-frame` with fewer than 4 atoms and `bond` with 4 or more. The Unreleased section describes `auto` as `principal` for every rotor of 4 or more atoms; that is superseded, and the axes, ρ and F of such groups change from it.
- **`principal` axis.** It is now the principal axis of the rotor atoms (through their center of mass) nearest the bond to the frame, not "the unique axis": it is the C₂ axis of NO₂ or phenyl, and is well defined for a methyl or SF₅.
- **Options.**
  - `-r` is repeatable (`-r 1,2,3,4 -r 5,6,7,8`). The number of rotors is no longer limited to one, so the flat `rotor*` keys and report layout of 4.x give way to `rotorN.*` (above).
  - `-ra` may be repeated, one per rotor.
  - `-t` is now defined from the natural-abundance parent (see Changed).
  - `-3d` tilts the panels and writes them as separate `-ab`, `-ac`, `-bc` files; it cannot be combined with `--plot-layout grid`.
  - `-b/--bohr` applies to xyz input only; the other formats state their units.
  - Isotope indices outside the molecule (including negative ones, which used to wrap around) and invalid mass numbers raise an error instead of being accepted.
  - Atom labels and ranges are accepted wherever atoms are listed (see Added).
- **Printed report.** The layout, atom labels (`C0`, `13C1`, `D4`) and tables are redesigned (see Added). Scripts that parse the old text should read the CSV or JSON file instead.

### Added

- **Several internal rotors.** `-r` may be given for two or more rotors in one calculation. Each top turns about its own frame-fixed line with the molecular center of mass fixed. The report gives one section per rotor and a "Torsional coupling" section, and the data files hold `rotorN.*` for each rotor and `coupling.F.i.j`, `coupling.F_xiam_model.i.j`, `coupling.I_red.i.j` and `coupling.I_alpha.i.j`. `rotorN.F` is F with the other tops frozen; `coupling.F.1.2` is XIAM's F12. Rotors that overlap, nest, are attached to each other, or give a singular torsional matrix are rejected. The plots draw rotor n in its own color.
- **Fitting-program parameter blocks.** Parameter lines only, never a complete input file, taken from any result or from CSV/JSON read back.
  - XIAM (`--xiam`, `--xiam-out PATH`, `--xiam-rep`, `--xiam-kinetics {model,exact}`, `--xiam-tops i,j`): block-3 lines `BJ`, `BK`, `B-` in GHz and, per rotor, `F0_n`, `delta_n`, `epsil_n`. `auto` picks the representation whose z axis is nearest ρ, because XIAM's predictions depend on it. Two tops give a pair block (with `adjf 16` noted when top 1 lies on z); three or more need `--xiam-tops` to choose a pair, with the others frozen in the frame. A warning line appears when the rho model angle is large.
  - BELGI (`--belgi`, `--belgi-out`, `--belgi-variant {auto,cs,c1}`, `--belgi-rotor N`, `--belgi-c1-frame {minimal,reduced}`): one-top `&CSTE` lines in cm⁻¹ (`OA B C DAB RHORHO F`, plus `DACI DBCI` for BELGI-C1). `auto` chooses Cs when the isotopologue has a mirror plane containing the top axis and C1 otherwise. The C1 frame defaults to `reduced` (DBCI = 0).
  - ERHAM (`--erham`, `--erham-out`, `--erham-tops i[,j]`, `--erham-iscd`, `--erham-n`): per top N, RHO, BETA, ALPHA from the exact ρ, and A, B, C. One line is written for two tops related by a principal-axis symmetry; otherwise the exact non-equivalent block.
  - Output files are named like the data files with `-xiam.txt`, `-belgi.txt` or `-erham.txt`. In a batch the blocks cover every isotopologue.
- **Input readers.** The input may be an xyz or `allxyz` file, ORCA `.out`, CFOUR output, Molden, Gaussian `.log` and `.fchk`, chosen by extension or contents or with `--input-format {auto,xyz,orca,gaussian,fchk,cfour,molden,cclib}`. `--frame N` picks a frame of a multi-frame file (the default is the last, or the stationary-point frame where the program marks one; negative values count from the end). Ghost atoms and dummies are dropped with a warning, a truncated final frame is skipped with a warning, and inconsistent or displaced geometries (CFOUR finite differences, Molden `[Atoms]` against `[FR-COORD]`) warn or raise. Coordinates are read in each format's own units. The optional `rotmoments[cclib]` extra adds `--input-format cclib` for programs without a native reader (never chosen automatically).
- **Atom labels and `--one-based`.** `-r`, `-i`, `-m`, `-e` and `-c` accept numbers, element labels (`C5`, `D4`) and inclusive ranges (`H13-H15`, `C0,H2-H4`). A label asserts the element of every atom it names, and mistakes exit with a message instead of a traceback. `--one-based` makes atom numbers, labels and `--frame` count from 1; output keys stay 0-based, and `--xiam-tops` is unaffected. When labels or `--one-based` are used, the resolved 0-based atoms are echoed first.
- **Rotor detection.** `--find-rotors` lists the rotor candidates of a geometry with their type, `-r` option, nominal symmetry number, deviation from that symmetry, estimated periodicity of the torsional potential, bond type, I_α, F and axis, the rejected candidates with the reason, and the `-r` options that combine the tops (`-q` prints only those). `--rotor-folds N[,M]|all` selects which symmetry numbers are listed (default 3). It computes and writes nothing else.
- **Rotor types.** A rotor is matched against a table of supported types (methyl and its deuterated forms, CF₃, CCl₃, SiH₃, GeH₃, SnH₃, SiF₃, NH₃, BH₃, t-Bu, SF₅, NO₂, OH, SH, SeH, TeH; aryl for an explicit ring, never auto-detected), each with a nominal symmetry number and an axis rule that `-ra auto` follows. The type is recorded in the metadata (`rotors[i].type`) and the report. A rotation-symmetry diagnostic warns (`RotorSymmetryWarning`) when the group departs from its nominal symmetry by 10° or more.
- **New renderer.** Figures are drawn by a numpy-only renderer (matplotlib only displays and saves): flat-shaded balls and sticks with outlines, atom labels that avoid each other, and overlays of the principal axes, rotor axis and ρ. Plot options: `--plot-format png,pdf,svg`, `--dpi`, `--transparent`, `--plot-preset {single,double,screen}`, `--plot-layout {row,grid,separate}`, `--plot-shading {flat,layers,highlight}`, `--oblique`, `--oblique-view AZ,EL`, `--plot-labels {auto,all,inside,none}` and `--plot-overlays` (`principal`, `axis`, `rho`, `com`, `angles`, `none`). A `.png`, `.pdf` or `.svg` ending on `-p` sets the format. Options are validated before any calculation.
- **Report.** Every report starts with a header (program version, author, citation, Python and numpy versions, the command as invoked, and an input summary of file, format, frame, units, molecule, isotopologue and abundance). It then runs structure, constants, then one section per rotor (type, axis, kinetics, ρ, RAM frame with its convention, XIAM table) and the coupling. Bonded distances are always printed, the full distance matrix for at most 15 atoms or with `--distances`; the report ends with the files written.
- **New output keys.** Molecule level: `I_a`, `I_b`, `I_c` (amu Å²) and `kappa` (Ray's asymmetry parameter). Per rotor: `rotorN.I_red`, `rotorN.axis_angle_a` and `rotorN.theta_ram` (the angle between a and the ρ line, which fixes the RAM rotation). Metadata: `input_format`, `input_frame`, `input_units` and the rotor `type`.
- **`-t` uses the natural-abundance parent**; see Changed.
- **`--json`.** Prints one JSON document on stdout and nothing else, for pipelines (`rotmoments geom.xyz -r C1,H4-H6 --json | jq .parameters.A.value`) and for `json.loads(subprocess.run(...).stdout)`.
  - The document is the `rotmoments-result/2` or `rotmoments-batch/2` text of a `-f json` file. With `--find-rotors` it is a new `rotmoments-rotor-search/1` document, also available from `rotmoments.search_to_json`.
  - It writes no data files, plots or fit-block files unless an option names them (`-o`, `-f`, `-bo`; `-p`, `-3d`, `-bf` or a plot option; `--xiam-out`, `--belgi-out` or `--erham-out` PATH; `-bf` also writes its per-calculation fit-block files), and never imports matplotlib. `-d` and `-s` still win.
  - Requested `--xiam`, `--belgi` and `--erham` blocks are embedded under a top-level `fit_blocks` object (for a batch, one block per isotopologue label). `-o -`, `-bo -` and `--*-out -` with `--json` are refused.
  - An error leaves stdout empty and exits with status 2.
- **Warnings in the data files.** Each warning of a calculation (geometry reading, ignored isotopes, a distorted rotor group, a requested isotope with no natural abundance) is still printed on stderr and is also listed, in emission order, in an optional top-level `warnings` list of the JSON file and in a `# warnings:` header line of the CSV. Both appear only when there are warnings, `from_json` and `read_csv` read them back (`Record.warnings`), and the schema version is unchanged.
- **Element data.** Isotope masses come from AME2020, natural abundances from NIST SRD 144 and van der Waals radii from the CRC Handbook, in `rotmoments/data/elements.json` (built by `tools/element-data/build.py`; sources in its README). Masses and the set of isotopes are unchanged. Atoms are read as symbols in any case, atomic numbers, `D`, `T` and leading mass numbers (`13C`).
- **Warnings.** `IsotopeWarning` for a requested isotope with no natural abundance (printed once per run); `GeometryWarning` messages print as `warning: ...`.

### Changed

- **`-t` and the parent.** With `-t`, the parent and every generated isotopologue use the most abundant isotope at each atom the list does not substitute, whatever isotopes the input file states, so the threshold applies to the abundances it is computed from. One warning names the file isotopes that were ignored.
- **Abundances.** 97 natural abundances move to the NIST SRD 144 values (for example ¹H 99.9855 to 99.9885 %, ⁶Li 4.85 to 7.59 %, and a ¹²⁶Te typo of 8.84 to 18.84 %), so `abundance` (the old `f_a`) differs in the later digits. The isotopologue sets chosen by `-t` for the examples are unchanged. Recompute `-t` runs on molecules containing the affected elements.
- **Input coordinates.** The coordinates printed under "Input coordinates" and stored (`Result.coords`) are the input geometry as read; 4.x printed them shifted to the center of mass.
- **Output naming.** Batch runs write one `{stem}-all.csv` and `.json`. Per-calculation files are written only with `-bf`, numbered `{base}1.csv`, `{base}2.csv`, ....
- **Rotor validation** covers any number of rotors and adds checks that two rotors do not overlap and that the torsional kinetics of several tops is not singular.
- **Examples and goldens.** `examples/` and the test goldens are regenerated in the new format.

### Fixed

- **Invalid rotors.** A rotor that fails validation (wrong first atom, disconnected, linear, overlapping, ...) exits with an error message and status 2 instead of a Python traceback.
- **Isotope indices.** Negative atom indices in the isotope options wrapped around to the end of the molecule. They, and indices past the last atom, now raise an error.

## Unreleased (changes since v4.2.1)

Several of these fixes change output values. Rotational constants of every isotopologue are unchanged. Internal-rotation quantities (λ, ρ, F, the RAM D terms, the XIAM/CAM angles) change for most inputs, because of the principal-axis fix, the new default rotor axis and the frame→rotor sign convention. Results from v4.2.1 for a rotor should be recomputed.

### Changed

- **Default rotor axis** (`-ra auto`): the rotor's unique principal axis (the C3 axis of a methyl) for rotors of 4 or more atoms, and `com-frame` for smaller rotors such as OH and SH. In a literature benchmark against fitted spectra, the angle between the internal-rotation axis and a has an rms error of 0.72° with `principal` against 1.77° with `com-frame` (10 tops). The chosen definition and its angles to the alternatives are always printed and written to the CSV.
- **Rotor axis direction:** λ and ρ point from the frame toward the rotor, as in XIAM. λ and ρ change sign, δ and β become 180° minus their v4.2.1 values, and ε and γ shift by 180°.
- **Rotor axis line from parent masses:** the axis line is built with the most abundant isotopes and shared by all isotopologues, because the torsional motion does not depend on isotopic mass (Born–Oppenheimer approximation). Only isotopologues substituted in the rotor change. For phenol, the OD/OH F ratio is 0.5333, against 0.5331 required by the tunneling data (v4.2.1 gave 0.5487).
- **Exact rotor kinetics:** I_α, ρ = I⁻¹L and F are computed exactly for rigid rotation about the axis line. They are correct for asymmetric rotors (OH), partially deuterated methyls and axes that do not pass through the rotor's center of mass. A parent methyl about its own C3 axis gives the same values as the symmetric-top formulas.
- **XIAM block:** keeps XIAM's symmetric-top model. Two new rows, `F (XIAM model)` and `rho model angle`, show how far the exact kinetics depart from it.
- **Angles** are computed with atan2, so they are accurate near 0° and 180°. Values above 1e-3 change by at most 6e-10 relative.
- **Default output names** come from the input path without its extension. Paths with dotted folder names used to be cut at the first dot.

### Added

- `-ra/--rotor-axis`: `auto`, `principal`, `com-frame`, `bond`, `centroid` (first rotor atom to the centroid of the others, as in BELGI's MOMENTS) and `normal` (normal to the plane of the other rotor atoms).
- Rotor validation. A ValueError is raised for:
  - fewer than 2 rotor atoms;
  - repeated, out-of-range or negative atom indices;
  - rotor atoms that are not bonded together;
  - a rotor not joined to the frame by exactly one bond from its first atom, which excludes rings;
  - a first rotor atom that is not the one closest to the frame (an OH given as H,O gave F ≈ 80 GHz);
  - a degenerate rotor, with I_red/I_α below 1e-3.
  - a linear or nearly linear group such as C≡N or C≡CH: every rotor atom within 0.15 Å of the rotor axis, or I_α below 1e-3 amu Å².
- A pytest suite: property tests (invariance to rotation, translation and atom order, symmetric-top limits, textbook rotor kinetics) and golden regression tests against the examples and literature structures.

### Fixed

- **Principal-axis coordinates:** the PAS projection was applied transposed. Every rotor quantity (λ, ρ, F, RAM D terms, XIAM/CAM angles) therefore depended on the orientation of the input geometry; rotational constants were unaffected.
- **Frame atom lookup:** the frame atom nearest the first rotor atom was taken by its position in the list of non-rotor atoms rather than by its atom index. The wrong atom was used whenever a rotor atom came before it in the file.
- **XIAM ε and γ:** when λ_y < 0 they described the C2(z) image of the axis. They follow XIAM's convention, atan2(λ_y, λ_x).
- **Principal-axis signs:** +a and +b were taken from atom 0 even when its coordinate was round-off, so D_ab, λ and δ could flip sign with input orientation. The first atom with a coordinate above 1e-6 Å fixes each sign. Round-off in the direction cosines of planar molecules can no longer flip ε, γ, D_ac or D_bc.
- **RAM frame:** for C1 molecules the RAM constants depended on the sign of ρ. ρ_a ≥ 0 is chosen before the rotation.
- **Rotor axis for non-methyl rotors:** the axis runs from the frame atom nearest the first rotor atom to the rotor's center of mass, so OH and SH rotors work. This is the `com-frame` definition.
- **3-atom rotors with `-ra principal`:** a planar AB₂ top such as NO₂ got an axis 90° from its C2 axis. The rotor principal axis closest to the `com-frame` direction is used.
- **Batch modes:**
  - `-t/-a/-m/-e/-c` without `--batch-folder` raised NameError.
  - `-c/--combo-subs` missed combinations: `-c 0-13,1-18,2-34` never gave ¹³C+³⁴S. Every combination with at most one substitution per atom is generated.
  - `-a Cl` also substituted every C, because symbols were matched as substrings.
  - Printing the batch table with a rotor stopped after I_α with a ValueError.
  - `-3d` applied only to the parent.
- **Output files:**
  - `moments_calc(nooutfile=True)` and `-d` still wrote a CSV, and batch runs overwrote `{name}-moments.csv` once per isotopologue.
  - With `-bf`, per-calculation plots were named `{base}N.png-ab.png`.
- A scipy rotation error.
- **Small output fixes:** the cm⁻¹ BK row comment reads Bz − (Bx + By)/2, "Intertial" is spelled "Inertial", and the rotor-axis legend no longer uses `loc='best'`, which was slow for large molecules.
