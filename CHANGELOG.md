# Changelog

User-visible changes by release. Version numbers follow the git tags.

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
