# Roadmap

Open work, in the intended order. Keep dependencies minimal: numpy and pandas in the core, everything else in optional extras.

## Order of work

1. Remaining fitting-program parameter blocks: SPFIT/SPCAT, PGOPHER, RAM36 (see Output).
2. Input parsing.
3. Rendering extras (py3Dmol, POV-Ray/VMD export).
4. Documentation.
5. Merge `packaging` into `main` and release.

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

- **Optional extra `rotmoments[viz]`:** py3Dmol for interactive notebook views.
- **Optional exports:** POV-Ray scene files, or a file VMD can read, for ray-traced figures.
- **Crowded molecules:** label placement still overlaps in very dense panels (a 200-atom chain); consider leader lines or a label-density cap.

## Input parsing

- **Formats:** `.mol`/`.sdf`.
- **Automatic rotor detection:** find CH₃, OH and SH groups.
- **TOML input file** (stdlib `tomllib`): geometry, rotors, isotopologues and output options, for reproducible batch runs.
- **Batch over geometries:** multiple geometries or conformers per run.

## Output

- **Supplementary tables:** Markdown and LaTeX tables, with sensible significant figures per unit.
- **Unit options:** an output option that rescales the MHz keys to cm⁻¹ on write.
- **Fitting-program parameter blocks** (the parameter section only, never a complete input file): SPFIT/SPCAT `.par` stubs and PGOPHER and RAM36 starting values. Program conventions follow Kisiel's PROSPE (http://info.ifpan.edu.pl/~kisiel/prospe.htm).
- **File handling:** an output directory option, consistent naming, no silent overwrites, and verbosity levels instead of only `-q`.

## Internal rotors

- **BELGI-2tops block:** f12 multiplies p₁p₂ and f12 = 2·F(1,2) (Ohashi et al., doi:10.1016/j.jms.2004.04.017); 2·|F_xiam_model(1,2)| reproduces Tudorie's methyl acetate |f12| = 0.6652 cm⁻¹. The sign follows top orientation (Ohashi orients both tops the same way; rotmoments' frame→rotor axes are antiparallel there). Blocked on BELGI-2tops' input format and source, which are not public.
- **ERHAM ALPHA coverage:** no levels test pins ALPHA for ISCD 1; the C1 test molecule's ρ_b and ρ_c are too small for a sign flip to show above the test tolerance. Add a C1 fixture with larger out-of-plane ρ.
- **3-atom rotors** (two-fold tops such as NO₂, BF₂ or XH₂): benchmark F against a published case, e.g. the ortho-fluoronitrobenzenes (Larsen & Nielsen, J. Mol. Struct. 1071, 111 (2014), doi:10.1016/j.molstruc.2014.04.076) or ethylamine NH₂ (Tsuboi et al., J. Chem. Phys. 63, 5177 (1975), doi:10.1063/1.431300). For planar AB₂ tops every axis definition gives the C₂ axis, so these cases test F, not the axis choice.

## Documentation

- README: the `-ra` options and the `auto` rule, sign conventions (λ, ε/γ, RAM frame, principal axes), every output row, the rotor validation errors, installation and the `rotmoments` command, and the element-data sources.
- F vs F0 for two-fold tops, and the RAM b/c axis choice for D_ac/D_bc in C1 molecules.
