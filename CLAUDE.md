# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`moments.py` is a single self-contained script (no package, no build, no test suite). It computes rotational constants from an xyz geometry (JMOL format), handles nonstandard isotopologues, and optionally computes internal-rotation parameters (PAM/RAM/XIAM/CAM) for **one** internal rotor. It runs as a CLI and can be imported (`from moments import moments_calc`; see `moments-example.ipynb`).

Dependencies: numpy, scipy, matplotlib, pandas.

## Commands

```bash
moments.py examples/acetaldehyde/acetaldehyde.xyz -r 1,4,5,6      # single calc with a rotor (0-indexed atoms)
moments.py file.xyz -i 0-13,2-18                                    # nonstandard isotopes
moments.py file.xyz -a H,C,O -bf outdir                             # batch: all single subs, per-calc files in outdir
moments.py -h                                                       # full option list
./run_examples.sh                                                   # regenerate everything under examples/
```

**Tests:** `python -m pytest tests` (about 20 s). `tests/test_invariance.py`, `test_physics.py` and `test_isotopologues.py` hold the property tests: invariance, limits, textbook rotor kinetics and the batch modes. `tests/test_golden.py` is the regression check:
- It reruns the `run_examples.sh` commands with `-s` and compares them against `examples/`.
- It also reruns the literature cases in `tests/golden/` (`cases.py`).
- **Golden comparison is numeric, not byte-for-byte (PI decision, 2026-11-27).** Values are matched by key, (param, unit[, isotopologue column]), at rtol 1e-10 with small absolute floors. Printed text, row order and PNGs are free to change; a missing key or a changed number fails.
- The goldens were frozen on 2026-11-27 with the PI's approval. Regenerate them (`./run_examples.sh`, `python tests/golden/regen.py`) only for an intended change in the numbers, and `git diff` the result.

`run_examples.sh` must run from the repo root with a `moments` command on PATH that runs this working tree. A useful extra check is to run `git show HEAD:moments.py` and the working copy on the same inputs and `diff -r`.

## Layout of `moments.py`

- **Lines ~1–115:** helpers.
  - `Atom`: looks up mass, abundance, color and vdW radius in the `elements` dict.
  - `readjmol`: parses xyz. Line 2 is the molecule name. Atoms named `X`/`x` (dummies) are dropped. An optional 5th column gives the mass number.
  - `calc_I`, `com`, `abc` (principal moments → rotational constants in MHz plus the axes), `vec_align`.
- **Rotor helpers:** `xiam_angles` (XIAM δ, ε, β, γ), `rotor_axis_definitions` (candidate axis lines) and `rotor_kinetics` (exact I_α, L, ρ, I_red).
- **`moments_calc()`:** all the physics and output in one function. It returns `(df, figs, axes)`. `df` is a long-format DataFrame with columns `param, value, unit, comment`, and the CSV and the batch tables are built from it.
  - **Principal axes.** Axes are forced right-handed and columns are ordered (a,b,c). The signs of +a and +b come from the first atom whose a (b) coordinate exceeds 1e-6 Å.
  - **Bonds.** Bonds for plotting come from a vdW-radius cutoff. The rotor connectivity check uses its own looser criterion.
  - **Rotor block.** It runs, in order:
    1. Validate the rotor: ordering and connectivity.
    2. Build the axis line from parent masses (`-ra`, default `auto`).
    3. Compute the exact kinetics.
    4. Compute the RAM constants: the rotational-constant tensor rotated so the ρ line lies along x, with ρ_a ≥ 0.
    5. Compute the XIAM/CAM quantities (BJ, BK, B−, δ, ε, β, γ) for all six Ir…IIIl representations, using the symmetric-top ρ.

  - **Plots.** ab/ac/bc projections, or 3D with `-3d`, saved as `{base}-ab.png` etc.
- **`elements` dict (~685–4598):** a large isotope-mass and abundance table. It is data, so don't read it in full.
- **`__main__` (~4599–end):** argparse. In batch modes (`-t/-a/-m/-e/-c`), the isotope dict list is built, `moments_calc` runs once per isotopologue with `quiet=True`, and the per-run DataFrames are merged into `{name}-all.csv`. Per-calc files are written only when `-bf` is given, numbered `{base}1.csv`, `{base}2.csv`, ….

## Conventions

- Atom indices are 0-based everywhere: CLI, isotope specs and rotor lists. The first rotor atom must be the one bonded to the frame.
- Units are MHz internally. cm⁻¹ values divide by 29979.2458. XIAM values are reported in GHz.
- When adding output parameters, add them both to `df` (so the CSV and batch tables pick them up) and to the `if not quiet:` print block.

## Rotor axis definitions

`-ra/--rotor-axis` (`rotor_axis_def=` in `moments_calc`) selects the internal-rotation axis; `rotor_axis_definitions()` builds all candidates:
- `auto` (default): `principal` for rotors with 4 or more atoms and `com-frame` for smaller rotors. This was the PI's decision, based on a literature benchmark. 2- and 3-atom rotors (OH, SH) are waiting on a frame-fixed-direction fix; see ROADMAP.
- `principal`: the rotor's unique principal axis through its center of mass. Needs 3 or more rotor atoms.
- `com-frame`: through the rotor center of mass and the frame atom nearest the first rotor atom.
- `bond`: from the nearest frame atom to the first rotor atom.
- `centroid`: from the first rotor atom to the centroid of the other rotor atoms (BELGI MOMENTS); `normal`: normal to the plane of the other rotor atoms, through their centroid.

**Physics of the rotor block:**
- **Axis line from parent masses:** the axis line is always built with the most-abundant-isotope masses. Under the Born–Oppenheimer approximation the torsional motion doesn't depend on isotopes, so all isotopologues share one line.
- **Exact kinetics:** `rotor_kinetics()` then computes I_α, ρ = I⁻¹L and F = ħ²/2(I_α − L·I⁻¹·L) exactly for rigid rotation about that line, using the isotopologue's masses.
- **XIAM block:** keeps XIAM's symmetric-top model (ρ ∥ λ_g I_α/I_g). The deviation is reported as `rho model angle` and `F (XIAM model)`.
- **Connectivity checks:** the rotor atoms must form one bonded group, and the first rotor atom must be bonded to the frame. Both are checked with distance < 0.6 × (sum of vdW radii).

The chosen definition, and its angles to the other definitions, are always written to the printed output and the CSV.

Sign conventions:
- **Rotor axis (λ):** points from the frame toward the rotor, as in XIAM.
- **XIAM angles:** ε and γ follow XIAM: `atan2(λ_y, λ_x)`.
- **RAM frame:** the minimal rotation taking a onto the ρ line, with ρ_a ≥ 0.
- **Principal axes:** the first atom with a nonzero a (b) coordinate fixes +a (+b), using a 1e-6 Å tolerance.

The first rotor atom must be the rotor atom closest to the frame, and moments raises an error otherwise.

Non-default choices add the angles to the other definitions to the printed output and the CSV. The default numbers must not change; the golden tests check this.
