# Element and isotope data

`build.py` writes `src/rotmoments/data/elements.json` from the files in `sources/`. Rerun it only when a source is updated, then rerun the golden tests and review what changed.

| Quantity | Source | File |
|---|---|---|
| Atomic masses (u) | AME2020: M. Wang, W. J. Huang, F. G. Kondev, G. Audi and S. Naimi, *Chin. Phys. C* **45**, 030003 (2021). Downloaded from https://www-nds.iaea.org/amdc/ame2020/mass_1.mas20.txt | `sources/mass_1.mas20.txt` (unmodified) |
| Natural abundances (%) | NIST SRD 144, *Atomic Weights and Isotopic Compositions*: J. S. Coursey, D. J. Schwab, J. J. Tsai and R. A. Dragoset, https://physics.nist.gov/Comp. The representative isotopic compositions, retrieved 2026-11-27 from `https://physics.nist.gov/cgi-bin/Compositions/stand_alone.pl?ele=&all=all&ascii=ascii2&isotype=all` | `sources/nist_srd144_all.txt` (the text records of that page, HTML stripped) |
| van der Waals radii (Å) | CRC Handbook of Chemistry and Physics, 95th ed. (2014), as tabulated in mendeleev 0.14 | `sources/legacy_vdw_color.json` |
| Colors | Jmol element colors, as tabulated in mendeleev 0.14; `pink` for Ds–Og | `sources/legacy_vdw_color.json` |

How `build.py` assembles the table:
- The set of isotopes is the one in AME2020 (3557 nuclides, Z = 1–118). The free neutron is skipped. Isotopes whose AME2020 mass is estimated (`#` in the file) are kept, with `"estimated": true`.
- An isotope's abundance is the NIST composition × 100, or `null` if NIST gives none.
- An element's default isotope is the one NIST lists as most abundant. Elements with no natural composition (Tc, Pm and Z ≥ 84 except Th, Pa and U) have no default, so their mass number must be given explicitly.

History: until 2026-11-27 moments used a copy of the mendeleev 0.12–0.14 database. Its masses are also AME2020 and are identical to these. Its abundances came from the CIAAW web table, with the midpoint used for elements given as ranges (so H-1 was 99.9855%). That copy had a typo for Te-126 (8.84% instead of 18.84%) and no Ta-180. Switching to NIST changed 97 abundances by more than 1e-4 %. No element's default isotope changed, and the only output affected was the natural abundance `f_a`.
