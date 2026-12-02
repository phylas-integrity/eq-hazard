# Licensing decisions

## Project license

eq-hazard is Apache-2.0 (`LICENSE`, `NOTICE`). Every method's primary reference and every oracle's license are listed
in `NOTICE`. `scripts/license_gate.py` fails if any GPL, AGPL or LGPL package is in the default dependency closure.

## AGPL oracle policy

OpenQuake Engine and hazardlib are AGPL-3.0. No code is copied or paraphrased from them. They run only as external
oracles through subprocess or Docker (`scripts/oracle/run_openquake.sh`, image pinned by digest, see `deps.md`), under
the `oracle` marker, and are recorded in `ModelMetadata.gpl_oracles`. Oracle tests read only CSV files written to
`artifacts/oracle/`; no OpenQuake object crosses into `src/eqhazard`.

## Permissive oracles

pygmm is MIT-licensed. It is in the `dev` dependency group as an oracle only and is never imported by `src/eqhazard`
(checked by `tests/harness/test_license_gate.py`).

## Licensed data

PEER NGA-West2 records and flatfiles and any paywalled table never enter git. They live under `data_external/` or
`$EQHAZARD_DATA`; tests that need them carry the `licensed_data` marker. `asce7_22_ch11` is paywalled and stays
UNVERIFIED unless the human supplies the standard.

## Primary references per method

Citations are the places to look, not verified facts: a registry entry is VERIFIED only by the provenance-auditor
against the primary source. A DOI is listed only where it is certain; otherwise the journal reference alone is given
and the DOI is added when the auditor reads it from the source.

| Method | Primary reference | DOI |
| --- | --- | --- |
| Exact SDOF recurrence | Nigam and Jennings, Bull. Seismol. Soc. Am. 59(2), 1969 | not recorded |
| Average-acceleration integration | Newmark, J. Eng. Mech. Div. ASCE 85(EM3), 1959 | not recorded |
| RotD50, RotD100 | Boore, Bull. Seismol. Soc. Am. 100(4), 2010 | not recorded |
| Arias intensity | Arias, in Seismic Design for Nuclear Power Plants, MIT Press, 1970 | none |
| Significant duration | Trifunac and Brady, Bull. Seismol. Soc. Am. 65(3), 1975 | not recorded |
| Spectral smoothing | Konno and Ohmachi, Bull. Seismol. Soc. Am. 88(1), 1998 | not recorded |
| ASK14 | Abrahamson, Silva and Kamai, Earthquake Spectra 30(3), 2014 | 10.1193/070913EQS198M |
| BSSA14 | Boore, Stewart, Seyhan and Atkinson, Earthquake Spectra 30(3), 2014 | 10.1193/070113EQS184M |
| CB14 | Campbell and Bozorgnia, Earthquake Spectra 30(3), 2014 | 10.1193/062913EQS175M |
| CY14 | Chiou and Youngs, Earthquake Spectra 30(3), 2014 | 10.1193/072813EQS219M |
| I14 | Idriss, Earthquake Spectra 30(3), 2014 | 10.1193/070613EQS195M |
| Spectral correlation | Baker and Jayaram, Earthquake Spectra 24(1), 2008 | 10.1193/1.2857544 |
| Unknown-input estimation | Kaklamanos, Baise and Boore, Earthquake Spectra 27(4), 2011 | not recorded |
| Magnitude scaling | Wells and Coppersmith, Bull. Seismol. Soc. Am. 84(4), 1994 | not recorded |
| Magnitude scaling | Leonard, Bull. Seismol. Soc. Am. 100(5A), 2010 | not recorded |
| Characteristic MFD | Youngs and Coppersmith, Bull. Seismol. Soc. Am. 75(4), 1985 | not recorded |
| Moment magnitude | Hanks and Kanamori, J. Geophys. Res. 84(B5), 1979 | 10.1029/JB084iB05p02348 |
| Closed-form hazard | Cornell, Bull. Seismol. Soc. Am. 58(5), 1968 | not recorded |
| PSHA verification | Thomas, Wong and Abrahamson, PEER Report 2010/106 | not applicable |
| PSHA verification | Hale, Abrahamson and Bozorgnia, PEER report on PSHA code verification, 2018 | not applicable |
| Conditional mean spectrum | Baker, J. Struct. Eng. 137(3), 2011 | 10.1061/(ASCE)ST.1943-541X.0000215 |
| Exact conditional spectrum | Lin, Wang and Baker, Earthquake Spectra 29(1), 2013 | not recorded |
| Greedy selection | Jayaram, Lin and Baker, Earthquake Spectra 27(3), 2011 | not recorded |
| Efficient selection | Baker and Lee, J. Earthquake Eng. 22(sup1), 2018 | not recorded |
| Design spectrum shape | ASCE/SEI 7-22, Chapter 11 | not applicable |
| Stochastic point source | Boore, Pure Appl. Geophys. 160, 2003 | 10.1007/PL00012553 |
| Generic rock amplification | Boore and Joyner, Bull. Seismol. Soc. Am. 87(2), 1997 | not recorded |
| Peak factor | Cartwright and Longuet-Higgins, Proc. R. Soc. Lond. A 237, 1956 | not recorded |
| Fully nonstationary model | Rezaeian and Der Kiureghian, Earthquake Eng. Struct. Dyn. 37(13), 2008 and 39(10), 2010 | not recorded |

## License gate rule: declared license, not bundled text (human-confirmed 2026-12-01)

`scripts/license_gate.py` judges a package by its declared license (SPDX expression or classifier). A long
`License` metadata field (over 200 characters) is treated as bundled third-party text and is not the declared
license unless nothing else is declared. Example: scipy 1.18.1 declares BSD; its `License` field bundles the
libgfortran text (GPL-3.0-or-later WITH GCC-exception-3.1), which the gate reports as a note and does not fail.
Informational only: docutils (dev group) lists a GPL classifier alongside Public Domain and BSD.
Any change to this rule is a human decision.
