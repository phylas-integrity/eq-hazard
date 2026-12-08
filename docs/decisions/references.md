# Reference and oracle-difference decisions

This file records (a) bands and validation rulings for criteria that compare against registry values, (b) every
difference between an eq-hazard result and an oracle (pygmm, OpenQuake via Docker) that exceeds the round-off bound,
and (c) the measured discrepancy of diagnostic comparisons (gates.md rule 5). This file never changes a registry value
or status: the provenance-auditor owns `src/eqhazard/references/registry.toml`. Agreement with an oracle is evidence,
not verification (gates.md rule 4).

## Oracle-difference log format

```text
## <YYYY-MM-DD> <registry key or model> vs <oracle and version or image digest>
- Test: <node id>
- Compared: <quantity, periods or levels, n cells or points, dtype>
- Largest difference: abs=<..> rel=<..> at <cell or period>; round-off bound=<..>
- Explanation: <cited cause, or "unexplained; table re-read from source once more">
- Confirming test: <node id that measured the explanation>
- Outcome: <table unchanged | table re-read, unchanged | table corrected via write_table.py with reason>
```

## Diagnostic comparison log format (gates.md rule 5)

```text
## <YYYY-MM-DD> <comparison, e.g. stochastic simulation vs empirical GMM median>
- Artifact: <artifacts/ path>
- Discrepancy per period: <values with units and sample size>
- Cited explanation: <reference>
- Model parameters adjusted to reduce it: no
```

No oracle differences or diagnostic comparisons yet.

## Registry verification records

Each record is the provenance audit copied from the auditor's file when the key left the UNVERIFIED state. The
registry entry and the matching line of `VERIFIED_KEYS` in `tests/harness/test_provenance.py` change in one commit
(gates.md rule 1).

### 2026-12-02 standard_gravity (VERIFIED, method tabulated)

- Value: 9.80665 m/s^2, the exact SI form of the printed 980.665 cm/s2 (1 cm = 1e-2 m is exact). Band 0.0,
  band_kind "defined" (a conventional value, exact by adoption; no uncertainty attached in the source).
- Source: BIPM, The International System of Units (SI Brochure), 9th edition (2019, v4.01 PDF), Appendix 1,
  entry "3rd CGPM, 1901", Declaration on the unit of mass and on the definition of weight; conventional value of
  g_n (CR, 70), item 3. The BIPM web page calls it Declaration 2 of the 3rd CGPM (1901).
- Locator: SI Brochure 9th ed., Appendix 1, p. 154 (printed page number), item 3; CR p. 70. The Brochure notes the
  kilogram clause was abrogated in 2018 (26th CGPM Res. 1); the g_n value itself is retained as the conventional
  reference.
- Verbatim quote: "The value adopted in the International Service of Weights and Measures for the standard
  acceleration due to gravity is 980.665 cm/s2, value already stated in the laws of some countries."
- Read 2026-12-02: the Brochure PDF (https://www.bipm.org/documents/20126/41483022/SI-Brochure-9-EN.pdf, text
  extracted, passage and page number read directly); cross-checked on
  https://www.bipm.org/committees/cg/cgpm/3-1901/resolution-2 and
  https://www.nist.gov/pml/special-publication-330/sp-330-appendix-1 (cross-check only).
- Not found in the Brochure: any printed "9.80665 m/s2". The m/s^2 form is a unit conversion of the printed value.
- Method note: the Phase 0 seed test accepts only "derived" and "tabulated"; this defined constant read in an open
  primary source is "tabulated" (conductor decision 1, Phase 01).
- Test design: the value is defined, not derived, so no test derives it. `tests/unit/core/test_units.py` extracts the
  printed number from the registry quote with a regex, converts it with `decimal.Decimal` (x 0.01, exact) and
  asserts bitwise equality with `reference("standard_gravity").value` and with `core.units` for 1 g. The value is
  never typed in `src` or `tests` (scan (a) of P01-C07 checks the significant digits at any power of ten).

### Format decisions

- COSMOS layout facts and the real-file check: see `cosmos_format.md` (written by the Phase 01 COSMOS worker).
## 2026-12-02 I14 (Idriss 2014): coefficient tables written to the registry
- Registry: container [i14] with leaves i14.table2_1, i14.table2_2; all VERIFIED, method tabulated, band 0.0 published.
- Source: PEER Report 2013/08, PDF https://peer.berkeley.edu/sites/default/files/webpeer-2013-08-i._m._idriss.pdf sha256 b4d6c5ed8c9f863de8dc946d9866cc3a0ecffdedeff9e83a3aa763ee23ba60a6. Tables 2.1 (M <= 6.75) and 2.2 (M >= 6.75), Vs30 >= 450 m/sec; method tabulated. No PGA or PGV row is printed (PGA is the 0.01 s row per Sec. 2.3).
- Erratum handling: none found for report 2013/08 on the PEER final-products page (only the 2013/07 CY14 erratum is listed); no change applied.
- Double-entry compare (396 cells in all):
  - i14.table2_1: 22 rows x 9 columns = 198 cells, A and B agree cell by cell (write_table.py --compare and the write itself, 0 differing cells). Original B source line: `Idriss, I. M. (2013) PEER Report 2013/08, An NGA-West2 empirical model for estimating the horizontal spectral values generated by shallow crustal earthquakes; https://peer.berkeley.edu/sites/default/files/webpeer-2013-08-i._m._idriss.pdf (sha256 b4d6c5ed8c9f863de8dc946d9866cc3a0ecffdedeff9e83a3aa763ee23ba60a6)`
  - i14.table2_2: 22 rows x 9 columns = 198 cells, A and B agree cell by cell (write_table.py --compare and the write itself, 0 differing cells). Original B source line: `Idriss, I. M. (2013) PEER Report 2013/08, An NGA-West2 empirical model for estimating the horizontal spectral values generated by shallow crustal earthquakes; https://peer.berkeley.edu/sites/default/files/webpeer-2013-08-i._m._idriss.pdf (sha256 b4d6c5ed8c9f863de8dc946d9866cc3a0ecffdedeff9e83a3aa763ee23ba60a6)`
- write_table.py requires byte-identical `# source:` lines in A and B and the two calls had worded them differently. Cell comparison was done first on the unmodified A and B files (conductor ruling 2026-12-05: all agree cell by cell). Then, in scratch copies of B (conductor/normalized/), only the `# source:` line was replaced by A's line; no data cell and no other header line was touched. The written file is the unmodified A transcription (for cb14.table3_4, B is the conductor's erratum-applied copy). Original B source lines verbatim are listed under each table. Transcriber slips reported by the conductor: both independent calls saw each other's filenames in a directory listing but opened nothing, so independence of the two readings holds. Captions in the registry quotes were re-read on 2026-12-05 from the PDF text layers (hashes re-verified). Written only through scripts/write_table.py; sha256 values are in docs/decisions/write_table.log.

## 2026-12-02 CY14 (Chiou, Youngs 2014): coefficient tables written to the registry
- Registry: container [cy14] with leaves cy14.coeffs; all VERIFIED, method tabulated, band 0.0 published.
- Primary source: PEER NGA-West2 GMPE spreadsheet v5.7 (041415, locked .xlsm) NGAW2_GMPE_Spreadsheets_v5.7_041415_ProtectedLocked.xlsm, sha256 05c1346e3c422a9e48bf249cd2022b5ad12d2b987df71b383d247f2c83b0c74b (565577 bytes), https://apps.peer.berkeley.edu/publications/ngawest2_files/NGAW2_GMPE_Spreadsheets_v5.7_041415_ProtectedLocked.xlsm, sheet CY14_Coeffs, cells A5:AT30 (cached values, no recomputation); method tabulated; PGA=0 (sheet row 29), PGV=-1 (row 30). Note the PEER final-products page does not link this workbook; it is linked from https://peer.berkeley.edu/research/data-sciences/databases.
- Version note: sheet cell A1 reads 'CHIOU - YOUNGS NGA-WEST2 MODEL COEFFICIENTS [CY14] (DEC 2014, EQS):'. No cell says 'final model'; the label 'DEC 2014, EQS' is taken to mean the Earthquake Spectra 2014 version (an inference, not stated in the workbook). The report witness tables (PEER Report 2013/07 Tables 3.1 to 3.4, PDF sha256 6d9472acbda2805a01a5999d2294225c2f035e8f5d551db2e8b9441109c3981c; errata of 10 July 2013 sha256 df4d4917691d82971b6af82f0c4154e483c8ad0adee684b8b7d662bb2daeff05) were double-entered and compared with the workbook, which differs from them in 242 of 792 comparable cells: the report is a superseded version. The witness tables are not written to the registry or the repository; this count is their only record. The printed header carries the duplicate label s2 (sigma2 and sigma2 Japan), kept as read. The errata of 10 July 2013 (Eq. 3.11 and 3.12, p.75, Table A.1 last row Wn at T=10 s = 0.000) do not touch the written sheet.
- Double-entry compare (1196 cells in all):
  - cy14.coeffs: 26 rows x 46 columns = 1196 cells, A and B agree cell by cell (write_table.py --compare and the write itself, 0 differing cells). Original B source line: `PEER NGA-West2 GMPE spreadsheet NGAW2_GMPE_Spreadsheets_v5.7_041415_ProtectedLocked.xlsm (developers' dataset linked from peer.berkeley.edu/research/nga-west-2/final-products), sheet CY14_Coeffs`
- write_table.py requires byte-identical `# source:` lines in A and B and the two calls had worded them differently. Cell comparison was done first on the unmodified A and B files (conductor ruling 2026-12-05: all agree cell by cell). Then, in scratch copies of B (conductor/normalized/), only the `# source:` line was replaced by A's line; no data cell and no other header line was touched. The written file is the unmodified A transcription (for cb14.table3_4, B is the conductor's erratum-applied copy). Original B source lines verbatim are listed under each table. Transcriber slips reported by the conductor: both independent calls saw each other's filenames in a directory listing but opened nothing, so independence of the two readings holds. Captions in the registry quotes were re-read on 2026-12-05 from the PDF text layers (hashes re-verified). Written only through scripts/write_table.py; sha256 values are in docs/decisions/write_table.log.

## 2026-12-02 ASK14 (Abrahamson, Silva, Kamai 2014): developers' workbook: coefficient tables written to the registry
- Registry: container [ask14] with leaves ask14.coeffs; all VERIFIED, method tabulated, band 0.0 published.
- Source: PEER NGA-West2 GMPE spreadsheet NGAW2_GMPE_Spreadsheets_v5.7_041415_ProtectedLocked.xlsm, sha256 05c1346e3c422a9e48bf249cd2022b5ad12d2b987df71b383d247f2c83b0c74b, https://apps.peer.berkeley.edu/publications/ngawest2_files/NGAW2_GMPE_Spreadsheets_v5.7_041415_ProtectedLocked.xlsm, sheet ASK14_Coeffs; double entry by calls ask14-wbA and ask14-wbB (read 2026-12-05, cached values, no recomputation). Registered as ask14.coeffs (method tabulated, PGA=0, PGV=-1). Verbatim quote: the sheet's A1 label.
- Version note: cell A1 reads 'ABRAHAMSON - SILVA - KAMAI NGA-WEST2 MODEL COEFFICIENTS [ASK14] (EQS 2014) & Dec13 Revisions (Kamai, pers. comm.):'. No numeric cell is stored as text and there are no formula cells. Witness only (not registered): the PEER 2013 report tables of ASK14 (PEER Report No. 2013/04 Tables 5.2, 5.3(a), 5.3(b), 5.3(c), 5.4, 5.5 and 7.1, with the 2013-06-04 erratum a46 at T=0.2 s: 0.03 to -0.03 applied; report PDF sha256 84f2ee74ec95a69e49af561d200816c4314f0bd67cd21ce112bfc6096dba8dc8) were also transcribed double entry (two independent calls, cell by cell agreement) but are superseded versions of the final Earthquake Spectra model, so they are kept as witnesses in the scratchpad transcriptions and not written to the registry. Round-1 oracle against pygmm over ASK14, BSSA14 and CB14: 850 of 7,395 cells differ, 211 unexplained and systematic (BSSA14 delta_phi_V in all 107 rows and f4 in 85 rows; ASK14 a5, c4, a1, a3, a6, a8 and others; CB14 c0 and c6, where pygmm's own file header says 'with updates to c0-c6').
- Double-entry compare (1104 cells in all):
  - ask14.coeffs: 24 rows x 46 columns = 1104 cells, A and B agree cell by cell (write_table.py --compare and the write itself, 0 differing cells). Original B source line: `PEER NGA-West2 GMPE spreadsheet NGAW2_GMPE_Spreadsheets_v5.7_041415_ProtectedLocked.xlsm (developers' dataset, https://apps.peer.berkeley.edu/publications/ngawest2_files/)`
- write_table.py requires byte-identical `# source:` lines in A and B and the two calls had worded them differently. Cell comparison was done first on the unmodified A and B files (conductor ruling 2026-12-05: all agree cell by cell). Then, in scratch copies of B (conductor/normalized/), only the `# source:` line was replaced by A's line; no data cell and no other header line was touched. The written file is the unmodified A transcription (for cb14.table3_4, B is the conductor's erratum-applied copy). Original B source lines verbatim are listed under each table. Transcriber slips reported by the conductor: both independent calls saw each other's filenames in a directory listing but opened nothing, so independence of the two readings holds. Captions in the registry quotes were re-read on 2026-12-05 from the PDF text layers (hashes re-verified). Written only through scripts/write_table.py; sha256 values are in docs/decisions/write_table.log.

## 2026-12-02 BSSA14 (Boore, Stewart, Seyhan, Atkinson 2014): developers' workbook: coefficient tables written to the registry
- Registry: container [bssa14] with leaves bssa14.coeffs; all VERIFIED, method tabulated, band 0.0 published.
- Source: PEER NGA-West2 GMPE spreadsheet NGAW2_GMPE_Spreadsheets_v5.7_041415_ProtectedLocked.xlsm, sha256 05c1346e3c422a9e48bf249cd2022b5ad12d2b987df71b383d247f2c83b0c74b, https://apps.peer.berkeley.edu/publications/ngawest2_files/NGAW2_GMPE_Spreadsheets_v5.7_041415_ProtectedLocked.xlsm, sheet BSSA14_Coeffs; double entry by calls bssa14-wbA and bssa14-wbB (read 2026-12-05, cached values, no recomputation). Registered as bssa14.coeffs (method tabulated, PGA=0, PGV=-1). Verbatim quote: the sheet's A1 label.
- Version note: cell A1 reads 'BOORE - STEWART - SEYHAN - ATKINSON - NGA-WEST2 MODEL COEFFICIENTS [BSSA14] (EQS 2013) & sigma updates:'. The sheet stores 253 data cells as text strings (columns B-I and M-O, converted to float). The label f1 appears twice (columns V and AH): call A named the second f1_2 and call B f1_dup2; the compare checks cells, not names, and call A's names are stored. Witness only (not registered): the PEER 2013 report tables of BSSA14 (PEER Report 2013/05 appendix tables coeff_1, coeff_2 (with the July 10 2013 erratum 'Updated Coefficients': all 107 c and 107 Vc cells replaced) and aleatory, 107 rows each; report PDF sha256 c22c5ac1148279c0b5cf0820ef82c85e386ffc506a0237e39e6e690357bb114b) were also transcribed double entry (two independent calls, cell by cell agreement) but are superseded versions of the final Earthquake Spectra model, so they are kept as witnesses in the scratchpad transcriptions and not written to the registry. Round-1 oracle against pygmm over ASK14, BSSA14 and CB14: 850 of 7,395 cells differ, 211 unexplained and systematic (BSSA14 delta_phi_V in all 107 rows and f4 in 85 rows; ASK14 a5, c4, a1, a3, a6, a8 and others; CB14 c0 and c6, where pygmm's own file header says 'with updates to c0-c6').
- Double-entry compare (851 cells in all):
  - bssa14.coeffs: 23 rows x 37 columns = 851 cells, A and B agree cell by cell (write_table.py --compare and the write itself, 0 differing cells). Original B source line: `PEER NGA-West2 GMPE spreadsheet NGAW2_GMPE_Spreadsheets_v5.7_041415_ProtectedLocked.xlsm (developers' dataset, https://apps.peer.berkeley.edu/publications/ngawest2_files/)`
- write_table.py requires byte-identical `# source:` lines in A and B and the two calls had worded them differently. Cell comparison was done first on the unmodified A and B files (conductor ruling 2026-12-05: all agree cell by cell). Then, in scratch copies of B (conductor/normalized/), only the `# source:` line was replaced by A's line; no data cell and no other header line was touched. The written file is the unmodified A transcription (for cb14.table3_4, B is the conductor's erratum-applied copy). Original B source lines verbatim are listed under each table. Transcriber slips reported by the conductor: both independent calls saw each other's filenames in a directory listing but opened nothing, so independence of the two readings holds. Captions in the registry quotes were re-read on 2026-12-05 from the PDF text layers (hashes re-verified). Written only through scripts/write_table.py; sha256 values are in docs/decisions/write_table.log.

## 2026-12-02 CB14 (Campbell, Bozorgnia 2014): developers' workbook: coefficient tables written to the registry
- Registry: container [cb14] with leaves cb14.coeffs; all VERIFIED, method tabulated, band 0.0 published.
- Source: PEER NGA-West2 GMPE spreadsheet NGAW2_GMPE_Spreadsheets_v5.7_041415_ProtectedLocked.xlsm, sha256 05c1346e3c422a9e48bf249cd2022b5ad12d2b987df71b383d247f2c83b0c74b, https://apps.peer.berkeley.edu/publications/ngawest2_files/NGAW2_GMPE_Spreadsheets_v5.7_041415_ProtectedLocked.xlsm, sheet CB14_Coeffs; double entry by calls cb14-wbA and cb14-wbB (read 2026-12-05, cached values, no recomputation). Registered as cb14.coeffs (method tabulated, PGA=0, PGV=-1). Verbatim quote: the sheet's A1 label.
- Version note: cell A1 reads 'CAMPBELL-BOZORGNIA NGA-WEST2 MODEL COEFFICIENTS [CB14] (EQS 2013) & c0-c6 updates:'. The sheet codes PGA as 1E-3 (cell A26); converted to 0 (PGV is -1 in the sheet). Witness only (not registered): the PEER 2013 report tables of CB14 (PEER Report 2013/06 Tables 3.1 to 3.4, with the 2013-07-15 erratum on Table 3.4 (columns phi_c and sigma_ARB deleted, rho column replaced) applied; report PDF sha256 047ad1d51bf76e9a8712805ecb37a6ac1d359fcf335d5671960bc96d278daf7f, errata sha256 758432677f736e55da189097c4ec22a80e4ed7a77e31796a6f510e5a7417d608) were also transcribed double entry (two independent calls, cell by cell agreement) but are superseded versions of the final Earthquake Spectra model, so they are kept as witnesses in the scratchpad transcriptions and not written to the registry. Round-1 oracle against pygmm over ASK14, BSSA14 and CB14: 850 of 7,395 cells differ, 211 unexplained and systematic (BSSA14 delta_phi_V in all 107 rows and f4 in 85 rows; ASK14 a5, c4, a1, a3, a6, a8 and others; CB14 c0 and c6, where pygmm's own file header says 'with updates to c0-c6').
- Double-entry compare (1012 cells in all):
  - cb14.coeffs: 23 rows x 44 columns = 1012 cells, A and B agree cell by cell (write_table.py --compare and the write itself, 0 differing cells). Original B source line: `PEER NGA-West2 GMPE spreadsheet NGAW2_GMPE_Spreadsheets_v5.7_041415_ProtectedLocked.xlsm (developers' dataset, https://apps.peer.berkeley.edu/publications/ngawest2_files/)`
- write_table.py requires byte-identical `# source:` lines in A and B and the two calls had worded them differently. Cell comparison was done first on the unmodified A and B files (conductor ruling 2026-12-05: all agree cell by cell). Then, in scratch copies of B (conductor/normalized/), only the `# source:` line was replaced by A's line; no data cell and no other header line was touched. The written file is the unmodified A transcription (for cb14.table3_4, B is the conductor's erratum-applied copy). Original B source lines verbatim are listed under each table. Transcriber slips reported by the conductor: both independent calls saw each other's filenames in a directory listing but opened nothing, so independence of the two readings holds. Captions in the registry quotes were re-read on 2026-12-05 from the PDF text layers (hashes re-verified). Written only through scripts/write_table.py; sha256 values are in docs/decisions/write_table.log.

## 2026-12-07 CY14: column header repaired (cy14.coeffs)
- The stored `# columns:` line listed 47 names for 46 data columns because the sheet label 's2,JP' (sigma2 Japan) was split at its comma (a second 's2' and a stray 'JP'). Repaired through write_table.py with reason "repair malformed column header: s2,JP split at comma (47 names for 46 columns); cells unchanged": the pair became one name `s2JP` (the name call B used), header line only.
- Cells verified byte-identical before and after (26 data rows compared line by line; only the `# columns:` line differs). sha256 0c621703636d37390f61bc46d08cb584acd9c9696e3e499034069ca6801991f0 -> 85caf17bc6f7e78fd26256f69de0a8022ab3ba68c7cf92b87932e78c5ded0939 (also in docs/decisions/write_table.log). The 46 names now equal call B's names one for one.
- Audit of every registered table: ask14.coeffs 46/46, bssa14.coeffs 37/37 (second f1 is f1_2, kept), cb14.coeffs 44/44, i14.table2_1 and 2_2 9/9, all names unique; cy14 was the only mismatch. A test now enforces this for every file under references/data/.

## 2026-12-08 ask14: registry leaves ask14.constants, ask14.validity
- ask14.constants: 1 row(s) x 73 columns, A and second file agree cell by cell. Original second-file source line identical to A. Stored file is the unmodified A file (ask14.constants.A.csv); second file read: ask14.constants.C.csv.
- ask14.validity: 1 row(s) x 10 columns, A and second file agree cell by cell. Original second-file source line identical to A. Stored file is the unmodified A file (ask14.validity.A.csv); second file read: ask14.validity.B.csv.
- Notes recorded in the registry: workbook sha256 05c1346e3c422a9e48bf249cd2022b5ad12d2b987df71b383d247f2c83b0c74b; Rulings: D7 (the workbook wins for constants, except i14), D8 (own-paper input-estimation relations are included), D9 (signed coefficient convention), D10 (validity stores only stated applicability limits; data ranges and report differences go in notes).

## 2026-12-08 cb14: registry leaves cb14.constants, cb14.validity
- cb14.constants: 1 row(s) x 63 columns, A and second file agree cell by cell. Original second-file source line identical to A. Stored file is the unmodified A file (cb14.constants.A2.csv); second file read: cb14.constants.B2.csv.
- cb14.validity: 1 row(s) x 10 columns, A and second file agree cell by cell. Original second-file source line identical to A. Stored file is the unmodified A file (cb14.validity.A.csv); second file read: cb14.validity.B.csv.
- Notes recorded in the registry: workbook sha256 05c1346e3c422a9e48bf249cd2022b5ad12d2b987df71b383d247f2c83b0c74b; Rulings: D7 (the workbook wins for constants, except i14), D8 (own-paper input-estimation relations are included), D9 (signed coefficient convention), D10 (validity stores only stated applicability limits; data ranges and report differences go in notes).

## 2026-12-08 cy14: registry leaves cy14.constants, cy14.validity
- cy14.constants: 1 row(s) x 42 columns, A and second file agree cell by cell. Original second-file source line identical to A. Stored file is the unmodified A file (cy14.constants.A.csv); second file read: cy14.constants.B.csv.
- cy14.validity: 1 row(s) x 10 columns, A and second file agree cell by cell. Original second-file source line identical to A. Stored file is the unmodified A file (cy14.validity.A.csv); second file read: cy14.validity.B.csv.
- Notes recorded in the registry: workbook sha256 05c1346e3c422a9e48bf249cd2022b5ad12d2b987df71b383d247f2c83b0c74b; Rulings: D7 (the workbook wins for constants, except i14), D8 (own-paper input-estimation relations are included), D9 (signed coefficient convention), D10 (validity stores only stated applicability limits; data ranges and report differences go in notes).

## 2026-12-08 bssa14: registry leaves bssa14.constants, bssa14.validity
- bssa14.constants: 1 row(s) x 24 columns, A and second file agree cell by cell. Original second-file source line identical to A. Stored file is the unmodified A file (bssa14.constants.A.csv); second file read: bssa14.constants.B.csv.
- bssa14.validity: 1 row(s) x 10 columns, A and second file agree cell by cell. Original second-file source line identical to A. Stored file is the unmodified A file (bssa14.validity.A.csv); second file read: bssa14.validity.B.csv.
- Notes recorded in the registry: workbook sha256 05c1346e3c422a9e48bf249cd2022b5ad12d2b987df71b383d247f2c83b0c74b; Rulings: D7 (the workbook wins for constants, except i14), D8 (own-paper input-estimation relations are included), D9 (signed coefficient convention), D10 (validity stores only stated applicability limits; data ranges and report differences go in notes).

## 2026-12-08 i14: registry leaves i14.constants, i14.validity
- i14.constants: 1 row(s) x 12 columns, A and second file agree cell by cell. Original second-file source line identical to A. Stored file is the unmodified A file (i14.constants.A.csv); second file read: i14.constants.B.csv.
- i14.validity: 1 row(s) x 10 columns, A and second file agree cell by cell. Original second-file source line identical to A. Stored file is the unmodified A file (i14.validity.A.csv); second file read: i14.validity.B.csv.
- Notes recorded in the registry: workbook sha256 05c1346e3c422a9e48bf249cd2022b5ad12d2b987df71b383d247f2c83b0c74b; Rulings: D7 (the workbook wins for constants, except i14), D8 (own-paper input-estimation relations are included), D9 (signed coefficient convention), D10 (validity stores only stated applicability limits; data ranges and report differences go in notes).

## 2026-12-08 wells_coppersmith1994: registry leaves wells_coppersmith1994
- wells_coppersmith1994: 64 row(s) x 12 columns, A and second file agree cell by cell. Original second-file source line verbatim: `Wells and Coppersmith 1994, New empirical relationships among magnitude, rupture length, rupture width, rupture area, and surface displacement, BSSA 84(4):974-1002, https://www.resolutionmineeis.us/sites/default/files/references/wells-coppersmith-1994.pdf (sha256 37e8030dc052b2ea3d7c16d4e1296465827b16c4e38b9004f5e388a6128bf10e)` (normalized to A in a scratch copy; data cells untouched). Stored file is the unmodified A file (wells_coppersmith1994.table_S1.A.csv); second file read: wells_coppersmith1994.table_S1.B.csv.
- Notes recorded in the registry: workbook sha256 05c1346e3c422a9e48bf249cd2022b5ad12d2b987df71b383d247f2c83b0c74b; Rulings: D7 (the workbook wins for constants, except i14), D8 (own-paper input-estimation relations are included), D9 (signed coefficient convention), D10 (validity stores only stated applicability limits; data ranges and report differences go in notes).

## 2026-12-08 GMM verification chain (summary)
- The PEER 2013 report versions of ask14, bssa14 and cb14 are superseded witnesses: a comparison against pygmm showed 850 of 7,395 cells differ (211 unexplained and systematic). The registered coefficients are the developers' workbook sheets (v5.7, sha256 05c1346e3c422a9e48bf249cd2022b5ad12d2b987df71b383d247f2c83b0c74b). With the workbook versions only 4 BSSA14 f4 cells differ from pygmm, and there the workbook equals the printed PEER table while pygmm is the odd one out: workbook f4 -0.1963, -0.2287, -0.1704, -0.0679 at 0.05, 0.075, 0.5 and 1.5 s against pygmm -0.192, -0.235, -0.175, -0.062.
- i14 (report 2013/08) matches pygmm in all 352 cells and cy14 (workbook) in 1169 of 1170 (one rounding-level cell), so those two are final as registered.
- Each model key now has coefficient, constants and validity leaves (i14: table2_1, table2_2, constants, validity); wells_coppersmith1994 is filled in place as a whole-key leaf.
- ngaw2_developer_checks stays UNVERIFIED: no open check values exist.

## 2026-12-09 leonard2010: registry leaves leonard2010
- leonard2010: 37 row(s) x 12 columns, A and second file agree cell by cell. Original second-file source line verbatim: `Leonard, M., 2010, Earthquake Fault Scaling: Self-Consistent Relating of Rupture Length, Width, Average Displacement, and Moment Release, BSSA 100(5A), 1971-1988, doi 10.1785/0120090189; host https://www.eskom.co.za/wp-content/uploads/2026/10/5.14.158-leonard-2010.pdf (sha256 82073334c9da1e737b80abb7b8b5246a33df7a29df3da0bff7d90e71e1c142c7)` (normalized to A in a scratch copy; data cells untouched). Stored file is the unmodified A file (leonard2010.table_S1.A.csv); second file read: leonard2010.table_S1.B.csv.

## 2026-12-09 baker_jayaram2008: registry leaves baker_jayaram2008
- baker_jayaram2008: 1 row(s) x 40 columns, A and second file agree cell by cell. Original second-file source line verbatim: `Correlation of Spectral Acceleration Values from NGA Ground Motion Models, Earthquake Spectra 24(1), 2008, https://www.jackwbaker.com/Publications/Baker_Jayaram_(2008)_Correlations,_EQ_Spectra.pdf` (normalized to A in a scratch copy; data cells untouched). Stored file is the unmodified A file (baker_jayaram2008.constants.A.csv); second file read: baker_jayaram2008.constants.B.csv.

## 2026-12-09 kaklamanos2011: registry leaves kaklamanos2011.estimation, kaklamanos2011.rake_windows, kaklamanos2011.distance_conventions
- kaklamanos2011.estimation: 1 row(s) x 41 columns, A and second file agree cell by cell. Original second-file source line verbatim: `Estimating Unknown Input Parameters when Implementing the NGA Ground-Motion Prediction Equations in Engineering Practice, Earthquake Spectra 27(4), 2011, https://web.archive.org/web/2023/https://w.daveboore.com/pubs_online/kaklamanos_etal_2011eqs_nga_input_parameters.pdf (pdf sha256 38c321ac851688026d59e9cb6d8d1f8a54fcd032233df2c183f5915d6e049ba4, own computation)` (normalized to A in a scratch copy; data cells untouched). Stored file is the unmodified A file (kaklamanos2011.constants.A.csv); second file read: kaklamanos2011.constants.B.csv.
- kaklamanos2011.rake_windows: 5 row(s) x 20 columns, A and second file agree cell by cell. Original second-file source line verbatim: `Estimating Unknown Input Parameters when Implementing the NGA Ground-Motion Prediction Equations in Engineering Practice, Earthquake Spectra 27(4), 2011, https://web.archive.org/web/2023/https://w.daveboore.com/pubs_online/kaklamanos_etal_2011eqs_nga_input_parameters.pdf (pdf sha256 38c321ac851688026d59e9cb6d8d1f8a54fcd032233df2c183f5915d6e049ba4, own computation)` (normalized to A in a scratch copy; data cells untouched). Stored file is the unmodified A file (kaklamanos2011.table2.A.csv); second file read: kaklamanos2011.table2.B.csv.
- kaklamanos2011.distance_conventions: scalar leaf (value 1.0, band_kind defined, method tabulated), not from write_table; quote verbatim from the equations notes of calls A and B, printed p.1224. See the leaf notes for the contract note (contract lists it as derived).

## 2026-12-09 Derive-and-check and benchmark keys still to do
- Derivable under gates.md rule 1 (derive and check; no transcription): nigam_jennings1969, newmark1959, boore2010_rotd, arias1970, trifunac_brady1975, konno_ohmachi1998, hanks_kanamori1979, youngs_coppersmith1985, cornell1968_closed_form, lin2013_exact_cs, cartwright_lh1956, rezaeian_adk2008. The seed citation for lin2013_exact_cs is wrong: the paper is Lin, Harmsen, Baker and Luco, BSSA 103(2A), 1103-1116.
- PSHA benchmark and stochastic tables, still to transcribe: thomas2010_peer_psha (Set 1 only), hale2018_peer_psha, boore2003_smsim, boore_joyner1997, rezaeian_adk2010, baker2011_cms, jayaram2011_selection, baker_lee2018.
- asce7_22_ch11: paywalled, blocked.
- ngaw2_developer_checks stays UNVERIFIED (no open check values exist).
