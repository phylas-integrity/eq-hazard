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

## 2026-12-11 boore2003_smsim: split into leaves fc_constant, rms_duration_n, rms_duration_alpha, window_eps, window_eta, window_f_tgm, table3_as00, table4_as00 (all VERIFIED, tabulated)
- Source: Boore (2003), Pure Appl. Geophys. 160, 635-676, read from the author's page http://www.daveboore.com/pubs_online/boore_stochastic_method_pageoph.pdf (PDF sha256 34bd00ab37293b59d2b98feee7dc0eab61e055fe46a9f2d4ee0de03954b8473b). A second host copy (basin.earth.ncu.edu.tw course folder, sha256 753617b4bd5c9b1a6efd75be4208f3d838543b2f160302931647bec13dd190f2) has identical extracted text and pixel-identical renders of printed pp. 641 and 654. Every number was read from the rendered page images (the text layer garbles signs and symbols: Table 3 columns are misaligned in it, eq (38) T_o and eq (38) f_r are lost).
- Scalars (single reader, rendered pages): fc_constant = 4.9e6 (eq 4, p. 640), rms_duration_n = 3 and rms_duration_alpha = 1/3 stored as float(1/3) (eq 38 and the next sentence, p. 659), window_eps = 0.2, window_eta = 0.05 (text after eq 28, p. 655), window_f_tgm = 2.0 (eq 28 and next text, p. 655). Eq (29), which prints the prefactor 2, is not a leaf (R26; see cartwright_lh1956).
- Tables (double entry, calls boore2003_smsim.table3_as00-A/-B and boore2003_smsim.table4_as00-A/-B, each a fresh read of the rendered page): table3_as00 7 rows x 3 columns (21 cells), table4_as00 1 row x 15 columns (15 cells); both agree cell by cell; written through scripts/write_table.py. Layout of table3_as00 is the one documented in stochastic/source_spectrum.py (columns intercept,slope,m_ref; rows 0-2 high branch, 3-5 low branch, row 6 branch magnitude 2.4). Column names of table4_as00 equal stochastic/boore_point.py TABLE4_KEYS in order; R1 = 40 and p1 = 0.5 are read off the printed spreading form (1/r below 40 km, (1/40)(40/r)^0.5 above).
- Observation, not corrected: in Table 3 AS00 the high branch gives log fa = 0.991 and log fb = 1.431 at M = 2.4 while the low branch gives 1.431 for both, so fa jumps across the branch although the dagger footnote says the magnitude is the point where fa = fb; fb and log eps are continuous to the printed digits. The code follows the printed table.
- The contract's leaf list is complete. No moment-magnitude leaf (DECISIONS-08 D4). Consumers: `reference("boore2003_smsim.table4_as00").value` loads as a 1-D array of 15 numbers (np.loadtxt of one row); wrap with np.atleast_2d and zip with TABLE4_KEYS.

## 2026-12-11 boore_joyner1997: split into leaves generic_rock and vs30 (both VERIFIED, tabulated)
- Source: Boore and Joyner (1997), BSSA 87(2), 327-341, read from the author's page http://daveboore.com/pubs_online/1997bssa_generic_rock_amps.pdf (PDF sha256 8016d2d5d1b240dc537168514ac8c0a996550dc7fdb3eb7f3b00f3024cf47693, scan; rendered page images only, the OCR layer is not used).
- generic_rock: Table 3 'Node Points of Amplification for Generic Rock Site', printed p. 335, 11 rows x 2 columns (frequency in Hz, amplification), double entry by calls boore_joyner1997.generic_rock-A and -B (22 cells, agree cell by cell), written through scripts/write_table.py. Interpolation per the table footnote: linear in log frequency versus log amplification.
- vs30: 620 m/s, printed in the Table 3 title and in the abstract (p. 327; the borehole average is 618 m/s, the recommended value 620 m/s). Tabulated scalar, single reader.
- Consumer alignment (same commit): `stochastic/site_amp.py generic_rock_from_reference` now reads `boore_joyner1997.generic_rock` (it read the former whole key `boore_joyner1997`, which is now a container), and `tests/unit/stochastic/test_site_amp.py` asserts that key. The V30 leaf is `boore_joyner1997.vs30`, the name `tests/validation/stochastic/test_bias_vs_gmm.py` already uses.

## 2026-12-11 rezaeian_adk2010: predictive table written to the registry (6 rows x 25 columns, VERIFIED, tabulated)
- Source: PEER Report 2010/02 (Rezaeian and Der Kiureghian), the open report that accompanies EESD 39(10), 1155-1180 (2010); read from https://peer.berkeley.edu/sites/default/files/web_peer10_02_sanaz_rezaeian_and_armen_der_kiureghian.pdf (PDF sha256 ed0a9a6525ae39794ad4e6e786d86610d86133de1201e231bbe00d9b8a29072a), rendered pages only (the text layer drops Greek symbols). The journal article itself was not read (paywalled, no open copy found).
- Content: Table 4.3 (sample mean, standard deviation), Table 4.4 (families, bounds), Table 4.5 (beta, tau, sigma), Table 4.9 (correlation), eq (4.13) constants, the normalizers of eqs (4.19), (4.20); column names equal `stochastic/rdk/predictive.py COLUMNS`. Double entry by calls rezaeian_adk2010-A and -B (150 cells, agree cell by cell), written through scripts/write_table.py; call A's file was typed after B's report was visible (disclosed in the leaf notes; A's values are from its own earlier reading of the same pages).
- Independent cross-checks of the stored numbers: sqrt(tau^2 + sigma^2) equals Table 4.8 Random-Effects in all rows to rounding; midpoints of Table 4.6 intervals equal beta1..beta4 in 23 of 24 cells (the exception, beta_6,2 = 0.905 against interval midpoint 0.903, is inside the report and recorded as printed); eq (4.13) integrates to 0.99997; Table 4.9 is positive definite. Eq (2.28) (high-pass) is a defining equation without constants (printed p. 32).
- Consumer note: `load_predictive_table()` now succeeds (the unit test suppressed UnverifiedReference). `reference("rezaeian_adk2010").value` is a (6, 25) float array, hi = inf for the unbounded rows.

## 2026-12-11 rezaeian_adk2008: split into leaves model (derived), fraction_lo, fraction_mid, fraction_hi (VERIFIED)
- Source: PEER Report 2010/02 (sha256 ed0a9a6525ae39794ad4e6e786d86610d86133de1201e231bbe00d9b8a29072a), chapter 2 (eqs 2.10 to 2.14, pp. 24 to 26) and chapter 4 (eqs 4.3 to 4.6, p. 72); rendered pages. The EESD 2008 paper was not read (paywalled); the report reproduces its model.
- model = 1.0 (derived): E[x^2]/q^2 = 1 from the printed definitions (2.13), (2.14); the test re-derives it with SymPy and never reads the stored number.
- fraction_lo, fraction_mid, fraction_hi = 0.05, 0.45, 0.95: the 5%, 45%, 95% levels of expected Arias intensity that define D5-95 and t_mid (p. 72), band_kind defined.

## 2026-12-11 cartwright_lh1956: BLOCKED (left UNVERIFIED)
- Primary source Cartwright and Longuet-Higgins (1956), Proc. R. Soc. Lond. A 237, 212-232, doi 10.1098/rspa.1956.0173: royalsocietypublishing.org returns HTTP 403 to both curl and WebFetch (pdf, epdf, landing page); Semantic Scholar 403. The only open-looking copies (scispace.com, scribd.com) are unofficial third-party uploads and were not used. Eq (6.8) therefore could not be read. Boore (2003) eq (29) quotes it with a misprinted prefactor 2 (contract R26) and is not a substitute for the primary source.

## 2026-12-11 Phase 03 oracle differences (pygmm 0.9.1, grid 4.1; `tests/validation/gmm/test_pygmm_oracle.py`)

Oracle agreement only (rule 4); pygmm is not a reference. On the 4.1 grid (7 magnitudes, 8 Rrup, Vs30 270 and 760, PGA
and SA at 0.2, 1, 3 s, vertical strike-slip and 45 degree reverse with footwall and hanging-wall sites, z1.0 and z2.5
explicit and None) ln Y and sigma agree within `roundoff_atol(16 n_terms + 64, sum|terms|)` for CB14 and I14 at every
point, for ASK14, BSSA14 and CY14 except the explained groups below. Sigma agrees everywhere. Each cause has a
confirming test `test_explained_<cause>` that removes it and then agrees within the same bound.

- `pygmm_hanging_wall_flag` (ASK14 and CY14). pygmm's scenario carries the hanging-wall indicator as an input
  (`on_hanging_wall`, default False); ASK14 report 2013/04 eq. 4.10, the CY14 report and the workbooks define F_HW = 1 for
  Rx >= 0. With the default flag pygmm
  returns the footwall value at hanging-wall sites; passing `on_hanging_wall = (Rx >= 0)` gives agreement at round-off, and
  for ASK14 the default-flag value equals our model with the hanging-wall term switched off (dip 90). Region: ASK14 and
  CY14, reverse hanging-wall geometry (ASK14 every IM; CY14 every IM, together with its Z1 cause at T = 1 and 3 s).
  Our implementation follows the reports and the workbooks (the flag is derived from Rx, not an input).
- `bssa14_table_digits`. pygmm's BSSA14 coefficient columns carry more digits than the registry table (differences up to
  8.1e-5 in ln Y at SA 0.2, 1 and 3 s; none at PGA). Replacing our table columns by pygmm's published columns (matched by
  name, the cell list is logged by `test_table_vs_pygmm.py`) gives agreement at round-off. Region: BSSA14, every
  geometry, SA periods 0.2, 1, 3 s.
- `cy14_z1_reference`. The whole CY14 difference is the basin term phi5 (1 - exp(-dZ1 / phi6)): pygmm's reference
  depth Z1ref(Vs30) differs from the model's by a constant offset of a fraction of a metre at a given Vs30 (implied from
  the two outputs, independent of magnitude, distance and period to round-off). Evaluating our model with Z1.0 moved by
  that offset gives agreement at round-off at every strike-slip grid point for T = 1 and 3 s. The implied offset is about a third of a metre
  (Vs30 270 m/s), about 7e-4 of the reference depth. Region: CY14, every geometry, T = 1 and 3 s (no difference at PGA and
  0.2 s). The CY14 coefficient table cells equal pygmm's exactly (digits and values).

The 4.2 test (`test_pygmm_interpolated`) compares our model at the geometric-mean periods with the test's own ln-ln
interpolation of our tabulated values (to round-off); pygmm's value at those periods is only logged to
`artifacts/gmm/pygmm_interp_<k>.csv`.

- `cy14_table_digits` (cell comparison, `tests/validation/gmm/test_table_vs_pygmm.py`). The PGV row of the CY14 table
  has sigma_2 = 0.36292 (developers' workbook) where pygmm carries 0.3629 (four digits, difference 2e-5). It is the only
  CY14 cell beyond the printed digits; PGV is not predicted by any model here (see BLOCKERS: no velocity path), so no grid
  point sees it.
- `bssa14_table_digits`, cells: besides the extra digits (85 cells within half a unit of our printed digit), five `f4` cells
  differ by more than that (T = 0.03: -0.1549 vs -0.15485; 0.05: -0.1963 vs -0.192; 0.075: -0.2287 vs -0.235; 0.5: -0.1704
  vs -0.175; 1.5: -0.0679 vs -0.062). The registry value is the workbook v5.7 value (D7); pygmm's differ, so these cells are
  a version or typing difference of pygmm's table. They are listed exactly (`EXPLAINED_CELLS`) and logged to
  `artifacts/gmm/table_vs_pygmm_bssa14.csv`; the grid IM periods (PGA, 0.2, 1, 3 s) do not interpolate across these
  rows except through the shared log-period weights, and the injection test replaces them all.
- ASK14 table: five cells (a1 at 1.5, 3 and 10 s, a6 and a8 at 10 s) differ from pygmm only by floating-point
  representation noise in the stored cell text (0.6649999999999999 for 0.665); a stored-file observation, not a value
  difference (classified `noise`, bound `roundoff_atol(2, |c|)`).

### Phase 03 diagnostics recorded by the oracle and AD work (2026-12-11)

- Rake windows. `ask14.constants` and `bssa14.constants` carry no rake windows, so ASK14 and BSSA14 classify the rake with
  `sin(rake) >= 1/2` (reverse) and `sin(rake) <= -1/2` (normal), equal to the closed windows 30 to 150 and -150 to -30 deg
  (ASK14 erratum 2013-06-04; BSSA14 through the BA08 row of Kaklamanos et al. 2011 Table 2). The oracle grid uses rakes 0
  and 90 deg, far from the window edges, so the classification is not exercised at a boundary. A rake window leaf in
  the constants would replace the sine rule (cross-file need, conductor).
- PGV. I14, CB14 and CY14 refuse the PGV row because `base.assemble_prediction` always applies the g shift
  (`ln_acceleration_shift("g", "m/s^2")`) and PGV is in cm/s, not g. The oracle grids therefore cover PGA and SA only.
  A velocity path in `gmm/base.py` and `core/units.py` is needed before any PGV oracle test (cross-file need, conductor).
- Summation. `mean_ln - shift` equals `sum_terms(terms, TERM_ORDER)` to round-off, not bitwise; the oracle tolerances use
  `scale = sum |terms|` and `n_ops = 16 n_terms + 64` from the test's call to `terms()` (for CB14 the terms include
  `f_pga_floor`, read from `terms()["f_pga_floor"]` like every other term).
- Developer checks (P03-C02). `ngaw2_developer_checks` is UNVERIFIED (no open check table; recalculating the locked
  workbook would give oracle outputs, not check values, R15), so `tests/validation/gmm/test_developer_checks.py` is
  `reference_blocked` and fails by design. Its band machinery (`_checks.py`) is exercised on verified data by
  `test_developer_check_machinery.py`.
- ASK14 stored table: five cells carry floating-point representation noise (see the oracle section above).

## 2026-12-11 nigam_jennings1969 (VERIFIED, method derived)

- Registry: `nigam_jennings1969`, status VERIFIED, method "derived", value 0.0 (convention: residual of the printed
  expressions against the independent exact step, below 1e-40; tests never read it), band 0.0.
- Source: Nigam and Jennings, BSSA 59(2), 909-922 (April 1969), CaltechAUTHORS copy
  https://authors.library.caltech.edu/records/4v0yw-dax32, file 909.full.pdf, sha256
  f9cfc94a0a2c2f6b6761079be36c4ce516b76f576343b368f1845098244db049 (14 pages, scanned image with an OCR layer).
- Locator: Eq. (1), (2) p.910; Eq. (4), (5a), (5b), (6a) p.911; Eqs (6b)-(6e) p.912 (matrices A, B); Eq. (7), (8) p.913.
- Read: the OCR text of Eqs (6d) and (6e) is garbled; PDF pages 3 and 4 were rendered at 130 dpi and the equations
  read from the image, term by term. The quote is a SymPy-parsable ASCII transcription (b = beta, w = omega, dt).
- Agreement with the contract: all eight elements agree with E6 of docs/design/phase-02.md (a11, a12, a21, a22, b11,
  b12, b21, b22), including the signs of the 2 b / (w^3 dt) and 1 / (w^2 dt) terms.
- Independent check: `tests/verification/im/test_reference_audit.py::test_nj_printed_equations_equal_exact_step`
  rebuilds the exact step for piecewise-linear input from the matrix exponential of the augmented system
  (x, x', 1, t) at 50 digits (6 (beta, w dt) points, beta 0 to 0.5, w dt 0.01 to 12); the parsed quote agrees to
  below 1e-40. The exact-step claim itself is stated on p.910 ("does not introduce numerical approximations in the
  integration other than those inherent in round-off").
- Consumers (P02-C01, P02-C02): the quote format is `name = expression;` with helper symbols d, E, S, C defined first;
  `sympy.sympify(..., locals={"b": beta, "w": omega, "dt": dt, ...})` evaluates it. Element names a11..b22 follow the
  paper: x_{i+1} = A x_i + B (a_i, a_{i+1}), x = (displacement, velocity).

## 2026-12-11 boore2010_rotd (VERIFIED, method tabulated, band_kind defined)

- Registry: `boore2010_rotd`, VERIFIED, method "tabulated" (printed definition), value 180.0, units "deg" (the
  rotation-angle period over which RotDnn is evaluated), band 0.0, band_kind "defined".
- Source: Boore, BSSA 100(4), 1830-1835 (2010), doi 10.1785/0120090400, author file
  https://w.daveboore.com/pubs_online/rotdxx_bssa_100.pdf (direct fetch failed with an SSL error; read from the
  Internet Archive snapshot https://web.archive.org/web/2023/https://w.daveboore.com/pubs_online/rotdxx_bssa_100.pdf,
  sha256 942f99943274fa8e6aa560c2cafcc27942283ba883a5ed1b7f03573e92b39afc, 6 pages).
- Locator: p.1830 (RotD50 / RotD100 sentence; Eq. (1); azimuth range 0 to one increment less than 180 deg; 180 deg
  periodicity), p.1831 (sorting, nnth fractile at each oscillator period). Rendered page 1830 read as an image.
- What the paper fixes: Eq. (1) a_ROT(t; theta) = a_1 cos(theta) + a_2 sin(theta) (matches E15); angle set 0 to
  strictly less than 180 deg (matches the [0, pi) grid of E15); RotDnn = nnth fractile of the sorted spectra over the
  angles at each period; RotD100 = spectral maximum over all angles. What it does not fix: the angle increment, and
  the interpolation rule for the fractile on a finite grid (R7: the `jnp.median` mean-of-two-middle-values rule is
  the library's choice, not the paper's).
- Consumer (P02-C05): the quote carries "RotD50" and "RotD100" (regex `RotD(\d+)` yields 50 and 100) and the span
  "0° to one rotation-angle increment less than 180°".

## 2026-12-11 trifunac_brady1975 (VERIFIED, method tabulated, band_kind defined)

- Registry: `trifunac_brady1975`, VERIFIED, method "tabulated" (printed definition), value 90.0, units "%" (retained
  fraction between the 5 and 95 per cent levels), band 0.0, band_kind "defined".
- Source: Trifunac and Brady, BSSA 65(3), 581-626 (June 1975), CaltechAUTHORS copy
  https://authors.library.caltech.edu/records/jadpx-amb93, file 581.full.pdf, sha256
  cb21848aac5ebfd8ec379d5871dd9bba7031289c1b37a65d1db2a737ce7667e7 (46 pages; text layer, pp.583 and 592 also read as
  rendered images).
- Locator: definition at the end of p.583 continuing on p.585 (Figure 1, p.583); restated with the explicit 5 and 95
  per cent levels on p.592.
- What it fixes: duration = time between the 5 per cent and 95 per cent levels of the running integral of the squared
  motion (90 per cent retained). Not fixed: interpolation of the running integral between samples (library E13 is its
  own PL convention); applies to a, v and d (library: a only). D5-75 has no source claim (R9).
- Consumer (P02-C06): the quote contains "5 per cent", "90 per cent" and "95 per cent"; regex `(\d+) per cent` then
  Decimal gives {5, 90, 95}, compared with the levels parsed from the name "D5-95" (5 and 95).

## 2026-12-11 hanks_kanamori1979 and youngs_coppersmith1985 split and verified (leaves .slope, .offset; .delta_m1, .delta_m2)
- hanks_kanamori1979.slope = 2/3, .offset = 10.7: HK79 eq. (7), printed p.2349 (abstract p.2348), M = 2/3 log M0 - 10.7, M0 in dyne cm. Read from the Caltech authors repository PDF (sha256 83c4a256...f800) and cross-read in a second copy (resolutionmineeis.us, sha256 5b030713...5a1). Eq. 7 is built from eq. 4 (log M0 = 1.5 Mw + 16.1), eq. 5 (16.1 +- 0.1) and eq. 6 (log M0 = 1.5 ML + 16.0); 10.7 x 1.5 = 16.05 is their midpoint (tested exactly).
- Resolved discrepancy (factor 10^0.05): YC85 eq. 4 (p.941) prints log M0 = c m + d with c = 1.5, d = 16.1 attributed to Hanks and Kanamori (1979). 16.1 is HK eq. 4/5; the moment magnitude M defined by HK eq. 7 has 16.05. Decision: the library uses HK eq. 7 only (DECISIONS-08 D4); YC85's c, d are not leaves. M0 at fixed M differs by 10^0.05 = 1.122; values compared with YC85's published moments or rates must allow it.
- youngs_coppersmith1985.delta_m1 = 1, .delta_m2 = 1/2: YC85 p.954, assumptions before eq. 16: (1) Delta m_c equals 1/2 magnitude unit, (2) m' = m^u - Delta m_c, (3) n(m^c) ~ n(m' - 1). Eq. 16 and 17 exponents (m^u - m^0 - 1/2, m^u - m^0 - 3/2) and the factor 1/2 in N(m^c) agree. Source is a third-party scan (resolutionmineeis.us, sha256 b17cdd21...3d09); no publisher copy was open. Mapping to the contract's E14: Delta2 = box width, Delta1 = offset below m_c at which the box density is matched.

## 2026-12-11 audit of the Phase 03 GMM reference items (aud-gmm)
- ngaw2_developer_checks stays UNVERIFIED. Searched again: the PEER NGA-West2 final-products page and database page (only the locked v5.7 calculator workbook), PEER reports 2013/04, 2013/05, 2013/07 (full-text search for check, test or example values: none), and the Gregor et al. 2014 comparison paper (Boore site; Tables 1 and 2 are applicability ranges and model parameters, the scenarios are shown as figures only). No open table of inputs and printed outputs exists; recalculating the workbook would give oracle outputs, not developer check values (R15). pygmm test data is not a primary source. No leaf written.
- ask14.constants: rake windows ARE stated. Report 2013/04 Table 3.1 (printed p.20): reverse faulting 30 to 150 deg; erratum of 2013-06-04: normal faulting -30 to -150 deg (printed table: -30 to -120). New columns appended to the leaf (now 77): rake_reverse_min = 30, rake_reverse_max = 150, rake_normal_min = -150, rake_normal_max = -30. End-point inclusion is not stated. The model module constant list (ask14.CONSTANTS, 73 names) and test_ask14 (73) must be updated by the owner of those files.
- bssa14.constants: rake windows are NOT stated. Report 2013/05 classifies fault type by P and T axis plunge (Table 2.2, printed p.10); Figure 2.4 only draws the Boore et al. 1997 rake boundaries for comparison. No column added.
- bssa14 f4 cells (T = 0.03, 0.05, 0.075, 0.5, 1.5 s): report appendix table (PDF pp.122-124, rendered images) prints -0.1549, -0.1963, -0.2287, -0.1704, -0.0679, equal to the workbook cells. pygmm differs; the registry is right, nothing changed.
- cy14 Z1 reference: report eq 2.1 prints 571 (eq 2.2: 412); the workbook VBA uses 570.94 (412.39). Z1ref(571) - Z1ref(570.94) = -0.332 m at Vs30 270 m/s, matching the oracle's implied offset; pygmm uses the report value. Both are primary; the registry keeps the workbook values (D7) and already stores the report values as z1_*_vcorner_est. The model's own Z1 default and centring use the workbook values.
- cy14 PGV s2 (0.36292): the CY14 report tables (3.2 to 3.4) list only periods 0.01 to 10 s, no PGA or PGV row, so the cell exists only in the workbook; pygmm's 0.3629 is a rounding. Nothing changed.
