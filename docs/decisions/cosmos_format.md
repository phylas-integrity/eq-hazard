# COSMOS v1.20 reader: layout facts, quotes and decisions (Phase 01, worker W6)

Owner: the Phase 01 COSMOS worker (`src/eqhazard/io/cosmos.py`, `tests/unit/io/test_cosmos.py`). Contract:
`docs/design/phase-01.md` section 3.2 and Appendix A (revised from the v1.20 specification).

## Sources read (mandatory first step, contract item 18)

- COSMOS Strong-Motion Data Format, Version 1.20, 8/15/2001, `https://scedc.caltech.edu/research-tools/cosmos_format_1_20.pdf`
  (downloaded 2026-12-07, 381,230 bytes). Read with `pdftotext -layout` and with the pages rendered to images
  (printed pages 2, 6 to 13 and 16: file structure, Figure 1, header descriptions, parameter tables, Tables 1, 2 and 11). The
  text layer of Figure 1 and of the parameter tables is column-shifted, so every column and code below was
  confirmed on the rendered page.
- CESMD "Formats of Data Files", `https://www.strongmotioncenter.org/NCESMD/reports/DataFormat.pdf` (one page, 2026-12-07).
  It says that CESMD distributes zipped text files in COSMOS and legacy formats and that the COSMOS format is the
  standard being adopted. It gives no column, code or example, so it adds no layout fact; the spec's own Figure 1 is
  the single worked example.

## Lines relied on (exact quotes, rendered pages; also in the `io/cosmos.py` module docstring)

| Id | Where in the spec | Quote |
|---|---|---|
| Q1 | page 2, "Data File Structure" | "a file contains a header and data for a single component of motion and for a single type of data (acceleration, velocity, displacement, etc.) (The component files can be easily concatenated to form traditional multi-component files, and some networks may take this step for convenience in distribution.)" |
| Q2 | page 8, text header, line 1 | "1 1-25 Type of physical parameter of the data that follows" ... "47-48 Number of lines in text header (including this one)." |
| Q3 | page 9, line 13 | "65-80 Value used in file to indicate a parameter or data value is unknown or not specified: 65-71, value for integers; 73-80, value for reals." Figure 1 line 13: "-999, -999.0" |
| Q4 | page 9, line 14 | "1 - 4 Number of values in Integer Header. 38-40 Number of lines of Integer Header values that follow. 57-80 Format by which the Integer Header values are written." |
| Q5 | page 9, line 25 | "1 - 4 Number of values in Real Header. 35-37 Number of lines of Real Header values that follow. 54-80 Format by which the Real Header values are written." |
| Q6 | page 9, line 43 | "1 - 4 Number of comment lines that follow, each starting with "\|"; may be zero." |
| Q7 | page 9, data section | "1 - 8 Number of data points following; 10-21 Physical parameter of the data. 35-38 Approximate length of record ... 52-58 Units of the data values (e.g., cm/sec2); 60-61 Index code for units (see Table 2). 71-80 Format of the data values written on the following lines." |
| Q8 | page 9 | "End-of-Data Flag Line: N+1 1 -11 End of data flag string, "End-of-data for.."" |
| Q10 | page 10 | Ihdr(1) "Processing stage index of data in this file (0,1,2,3 for v0 through v3)"; Ihdr(2) "Physical parameter of data in this file (1,2,3..=acceleration, velocity, displ., etc; see Table 1"; Ihdr(3) "Units of data following this header (1,2,etc; see Table 2)" |
| Q11 | page 11 and Table 11 (page 16) | Ihdr(54) "- Azimuth of sensor relative to True North (1-360 deg; see Table 11 for other values"; Table 11: "1-360 Horizontal azimuth, clockwise (east) from North", "400 Up", "401 Down", "402 Vertical, sense not indicated" |
| Q12 | page 12 | Rhdr(62) "Sample interval of time series in file (dt, in msec)" |
| Q13 | Tables 1 and 2 (page 13), Figure 1 line 46 | Table 1: "01 Acceleration", "02 Velocity", "03 Displacement (absolute)"; Table 2: "01 sec", "02 g", "03 secs & g", "04 cm/sec/sec", "05 cm/sec", "06 cm", "10 gal", "11 mg"; Figure 1: "units=cm/sec2(04),Format=(8F10.3)" |
| Q14 | page 8, line 5 | "10-80 Station identification: ... 29-34 Station alphanumeric code (left justified)" |
| Q15 | page 8, line 9 | "9 -20 Station channel number for this sensor, and sensing direction (azimuth or word; refer to code in Ihdr(54) and Table 11)." |
| Q16 | page 6, Figure 1 lines 15 and 46 | first integer-header line `2 1 3 110 1 -999 ...` (Ihdr(1..3) = 2, 1, 3) against the data header `units=cm/sec2(04)` |

## Agreement of the contract fixtures with the spec

Table 2 codes (02 g, 04 cm/sec/sec, 05 cm/sec), Table 1 codes (1 acceleration, 2 velocity), Table 11 codes (400 Up),
Rhdr(62) in msec, Ihdr(54) as sensing direction, the data-header columns (1-8, 10-21, 35-38, 52-58, 60-61, 71-80), the
count-line columns, the null line and the spec-exact `(8F10.3)` at cols 71-78 all match the rendered spec. The
disagreements and clarifications found:

1. Null line (Q3): the integer null is right-justified in cols 65-71 and the comma is in col 72 (outside both fields),
   the real null in cols 73-80. The contract says "the comma is stripped"; the reader strips commas from both
   fields, so both readings parse. The test fixtures put the comma in col 72 and a second case attaches it to the digits.
2. The contract's fixture prose writes the data header as `units=cm/sec2(04), Format=(8F10.3)` with a blank after the
   comma; the spec's Figure 1 has no blank (`(04),Format=(8F10.3)`), which is what places `(8F10.3)` at cols 71-78. The
   fixtures are built by column, using the Figure 1 spacing, so the contract's "exactly at cols 71-78" holds.
3. Figure 1's own real header does not carry Rhdr(62) (the 62nd value is -999.000000) and prints the maximum value and its time
   at real-header positions 65 and 66, while the parameter table lists them at Rhdr(64) and Rhdr(65). The example
   figure is stated to be a sample header "not corresponding to an actual record"; the parameter table is the
   authority and the check on a third-party file below agrees with the table (Rhdr(62) = 10.0 for 0.01 s sampling).
4. Table 2 also defines code 10 (gal) and 11 (mg). Phase 01 accepts only 02 and 04 (acceleration) and 05
   (velocity, parsed only), as the contract fixes; 10 and 11 raise. They are a one-line extension if needed.
5. Figure 1 line 1 puts "(Format v01.20 with 13 text lines)" so that the version number is at cols 36-40 and the line
   count at cols 47-48, consistent with Q2; the reader reads only the line count.
6. Ihdr(3) = 3 with data-header code 04 in the spec's own Figure 1 (Q16), the basis of contract R24: Ihdr(3) is kept in
   `CosmosBlock.int_header` and never compared with the data-header code.

## Decisions

- One complete file is one component and one data type (Q1). `parse_cosmos` returns one `CosmosBlock` per file in a
  concatenation; `read_cosmos` returns the acceleration blocks (Ihdr(2) = 1) only, stacked.
- Every position after line 1 comes from counts read in the file: text-header line count (cols 47-48, at least 13),
  integer and real header value counts and line counts (checked against the Fortran format: lines = ceil(count / per
  line)), comment count, npts (lines = ceil(npts / per line)). The null-value line is the last text-header line.
- `dt = core.units.convert_time(Rhdr(62), "ms", "s")`, so it equals `float(Fraction(x) / 1000)` exactly (contract E17).
  A null, zero, negative or non-finite Rhdr(62) raises.
- Units by code, from data-header cols 60-61: 02 gives "g", 04 gives "cm/s^2" (Ihdr(2) = 1 and the data-header text
  must contain "accel"); 05 is a velocity block (Ihdr(2) = 2, text contains "veloc"), labelled `"table2:5"` because
  `core.units` defines no velocity unit in Phase 01 (the unit-name scan of P01-C07 allows no `cm/s` string in src). Any
  other combination raises.
- Format: the parenthesised group found by regex in the format field (data header cols 71-80, with a fallback to the
  last group in the line after col 62; integer header cols 57-80; real header cols 54-80), so `Format=(8F10.3)`,
  `Format= (10I8)` and a shifted `=(8F10.3)` all parse. Supported kinds are I (headers only), F, E and D; the D
  exponent is replaced by E before `float()`. An F value without a decimal point or exponent (Fortran implied
  decimals) raises instead of being guessed.
- End-of-data flag: matched as `end[- ]of[- ]data` anywhere in the line, because the third-party file below writes
  `/&  ----------  End of data for channel  1  ----------`, not the spec's `End-of-data for...`.
- Component: Ihdr(54) through Table 11: 1 to 360 as the integer string, 400 "Up", 401 "Down", 402 "Vert", anything else
  `code<value>` (Q11, Q15; the line-9 text is not used). Station: cols 29-34 of text line 5 (Q14). Event: cols 1-40
  of text line 2.
- Guard: `reject_synthetic_looking` on every text-header line, comment, event and station of every block in the file,
  with the tag passed in. The tag is a keyword-only argument without default (contract R17).
- Files are decoded as latin-1 so that byte columns equal character columns.

## Check against a COSMOS-format file written by third-party software (not a real CESMD record)

A real CESMD file could not be fetched: CESMD downloads are issued through an interactive request form, not a stable
URL, and no COSMOS file exists on this machine. The one external file found is a public USGS test file,
`tests/data/cosmos/ci14155260/Cosmos12TimeSeriesTest.v1` of the USGS ground-motion processing package
(`https://code.usgs.gov/ghsc/esi/groundmotion-processing`), downloaded 2026-12-07 to a temporary directory outside the repository
and never committed. Its own comment line says it "does not correspond to a real record". Parsed locally with
`parse_cosmos`:

- 100 integer and 100 real header values, `(10I8)` and `(6F13.6)`, data `Format=(8F10.5)`, 7000 points.
- Ihdr(1) = 2, Ihdr(2) = 1, Ihdr(3) = 4 and data-header code `(04)` agree in this file (the spec's Figure 1 pairing 3 against
  04 does not occur here); Ihdr(54) = 340 gives component "340"; Rhdr(62) = 10.0 msec gives `dt = 0.01` s, and Rhdr(63) = 70.0
  s = 7000 x 0.01 s, so the parameter table (and not Figure 1's shifted positions) is right about Rhdr(62).
- Null line `-999, -999.0` parsed; comment lines start with a blank before the `|` (the reader accepts leading blanks);
  the end flag differs from the spec text as noted above.

So Ihdr(3) was seen equal to the data-header code in one external file and unequal in the spec's own figure; the reader
uses the data-header code in both cases (R24). The reader has not been run against a real CESMD download; when one
becomes available the same check should be repeated and appended here.

## miniSEED (`io/seed.py`)

Optional extra `seed` (ObsPy). Tested only through a fake `obspy` module: NOT VERIFIED AGAINST REAL OBSPY (contract R11);
the conductor records the same sentence in NOTICE.
