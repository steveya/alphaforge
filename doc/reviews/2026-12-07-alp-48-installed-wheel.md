# ALP-48 installed-wheel review

## Compatibility evidence

The baseline artifact came from `eaa311decfbdabc7773392ab632afe2cd16e028f`.
Both archive checksums matched `SHA256SUMS`, and `SOURCE_COMMIT` matched
the Actions head. The wheel identified itself as `steveya-alphaforge`
`0.0.post1.dev113`. [Baseline Actions run](https://github.com/steveya/alphaforge/actions/runs/47978275774).

The old DuckDB floor, 0.9.2, failed 53 of 179 tests on Python 3.11 with
pandas 3.1.2. The focused FRED cache test also failed with DuckDB 1.4.3
because it could not register pandas' string dtype. The full baseline
matrix passed on DuckDB 1.4.4, 1.4.5, 1.5.6, and 2.0.1. The package now
declares 1.4.4 as the minimum and the release workflow reads that requirement
from package metadata.

Clean consumer installs resolved nowcast-data at `f936646`, positioning
at `db5ac4c`, and its transitive backtester at `002b23a`. All three
declared the same renamed Alphaforge Git dependency at `114554e`. The
rehearsal installed the candidate wheel in place of that VCS install in
the test environment, verified its digest and import ownership, and
reran 11 nowcast-data and 16 positioning tests.

## Provider smoke checks

- DTCC's public CFTC FX cumulative listing parsed 366 ZIP entries. The
  timestamp-boundary and replay tests used controlled reports. [DTCC Public Price Dissemination](https://pddata.dtcc.com/).
- FRED used fixture HTTP responses. The validation environment had no FRED
  API key. [FRED API documentation](https://fred.stlouisfed.org/docs/api/fred/).
- First Rate used synthetic local contract files for publication and
  recovery. The run used no licensed files or account.
- Ezoic used fixture exports and a controlled retrieval clock. The live
  service terms restrict automated access. [Ezoic terms](https://www.ezoic.com/terms).

## Code review

- A caller could pass `--collect-only` or select a subset through
  `PYTEST_ADDOPTS`. The runner now clears caller pytest options and plugin
  overrides, disables plugin autoload, and clears pytest's Python path.
  An isolated rerun with deliberately supplied overrides executed 185 tests.
- Added the existing GDP release-anchored graph suite to the installed-wheel
  check. Its rollback path has a separate caller of the publication boundary.
- Strengthened fixture assertions for FRED fresh and cached results and
  snapshot rejection. Replaying the DTCC acquisition keeps exactly two
  revision rows and gives the same snapshots a microsecond before and at
  each release.
- Included the two First Rate FX close-mark tests once that change landed on
  main. They cover source hashes, UTC availability across daylight saving time,
  date bounds, absent marks, and invalid or duplicate requests. [Close-mark PR](https://github.com/steveya/alphaforge/pull/26).

## Refactoring and abstraction review

- The reusable artifact workflow keeps build and release verification together.
  The test runner calls the existing distribution verifier and pytest against
  the existing fixtures. The DuckDB minimum comes from `pyproject.toml`.
- The local procedure creates a new environment for each check. Its
  downstream rehearsal records both the resolved Git graph and the tested
  wheel digest. Each consumer still owns its dependency declaration.
