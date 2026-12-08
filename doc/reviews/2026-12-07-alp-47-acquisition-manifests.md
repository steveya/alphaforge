# ALP-47 acquisition manifest review

## Code review

- First Rate acquired a stale receipt when an older writer or a file copy
  replaced the Parquet at a stable publication path. The reader verifies the
  exact opened file before attaching a receipt. The test replaces a valid file
  and confirms that its rows remain readable with acquisition evidence absent.
- A damaged DuckDB payload made the normal cache reader miss while direct
  lookup by ID still reported a retained receipt. Both paths verify the ID,
  dataset, source, and payload digest. Malformed receipts miss. Legacy rows
  with both receipt fields absent retain their existing read path.
- The earlier subprocess test stopped before replacing any manifest. An
  added fault exits after the new acquisition receipt is installed and
  before the journal is cleared. Recovery restores the previous receipt
  and data together.
- Minimum-version testing exposed a timestamp conversion and uniqueness
  failure on repeated cache writes in DuckDB 0.9.2. The observation cache
  registers validated microsecond timestamps and updates its aggregate
  summary with a native conflict upsert.

## Refactoring and abstraction review

- One manifest format records request scope, observed coverage, and the
  source availability contract. The source-specific byte boundaries and
  clocks remain explicit. The acquisition identity stays separate from the
  digest and the cutoff.
- First Rate uses one streamed hash for staging and readback. The staged
  sidecar uses the existing publication journal and rollback path.
- Configured adapter maps use the actual cache namespace. Cache-only HTTP
  lookup computes the path without creating directories. The existing
  adapter and public-web entry points retain their return types.
- ALP-50 owns the full recorded-store clock contract. ALP-51 owns immutable
  artifact retention and checks for replay pins.
