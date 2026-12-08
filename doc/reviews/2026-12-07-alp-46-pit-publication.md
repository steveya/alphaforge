# ALP-46 derived PIT publication review

## Code review

- DuckDB can roll back a rejected commit before control returns to the caller.
  Verify that the connection has returned to autocommit before writing a
  failure record in this case. The portable regression simulates that sequence
  after staging output and metadata in a real DuckDB store.
- A separate engine probe forced a conflict with competing writers. DuckDB
  0.9.2 and tested versions through 1.3.0 reported later inserts into an
  initially empty history table without making the records visible. A conflict
  with prior history also caused a crash in a readback probe on 0.9.2 and 1.4.3.
  The supported local workflow uses one writer. The native insert failure test
  exercises rollback and diagnostics with empty run history.
- DuckDB 2 can reject view cleanup after a write has aborted the transaction.
  Preserve the original database error and let rollback discard the temporary
  relation. The regression test exercises a real constraint violation during
  a derived write.
- The release-anchored GDP graph was writing outside the generic graph
  publication path. It now uses the same transaction ownership and records
  failures after rollback. A file-backed overwrite test covers its unchanged
  release calculation and a failed success-record write.
- Publication tests check standalone, pipeline and graph runs through nested
  write failures, interrupted writes and failure after the success record is
  staged. They compare an independent reader's rows and metadata before and
  after reopen, and compare retries with an uninterrupted control. They also
  check caller transaction ownership and reject failed incremental anchors.

## Refactoring and abstraction review

- One private transaction helper owns publication and rollback-only previews.
  Each entry point owns its run, including the GDP graph. Nested steps reuse
  the enclosing transaction. Preview cutoff resolution uses the same snapshot
  as the temporary writes.
- One derived-row writer applies bounded overwrite deletes and nullable PIT
  writes across apply and preview paths. Run recorders enforce the failed
  row-count and watermark rules. Graph traversal, release-anchored calculation,
  and watermark selection remain explicit in their respective methods.
- ALP-52 will evaluate the source-data and provider-checkpoint boundary with
  its own acquisition requirements.
