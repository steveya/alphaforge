# ALP-50 PIT version identity review

## Code review

- Separated receipt resolution from querying a recorded store version.
  Overlapping acquisitions require a recorded application order and
  supersession rule. A combined pin requires matching state and provenance.
- Defined logical release identity using typed observation keys and the
  provider's original clock evidence. The eligibility filter uses effective
  availability. Distinct identities that would collide in storage require
  explicit resolution before a versioned write.
- Expanded the frozen-state trace to apply the identical-byte reacquisition.
  Restored copies verify both selected values and original receipt lineage.
  Separate cases cover exact midnight, date-only eligibility, and missing
  provider-release evidence.

## Refactoring and abstraction review

- Reused acquisition manifest v1, the current PIT accessor, and the existing
  bounded return panel boundary. The guide qualifies the opaque configured
  source ID and defines retries at a specific application and slice.
- Recorded the first recoverable legacy baseline and verified reads using
  disposable DuckDB restores. Persistent pins, replay, and checkpoint
  publication belong to their implementation slices.

Both independent reviewers verified the fixes. The focused suite passed 43
tests spanning ingestion, publication, return panels, and calendars. The
offline repository suite passed 879 tests with one skip and eight network
tests deselected. Ruff, Mypy, and the strict documentation build passed.
