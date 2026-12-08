# ALP-57 packaging and dependency review

## Code and release review

- Both distributions can place files under `alphaforge/`. Verify the
  renamed wheel from a fresh environment, check ownership against its
  RECORD, compare the import version with installed metadata, and load the
  bundled registries and source adapter entry points.
- The first reviewed archive still embedded the legacy install command.
  The selected candidate includes the renamed installation instructions.
- Candidate workflow runs check out the reviewed PR head and write its
  exact commit to `SOURCE_COMMIT`. The release instructions download to a
  clean directory and verify the digest and tag commit before draft upload.
- Nowcast-data's migrated FRED test checks the public result. The canonical
  adapter leaves frequency empty when no metadata is provided. Existing
  golden predictions and metrics continue to use their saved fixtures.
- Backtester's pre-existing formatting check failed on two conditionals.
  The migration applies the formatter's two line compactions.

## Refactoring and abstraction review

- Use one read-only workflow for pull request builds and explicit release
  rehearsals. A GitHub release draft is the upload and review boundary.
- Keep the distribution name in Python packaging metadata and use it for
  version reporting. Imports and entry-point group names keep the package
  namespace.
- Declare each consumer's dependency in its package metadata. Nowcast-data
  CI, docs, and release jobs resolve that single pin. Positioning declares
  the Alphaforge dependency it imports and pins the corresponding
  backtester revision. Both paths specify the same Alphaforge Git URL.
