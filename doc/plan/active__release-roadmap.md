# Alphaforge release roadmap

Status: active. Last synced with Linear on 2026-12-07.

The release sequence builds on the [merged loader and PIT hardening](https://github.com/steveya/alphaforge/pull/14). The first tagged release establishes the supported load and ingestion workflows. The first major release makes a published dataset reproducible from pinned inputs.

Next actionable ticket: [ALP-44](https://linear.app/quant-macro/issue/ALP-44/packaging-establish-a-unique-distribution-and-verified-installation). The documented install currently resolves to an unrelated distribution. Establish an authoritative install path and verify it from an installed wheel.

## 0.1 — Dependable loader and PIT workflows

Release parent [ALP-43](https://linear.app/quant-macro/issue/ALP-43/release-01-ship-the-supported-alphaforge-loader-and-pit-workflows). Keep compatibility for existing consumers while fixing acquisition availability, whole-run publication, and provenance. The release covers a date-level macro snapshot, a release-backed revision history, and a local futures load. The existing ALP-32 source migration queue remains the place for broader adapter coverage.

| Order | Ticket | Work | State | Hard prerequisites |
| --- | --- | --- | --- | --- |
| 1 | [ALP-44](https://linear.app/quant-macro/issue/ALP-44/packaging-establish-a-unique-distribution-and-verified-installation) | Packaging: establish a unique distribution and verified installation path | Todo | — |
| 2 | [ALP-45](https://linear.app/quant-macro/issue/ALP-45/public-web-acquisition-preserve-original-availability-across-http) | Public-web acquisition: preserve original availability across HTTP cache reads | Backlog | — |
| 3 | [ALP-46](https://linear.app/quant-macro/issue/ALP-46/pit-publication-commit-derived-output-and-run-status-together) | PIT publication: commit derived output and run status together | Backlog | — |
| 4 | [ALP-47](https://linear.app/quant-macro/issue/ALP-47/acquisition-manifests-record-payload-identity-and-coverage-for) | Acquisition manifests: record payload identity and coverage for supported loaders | Backlog | [ALP-45](https://linear.app/quant-macro/issue/ALP-45/public-web-acquisition-preserve-original-availability-across-http) |
| 5 | [ALP-48](https://linear.app/quant-macro/issue/ALP-48/release-01-validate-supported-workflows-from-the-installed-wheel) | Release 0.1: validate supported workflows from the installed wheel | Backlog | [ALP-44](https://linear.app/quant-macro/issue/ALP-44/packaging-establish-a-unique-distribution-and-verified-installation), [ALP-46](https://linear.app/quant-macro/issue/ALP-46/pit-publication-commit-derived-output-and-run-status-together), [ALP-47](https://linear.app/quant-macro/issue/ALP-47/acquisition-manifests-record-payload-identity-and-coverage-for) |

Close [ALP-43](https://linear.app/quant-macro/issue/ALP-43/release-01-ship-the-supported-alphaforge-loader-and-pit-workflows) after the documented distribution, installed-wheel and downstream tests pass, the migration notes cover existing stores, and the approved tag and release notes are available.

## 1.0 — Pinned research replay

Release parent [ALP-49](https://linear.app/quant-macro/issue/ALP-49/release-10-reproduce-published-research-from-pinned-data-and). Define the observation, provider availability and acquisition clocks and the identity of each acquired version. Use that contract for pinned builds, restartable backfills, and queries over many decision cutoffs. Generic orchestration and online serving are outside the release scope.

| Order | Ticket | Work | State | Hard prerequisites |
| --- | --- | --- | --- | --- |
| 1 | [ALP-50](https://linear.app/quant-macro/issue/ALP-50/pit-data-model-specify-source-availability-and-acquired-version) | PIT data model: specify source availability and acquired-version identity | Backlog | — |
| 2 | [ALP-51](https://linear.app/quant-macro/issue/ALP-51/dataset-replay-build-from-pinned-inputs-and-immutable-transformation) | Dataset replay: build from pinned inputs and immutable transformation state | Backlog | [ALP-50](https://linear.app/quant-macro/issue/ALP-50/pit-data-model-specify-source-availability-and-acquired-version), [ALP-47](https://linear.app/quant-macro/issue/ALP-47/acquisition-manifests-record-payload-identity-and-coverage-for) |
| 3 | [ALP-52](https://linear.app/quant-macro/issue/ALP-52/incremental-loading-resume-backfills-from-durable-provider-checkpoints) | Incremental loading: resume backfills from durable provider checkpoints | Backlog | [ALP-50](https://linear.app/quant-macro/issue/ALP-50/pit-data-model-specify-source-availability-and-acquired-version), [ALP-47](https://linear.app/quant-macro/issue/ALP-47/acquisition-manifests-record-payload-identity-and-coverage-for), [ALP-46](https://linear.app/quant-macro/issue/ALP-46/pit-publication-commit-derived-output-and-run-status-together) |
| 4 | [ALP-53](https://linear.app/quant-macro/issue/ALP-53/alfred-revisions-expose-verified-vintage-histories-through) | ALFRED revisions: expose verified vintage histories through SourceAdapter | Backlog | [ALP-50](https://linear.app/quant-macro/issue/ALP-50/pit-data-model-specify-source-availability-and-acquired-version) |
| 5 | [ALP-54](https://linear.app/quant-macro/issue/ALP-54/pit-retrieval-batch-per-decision-cutoffs-with-measured-downstream) | PIT retrieval: batch per-decision cutoffs with measured downstream parity | Backlog | [ALP-50](https://linear.app/quant-macro/issue/ALP-50/pit-data-model-specify-source-availability-and-acquired-version) |
| 6 | [ALP-55](https://linear.app/quant-macro/issue/ALP-55/release-10-verify-downstream-pinned-replay-and-compatibility-migration) | Release 1.0: verify downstream pinned replay and compatibility migration | Backlog | [ALP-48](https://linear.app/quant-macro/issue/ALP-48/release-01-validate-supported-workflows-from-the-installed-wheel), [ALP-51](https://linear.app/quant-macro/issue/ALP-51/dataset-replay-build-from-pinned-inputs-and-immutable-transformation), [ALP-52](https://linear.app/quant-macro/issue/ALP-52/incremental-loading-resume-backfills-from-durable-provider-checkpoints), [ALP-53](https://linear.app/quant-macro/issue/ALP-53/alfred-revisions-expose-verified-vintage-histories-through), [ALP-54](https://linear.app/quant-macro/issue/ALP-54/pit-retrieval-batch-per-decision-cutoffs-with-measured-downstream) |

Close [ALP-49](https://linear.app/quant-macro/issue/ALP-49/release-10-reproduce-published-research-from-pinned-data-and) after the release-candidate wheel reproduces a pinned `nowcast-data` output after a late correction and an unpinned build can see the correction. Verify existing-store upgrades and downstream compatibility, then audit ALP-23 through ALP-27 before retiring the shims. Record retrieval latency, peak memory, and storage for the matched batching workload.

## Pickup and synchronization

- Verify the live parent, statuses, and hard prerequisites in Linear. Pick the earliest unblocked unfinished slice in the current release unless directed otherwise. The 1.0 contract design can proceed when scheduled. Its implementation follows the hard prerequisites recorded above.
- Use the targeted contract tests for each change, then run the offline matrix, strict documentation build, and wheel checks before a release. Record the provider smoke tests that were run and the coverage they establish.
- Update this mirror after the corresponding issue changes in Linear. Record the next unblocked ticket and validation evidence at each handoff.
