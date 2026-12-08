# Alphaforge release roadmap

Status: active. Last synced with Linear on 2026-12-07.

The release sequence builds on the [merged loader and PIT hardening](https://github.com/steveya/alphaforge/pull/14). The first tagged release establishes the supported load and ingestion workflows. The first major release makes a published dataset reproducible from pinned inputs.

Next actionable ticket: [ALP-47](https://linear.app/quant-macro/issue/ALP-47/acquisition-manifests-record-payload-identity-and-coverage-for). Record acquisition identity and coverage. Reconcile the identity and clock fields with the narrow [ALP-50](https://linear.app/quant-macro/issue/ALP-50/pit-data-model-specify-source-availability-and-acquired-version) handoff before freezing the format. Atomic PIT publication landed in [PR #20](https://github.com/steveya/alphaforge/pull/20). [ALP-57](https://linear.app/quant-macro/issue/ALP-57/packaging-rename-the-distribution-and-migrate-downstream-dependencies) owns the distribution rename and dependency migration.

## 0.1 — Dependable loader and PIT workflows

Release parent [ALP-43](https://linear.app/quant-macro/issue/ALP-43/release-01-ship-the-supported-alphaforge-loader-and-pit-workflows). Preserve existing consumer behavior while fixing acquisition availability, whole-run publication, and provenance. The existing ALP-32 queue covers broader adapter migration.

| Order | Ticket | Work | State | Hard prerequisites |
| --- | --- | --- | --- | --- |
| 1 | [ALP-44](https://linear.app/quant-macro/issue/ALP-44/installation-docs-point-users-to-the-verified-alphaforge-repository) | Installation docs: point users to the verified Alphaforge repository | Done | — |
| 2 | [ALP-45](https://linear.app/quant-macro/issue/ALP-45/public-web-acquisition-preserve-original-availability-across-http) | Public-web acquisition: preserve original availability across HTTP cache reads | Done | — |
| 3 | [ALP-46](https://linear.app/quant-macro/issue/ALP-46/pit-publication-commit-derived-output-and-run-status-together) | PIT publication: commit derived output and run status together | Done | — |
| 4 | [ALP-47](https://linear.app/quant-macro/issue/ALP-47/acquisition-manifests-record-payload-identity-and-coverage-for) | Acquisition manifests: record payload identity and coverage for supported loaders | Backlog | [ALP-45](https://linear.app/quant-macro/issue/ALP-45/public-web-acquisition-preserve-original-availability-across-http) |
| 5 | [ALP-57](https://linear.app/quant-macro/issue/ALP-57/packaging-rename-the-distribution-and-migrate-downstream-dependencies) | Packaging: rename the distribution and migrate downstream dependencies | Backlog | [ALP-44](https://linear.app/quant-macro/issue/ALP-44/installation-docs-point-users-to-the-verified-alphaforge-repository) |
| 6 | [ALP-48](https://linear.app/quant-macro/issue/ALP-48/release-01-validate-supported-workflows-from-the-installed-wheel) | Release 0.1: validate supported workflows from the installed wheel | Backlog | [ALP-57](https://linear.app/quant-macro/issue/ALP-57/packaging-rename-the-distribution-and-migrate-downstream-dependencies), [ALP-47](https://linear.app/quant-macro/issue/ALP-47/acquisition-manifests-record-payload-identity-and-coverage-for), [ALP-46](https://linear.app/quant-macro/issue/ALP-46/pit-publication-commit-derived-output-and-run-status-together) |

Run the [ALP-48](https://linear.app/quant-macro/issue/ALP-48/release-01-validate-supported-workflows-from-the-installed-wheel) checks from the installed candidate wheel. Verify FRED snapshot and cache parity and refusal of snapshot promotion, DTCC repeat ingestion at release boundaries, First Rate recovery after interrupted artifact publication, and the Ezoic cache clock. Check the new distribution identity and resolved downstream dependencies. Verify single-writer publication and rollback on the DuckDB versions the installed release will support. Close [ALP-43](https://linear.app/quant-macro/issue/ALP-43/release-01-ship-the-supported-alphaforge-loader-and-pit-workflows) after the release gates pass and the approved tag, distribution, migration notes, and release notes are available.

## 1.0 — Pinned research replay

Release parent [ALP-49](https://linear.app/quant-macro/issue/ALP-49/release-10-reproduce-published-research-from-pinned-data-and). Use compatible observation, provider availability, acquisition, and recorded store-version semantics. Review the minimal acquisition identity and clock fields in [ALP-50](https://linear.app/quant-macro/issue/ALP-50/pit-data-model-specify-source-availability-and-acquired-version) before freezing the [ALP-47](https://linear.app/quant-macro/issue/ALP-47/acquisition-manifests-record-payload-identity-and-coverage-for) manifest schema. Contract design can proceed alongside 0.1.

| Order | Ticket | Work | State | Hard prerequisites |
| --- | --- | --- | --- | --- |
| 1 | [ALP-50](https://linear.app/quant-macro/issue/ALP-50/pit-data-model-specify-source-availability-and-acquired-version) | PIT data model: specify source availability and acquired-version identity | Backlog | — |
| 2 | [ALP-53](https://linear.app/quant-macro/issue/ALP-53/alfred-revisions-expose-verified-vintage-histories-through) | ALFRED revisions: expose verified vintage histories through SourceAdapter | Backlog | [ALP-50](https://linear.app/quant-macro/issue/ALP-50/pit-data-model-specify-source-availability-and-acquired-version) |
| 3 | [ALP-51](https://linear.app/quant-macro/issue/ALP-51/dataset-replay-build-from-pinned-inputs-and-immutable-transformation) | Dataset replay: build from pinned inputs and immutable transformation state | Backlog | [ALP-47](https://linear.app/quant-macro/issue/ALP-47/acquisition-manifests-record-payload-identity-and-coverage-for), [ALP-50](https://linear.app/quant-macro/issue/ALP-50/pit-data-model-specify-source-availability-and-acquired-version) |
| 4 | [ALP-55](https://linear.app/quant-macro/issue/ALP-55/release-10-verify-downstream-pinned-replay-and-compatibility-migration) | Release 1.0: verify downstream pinned replay and compatibility migration | Backlog | [ALP-51](https://linear.app/quant-macro/issue/ALP-51/dataset-replay-build-from-pinned-inputs-and-immutable-transformation), [ALP-48](https://linear.app/quant-macro/issue/ALP-48/release-01-validate-supported-workflows-from-the-installed-wheel), [ALP-53](https://linear.app/quant-macro/issue/ALP-53/alfred-revisions-expose-verified-vintage-histories-through) |

Close [ALP-49](https://linear.app/quant-macro/issue/ALP-49/release-10-reproduce-published-research-from-pinned-data-and) when the installed release candidate can rebuild a bounded `nowcast-data` benchmark result in a fresh offline store after a same-release correction, and a new unpinned build sees the correction. Name the inputs, cutoffs and comparison before running the gate. Audit ALP-23 through ALP-27 against verified consumer usage, including `volatility-forecast`, before removing a shim.

### Independent delivery gates

| Ticket | Work | State | Hard prerequisites |
| --- | --- | --- | --- |
| [ALP-52](https://linear.app/quant-macro/issue/ALP-52/incremental-loading-resume-backfills-from-durable-provider-checkpoints) | Commit acquired rows and provider checkpoints together. Prove interruption and restart for one provider. | Backlog | [ALP-47](https://linear.app/quant-macro/issue/ALP-47/acquisition-manifests-record-payload-identity-and-coverage-for), [ALP-50](https://linear.app/quant-macro/issue/ALP-50/pit-data-model-specify-source-availability-and-acquired-version) |
| [ALP-54](https://linear.app/quant-macro/issue/ALP-54/pit-retrieval-batch-per-decision-cutoffs-with-measured-downstream) | Check per-cutoff parity and report latency, memory and storage for matched workloads. | Backlog | [ALP-50](https://linear.app/quant-macro/issue/ALP-50/pit-data-model-specify-source-availability-and-acquired-version) |

ALP-46 covers the derived-output publication boundary. Promote either
independent ticket to a release blocker only if the accepted workflow requires it.

## Cloud batch pilot

[ALP-58](https://linear.app/quant-macro/issue/ALP-58/cloud-batch-pilot-run-one-pinned-pit-workflow-with-cloud-run-and-cloud) is in the backlog and can start after ALP-46. It is independent of both release gates. Run one pinned synthetic PIT workflow locally and in a single Cloud Run task, with a fresh DuckDB store in each run. Publish immutable Parquet and a manifest to Cloud Storage. Verify interrupted publication, retry, and identical PIT results from a fresh reader.

Evaluate BigQuery for large shared scans or MotherDuck for managed DuckDB reads once a real consumer needs them. If independent workers need shared publication, compare PostgreSQL and DuckLake with a PostgreSQL catalog. Use the same vintages, corrections, cutoffs, and failure cases in any backend comparison.

## Pickup and synchronization

- Verify live issue states and hard prerequisites in Linear. Pick the earliest unblocked unfinished release slice unless directed otherwise. Use the 1.0 independent delivery gates when scheduling those slices.
- Run targeted contract tests for each change, then the offline matrix, strict documentation build and wheel checks before releasing. Record the scope of any provider smoke checks.
- Update this mirror after the corresponding Linear issue changes. Record validation evidence and the next pickup in the handoff.
