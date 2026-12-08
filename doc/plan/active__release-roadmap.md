# Alphaforge release roadmap

Status: active. Last synced with Linear on 2026-12-08.

The release sequence builds on the [merged loader and PIT hardening](https://github.com/steveya/alphaforge/pull/14). The first tagged release establishes the supported load and ingestion workflows. The first major release makes a published dataset reproducible from pinned inputs.

Bounded ALFRED revision acquisition and the opt-in nowcast benchmark path landed. [Alphaforge PR #34](https://github.com/steveya/alphaforge/pull/34), [nowcast-data PR #24](https://github.com/steveya/nowcast-data/pull/24).

Pinned PIT dataset replay landed. A fresh offline store reproduced the synthetic nowcast input and fitted state after a same-release correction. [Alphaforge PR #36](https://github.com/steveya/alphaforge/pull/36).

The installed 1.0 candidate passed the pinned replay, existing-store upgrade, and four downstream compatibility gates. [Alphaforge PR #38](https://github.com/steveya/alphaforge/pull/38) · [Acceptance record](../reviews/2026-12-08-alp-55-release-acceptance.md).

The next 1.0 ticket tags and publishes the verified wheel and source archive. [ALP-60](https://linear.app/quant-macro/issue/ALP-60/release-10-publish-the-verified-alphaforge-wheel-and-source-archive).

The distribution rename and downstream migration landed, with two consumers pinned to the verified pre-rename commit. [Alphaforge PR #24](https://github.com/steveya/alphaforge/pull/24).

## 0.1 — Dependable loader and PIT workflows

The 0.1 release parent is Done. The release preserves existing consumer behavior while fixing acquisition availability, whole-run publication, and provenance. The existing ALP-32 queue covers broader adapter migration. [ALP-43](https://linear.app/quant-macro/issue/ALP-43/release-01-ship-the-supported-alphaforge-loader-and-pit-workflows).

| Order | Ticket | Work | State | Hard prerequisites |
| --- | --- | --- | --- | --- |
| 1 | [ALP-44](https://linear.app/quant-macro/issue/ALP-44/installation-docs-point-users-to-the-verified-alphaforge-repository) | Installation docs: point users to the verified Alphaforge repository | Done | — |
| 2 | [ALP-45](https://linear.app/quant-macro/issue/ALP-45/public-web-acquisition-preserve-original-availability-across-http) | Public-web acquisition: preserve original availability across HTTP cache reads | Done | — |
| 3 | [ALP-46](https://linear.app/quant-macro/issue/ALP-46/pit-publication-commit-derived-output-and-run-status-together) | PIT publication: commit derived output and run status together | Done | — |
| 4 | [ALP-47](https://linear.app/quant-macro/issue/ALP-47/acquisition-manifests-record-payload-identity-and-coverage-for) | Acquisition manifests: record payload identity and coverage for supported loaders | Done | [ALP-45](https://linear.app/quant-macro/issue/ALP-45/public-web-acquisition-preserve-original-availability-across-http) |
| 5 | [ALP-57](https://linear.app/quant-macro/issue/ALP-57/packaging-rename-the-distribution-and-migrate-downstream-dependencies) | Packaging: rename the distribution and migrate downstream dependencies | Done | [ALP-44](https://linear.app/quant-macro/issue/ALP-44/installation-docs-point-users-to-the-verified-alphaforge-repository) |
| 6 | [ALP-48](https://linear.app/quant-macro/issue/ALP-48/release-01-validate-supported-workflows-from-the-installed-wheel) | Release 0.1: validate supported workflows from the installed wheel | Done | [ALP-57](https://linear.app/quant-macro/issue/ALP-57/packaging-rename-the-distribution-and-migrate-downstream-dependencies), [ALP-47](https://linear.app/quant-macro/issue/ALP-47/acquisition-manifests-record-payload-identity-and-coverage-for), [ALP-46](https://linear.app/quant-macro/issue/ALP-46/pit-publication-commit-derived-output-and-run-status-together) |

The installed-wheel gate passed for FRED selection, timestamped DTCC ingestion, local First Rate artifacts, Ezoic cache clocks, and single-writer PIT publication. The verified DuckDB floor is 1.4.4. [Validation PR #27](https://github.com/steveya/alphaforge/pull/27).

Published `v0.1.0` with the verified wheel, source archive, checksums, and source commit. The tagged workflow checks, downstream integrations, and installation from the public release passed. [GitHub Releases](https://github.com/steveya/alphaforge/releases/tag/v0.1.0) · [Tagged Actions run](https://github.com/steveya/alphaforge/actions/runs/47984006126).

## 1.0 — Pinned research replay

Release parent [ALP-49](https://linear.app/quant-macro/issue/ALP-49/release-10-reproduce-published-research-from-pinned-data-and). Use compatible observation, provider availability, acquisition, and recorded store-version semantics. The minimal identity and clock handoff from [ALP-50](https://linear.app/quant-macro/issue/ALP-50/pit-data-model-specify-source-availability-and-acquired-version) informed the ALP-47 receipt format. The reviewed specification defines cutoff selection, acquisition pins, and the recoverable legacy baseline. [PIT availability and version identity](../../docs/guides/pit-version-identity.md).

| Order | Ticket | Work | State | Hard prerequisites |
| --- | --- | --- | --- | --- |
| 1 | [ALP-50](https://linear.app/quant-macro/issue/ALP-50/pit-data-model-specify-source-availability-and-acquired-version) | PIT data model: specify source availability and acquired-version identity | Done | — |
| 2 | [ALP-53](https://linear.app/quant-macro/issue/ALP-53/alfred-revisions-expose-verified-vintage-histories-through) | ALFRED revisions: expose verified vintage histories through SourceAdapter | Done | [ALP-50](https://linear.app/quant-macro/issue/ALP-50/pit-data-model-specify-source-availability-and-acquired-version) |
| 3 | [ALP-51](https://linear.app/quant-macro/issue/ALP-51/dataset-replay-build-from-pinned-inputs-and-immutable-transformation) | Dataset replay: build from pinned inputs and immutable transformation state | Done | [ALP-47](https://linear.app/quant-macro/issue/ALP-47/acquisition-manifests-record-payload-identity-and-coverage-for), [ALP-50](https://linear.app/quant-macro/issue/ALP-50/pit-data-model-specify-source-availability-and-acquired-version) |
| 4 | [ALP-55](https://linear.app/quant-macro/issue/ALP-55/release-10-verify-downstream-pinned-replay-and-compatibility-migration) | Release 1.0: verify downstream pinned replay and compatibility migration | Done | [ALP-51](https://linear.app/quant-macro/issue/ALP-51/dataset-replay-build-from-pinned-inputs-and-immutable-transformation), [ALP-48](https://linear.app/quant-macro/issue/ALP-48/release-01-validate-supported-workflows-from-the-installed-wheel), [ALP-53](https://linear.app/quant-macro/issue/ALP-53/alfred-revisions-expose-verified-vintage-histories-through) |
| 5 | [ALP-60](https://linear.app/quant-macro/issue/ALP-60/release-10-publish-the-verified-alphaforge-wheel-and-source-archive) | Release 1.0: publish the verified Alphaforge wheel and source archive | Backlog | [ALP-55](https://linear.app/quant-macro/issue/ALP-55/release-10-verify-downstream-pinned-replay-and-compatibility-migration) |

[ALP-49](https://linear.app/quant-macro/issue/ALP-49/release-10-reproduce-published-research-from-pinned-data-and) is Done. The installed candidate reproduced the original bounded nowcast benchmark in a fresh offline store after a same-release correction. A current unpinned build saw the correction. The audited compatibility paths stay available while their own migration tickets remain open.

### Independent delivery gates

| Ticket | Work | State | Hard prerequisites |
| --- | --- | --- | --- |
| [ALP-52](https://linear.app/quant-macro/issue/ALP-52/incremental-loading-resume-backfills-from-durable-provider-checkpoints) | Commit acquired rows and provider checkpoints together. Prove interruption and restart for one provider. | Backlog | [ALP-47](https://linear.app/quant-macro/issue/ALP-47/acquisition-manifests-record-payload-identity-and-coverage-for), [ALP-50](https://linear.app/quant-macro/issue/ALP-50/pit-data-model-specify-source-availability-and-acquired-version) |
| [ALP-54](https://linear.app/quant-macro/issue/ALP-54/pit-retrieval-batch-per-decision-cutoffs-with-measured-downstream) | Batch slices over a single committed or pinned view and measure downstream parity. | Done | [ALP-50](https://linear.app/quant-macro/issue/ALP-50/pit-data-model-specify-source-availability-and-acquired-version), [ALP-63](https://linear.app/quant-macro/issue/ALP-63/pit-slice-semantics-reconcile-observation-anchors-and-release) |

ALP-46 covers the derived-output publication boundary. Promote an
independent ticket to a release blocker only if the accepted workflow requires it.

The completed PIT slice plan records the shared selection rules, alignment,
geometry, and recorded history around ALP-54. [PIT slice plan](done__pit-slice-selection.md) · [ALP-61](https://linear.app/quant-macro/issue/ALP-61/pit-slices-select-and-replay-observation-vintage-and-recorded-time).

## Cloud batch pilot

[ALP-58](https://linear.app/quant-macro/issue/ALP-58/cloud-batch-pilot-run-one-pinned-pit-workflow-with-cloud-run-and-cloud) is in the backlog and can start after ALP-46. It is independent of both release gates. Run one pinned synthetic PIT workflow locally and in a single Cloud Run task, with a fresh DuckDB store in each run. Publish immutable Parquet and a manifest to Cloud Storage. Verify interrupted publication, retry, and identical PIT results from a fresh reader.

Evaluate BigQuery for large shared scans or MotherDuck for managed DuckDB reads once a real consumer needs them. If independent workers need shared publication, compare PostgreSQL and DuckLake with a PostgreSQL catalog. Use the same vintages, corrections, cutoffs, and failure cases in any backend comparison.

## Pickup and synchronization

- Verify live issue states and hard prerequisites in Linear. Pick the earliest unblocked unfinished release slice unless directed otherwise. Use the 1.0 independent delivery gates when scheduling those slices.
- Run targeted contract tests for each change, then the offline matrix, strict documentation build and wheel checks before releasing. Record the scope of any provider smoke checks.
- Update this mirror after the corresponding Linear issue changes. Record validation evidence and the next pickup in the handoff.
