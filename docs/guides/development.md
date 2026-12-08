# Development Guide

## Environment

```bash
pip install -e ".[dev]"
pre-commit install
```

## Quality checks

```bash
ruff check .
mypy alphaforge
pytest
```

## Core platform regression gates

When a change touches canonical PIT, data-context, dataset, or operational
surfaces from the roadmap, also run:

```bash
python -m pytest tests/contracts
python -m benchmarks.pit
```

## Public web contributors

For the public loader pack under `alphaforge.data.public_web`, use the
dedicated [public-web source authoring guide](public-web-source-authoring.md).
It covers helper-family selection, registry/export wiring, targeted test
expectations, and the required docs plus Linear plan updates.

## Build package

```bash
python -m build
python -m twine check dist/*
```

## Release artifacts

The `steveya-alphaforge` wheel and source distribution are released through
[GitHub Releases](https://github.com/steveya/alphaforge/releases). GitHub Actions
builds the artifacts, checks the installed wheel in a clean environment, and
records the source commit and SHA-256 checksums. The same workflow runs the
build check for pull requests.

The build runs the supported workflow suite from the installed wheel with the DuckDB
minimum declared in `pyproject.toml` and the newest version pip resolves for the
runner. The suite covers FRED snapshot cache parity and rejection on ingestion,
DTCC revision cutoffs and repeated ingestion, First Rate restart recovery
and exact FX close marks, Ezoic cache clocks, and single-writer PIT publication
and rollback. It also covers bounded ALFRED revision acquisition and pinned
dataset replay. Tests use local fixtures and run outside the checkout.

To run the suite locally, create an isolated environment and install the
verified candidate wheel and pytest. Repeat in a new environment with
`"duckdb==1.4.4"` added to the install command to test the supported floor.

```bash
gate_dir=$(mktemp -d)
python -m venv "$gate_dir"
"$gate_dir/bin/python" -m pip install /path/to/verified-wheel.whl pytest
"$gate_dir/bin/python" -m pip check
"$gate_dir/bin/python" -I scripts/check_release_workflows.py
```

For a release rehearsal, dispatch `release.yml` at the approved candidate
branch or use the artifact from a reviewed pull request. Download
`steveya-alphaforge-dist` from the chosen Actions run. Verify `SOURCE_COMMIT`
against the reviewed head and check the files before upload. The installed-wheel
checks use the artifact built from the PR branch head. The editable-install
test matrix runs on the merge result.

```bash
artifact_dir=$(mktemp -d)
gh run download RUN_ID --repo steveya/alphaforge --name steveya-alphaforge-dist --dir "$artifact_dir"
(cd "$artifact_dir" && shasum -a 256 -c SHA256SUMS)
```

Stage and download a draft release when exercising the upload path. Use a
distinct staging label and record the candidate commit and artifact digest.
Only repository maintainers should use the draft for rehearsal.

After the installed-wheel release gate approves the candidate, the repository
maintainer creates the version tag on the approved commit, dispatches
`release.yml` at that tag, and repeats the digest and provenance checks for
the tagged artifacts. The version in the wheel and source archive must match
the tag. Download the tagged run into a new directory and verify its
`SOURCE_COMMIT` before attaching the artifacts to the draft. Review the
release notes and assets, then publish the approved release.

```bash
release_tag=vX.Y.Z
gh workflow run release.yml --repo steveya/alphaforge --ref "$release_tag"
```

After the tagged run passes, use its run ID in the download command above. From
the repository checkout with the verified tag, prepare the release notes from
the corresponding changelog section and create the draft with those files.

```bash
(cd "$artifact_dir" && shasum -a 256 -c SHA256SUMS) &&
    test "$(cat "$artifact_dir/SOURCE_COMMIT")" = "$(git rev-parse "${release_tag}^{commit}")" &&
    gh release create "$release_tag" "$artifact_dir"/* --repo steveya/alphaforge --verify-tag --draft --notes-file RELEASE_NOTES.md
```

Resolve each consumer's direct and transitive requirements in a fresh
environment when updating pins. Positioning's pinned backtester revision
must resolve the same Alphaforge dependency as positioning itself. Audit
the declared pins separately from candidate-wheel compatibility.

To rehearse compatibility before updating consumer manifests, first resolve
and record the declared Git pins in a fresh test environment. Reinstall only
Alphaforge with `python -m pip install --force-reinstall --no-deps /path/to/verified-wheel.whl`.
Run `python -m pip check` and the representative integrations. Record the
tested wheel digest alongside the declared Git pins.

For the 1.0 gate, run the installed nowcast benchmark replay and the
0.1.0 store upgrade rehearsal. Keep the archive, benchmark outputs, and
consumer dependency and compatibility evidence. [Pinned replay release gate](pit-release-acceptance.md).
