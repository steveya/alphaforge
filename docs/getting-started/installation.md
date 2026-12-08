# Installation

## From GitHub Releases

Install the published 0.1.0 wheel with Python 3.10 or newer. Pip resolves DuckDB
1.4.4 or newer from the wheel's dependency metadata.

```bash
python -m pip install "steveya-alphaforge @ https://github.com/steveya/alphaforge/releases/download/v0.1.0/steveya_alphaforge-0.1.0-py3-none-any.whl"
python -m pip check
python -c "import alphaforge; print(alphaforge.__version__)"
```

The import remains `alphaforge`. The version check prints `0.1.0`.

Use a fresh virtual environment when moving from the previous distribution.
The two distribution identities can install files at the same import paths.
Keep dependencies that still declare the previous distribution in their
own environments until those consumers migrate.

Applications may pin Alphaforge by Git commit. Update direct and transitive
pins together when adopting the release wheel in an application.

## Verify release artifacts

Download the wheel, source archive, `SHA256SUMS`, and `SOURCE_COMMIT` into
one directory. Compare `SOURCE_COMMIT` with the commit for tag `v0.1.0`,
then verify both files and install the local wheel in a fresh environment.
[Alphaforge 0.1.0 release](https://github.com/steveya/alphaforge/releases/tag/v0.1.0).

```bash
shasum -a 256 -c SHA256SUMS &&
python -m pip install ./steveya_alphaforge-0.1.0-py3-none-any.whl &&
python -m pip check &&
python -c "import alphaforge, duckdb; print(alphaforge.__version__, duckdb.__version__)"
```

Keep a backup of your local store before opening it with a newer DuckDB
version. See the [PIT migration notes](../guides/pit-migrations.md) for
rebuilding affected DTCC history and First Rate artifacts.

## From the verified source commit

For a pinned source install with Git, the transition commit still provides
the verified development build that preceded 0.1.0.

```bash
python -m pip install "duckdb>=1.4.4" "steveya-alphaforge @ git+https://github.com/steveya/alphaforge.git@114554e60372da9cedf63767a14661afff3e1aa2"
```

## From source (development)

```bash
git clone https://github.com/steveya/alphaforge
cd alphaforge
pip install -e ".[dev]"
pre-commit install
```

## Optional docs toolchain

```bash
pip install -e ".[docs]"
```
