# Installation

## From GitHub

With Python 3.10+ and Git, install the verified `steveya-alphaforge`
distribution from `steveya/alphaforge`. The 0.1 workflows require DuckDB
1.4.4 or newer. The explicit constraint also applies this floor to the
transition pin.

```bash
python -m pip install "duckdb>=1.4.4" "steveya-alphaforge @ git+https://github.com/steveya/alphaforge.git@114554e60372da9cedf63767a14661afff3e1aa2"
```

The import remains `alphaforge`. Check the installed version with
`python -c "import alphaforge; print(alphaforge.__version__)"`.

Use a fresh virtual environment when moving from the previous distribution.
The two distribution identities can install files at the same import paths.
Install the migrated consumer dependencies into the new environment.

[GitHub Releases](https://github.com/steveya/alphaforge/releases) is the
first-party channel for approved wheels and source archives. The verified
Git pin is the installation path during the transition. See the
[maintainer release procedure](../guides/development.md#release-artifacts)
for artifact verification and cutover.

## From a verified wheel

In a fresh virtual environment, install the wheel whose checksum and source
commit you verified, then check the installed dependency graph.

```bash
python -m pip install ./steveya_alphaforge-X.Y.Z-py3-none-any.whl
python -m pip check
python -c "import alphaforge, duckdb; print(alphaforge.__version__, duckdb.__version__)"
```

Keep a backup of your local store before opening it with a newer DuckDB
version. See the [PIT migration notes](../guides/pit-migrations.md) for
rebuilding affected DTCC history and First Rate artifacts.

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
