# Installation

## From GitHub

With Python 3.10+ and Git, install the verified `steveya-alphaforge`
distribution from `steveya/alphaforge`.

```bash
python -m pip install "steveya-alphaforge @ git+https://github.com/steveya/alphaforge.git@c2cf1e298d3f81c3d71ea903eb69e336165dfebe"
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
