# Installation

## From GitHub

With Python 3.10+ and Git, install the verified revision of `steveya/alphaforge`.

```bash
python -m pip install "git+https://github.com/steveya/alphaforge.git@c49beba01b9f74ab2ddeb4495a6bdaaf3bb7a12e"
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
