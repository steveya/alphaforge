"""Run the 0.1 contract tests against an installed wheel outside the checkout."""

import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

TEST_FILES = (
    "tests/test_fred_adapter.py",
    "tests/contracts/test_adapter_pit_ingestion_contract.py",
    "tests/test_fetch_result_ingestion.py",
    "tests/test_cftc_dtcc_adapter.py",
    "tests/public_web/test_dtcc_ppd.py",
    "tests/test_first_rate_futures_loader.py",
    "tests/test_first_rate_bars.py",
    "tests/public_web/test_ezoic_adrevenue_daily.py",
    "tests/test_pit_publication.py",
)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    print(
        f"Python {sys.version.split()[0]}, DuckDB {version('duckdb')}, "
        f"pandas {version('pandas')}",
        flush=True,
    )
    with TemporaryDirectory(prefix="alphaforge-release-") as scratch:
        subprocess.run(
            [sys.executable, "-I", str(root / "scripts/check_distribution.py")],
            cwd=scratch,
            env=env,
            check=True,
        )
        subprocess.run(
            [
                sys.executable,
                "-I",
                "-m",
                "pytest",
                "--import-mode=importlib",
                "-p",
                "no:cacheprovider",
                "-o",
                "addopts=",
                "-m",
                "not network",
                "-q",
                *(str(root / file) for file in TEST_FILES),
            ],
            cwd=scratch,
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
