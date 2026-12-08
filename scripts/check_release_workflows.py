"""Run supported PIT workflow contracts against an installed wheel."""

import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

TEST_FILES = (
    "tests/test_fred_adapter.py",
    "tests/test_alfred_revisions.py",
    "tests/contracts/test_adapter_pit_ingestion_contract.py",
    "tests/contracts/test_dataset_replay.py",
    "tests/contracts/test_pit_slice_workflow.py",
    "tests/contracts/test_pit_recorded_history.py",
    "tests/test_fetch_result_ingestion.py",
    "tests/test_cftc_dtcc_adapter.py",
    "tests/public_web/test_dtcc_ppd.py",
    "tests/test_first_rate_futures_loader.py",
    "tests/test_first_rate_bars.py",
    "tests/test_first_rate_fx_marks.py",
    "tests/public_web/test_ezoic_adrevenue_daily.py",
    "tests/test_pit_gdp_derived.py",
    "tests/test_pit_publication.py",
)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    for name in ("PYTHONPATH", "PYTHONHOME", "PYTEST_ADDOPTS", "PYTEST_PLUGINS"):
        env.pop(name, None)
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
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
                "-o",
                "pythonpath=",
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
