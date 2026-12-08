"""Validate a wheel installation from outside the repository."""

from importlib import metadata, resources
from pathlib import Path

import alphaforge

DISTRIBUTION = "steveya-alphaforge"
HOMEPAGE = "Homepage, https://github.com/steveya/alphaforge"
ADAPTER_GROUP = "alphaforge.source_adapters"
ADAPTERS = {"alfred", "cftc", "dtcc", "fred", "tiingo"}
RESOURCES = (
    ("data", "registries", "bea_series.yaml"),
    ("futures", "resources", "us_root_metadata.yaml"),
)


def main() -> None:
    dist = metadata.distribution(DISTRIBUTION)
    if dist.metadata["Name"] != DISTRIBUTION:
        raise SystemExit(f"Unexpected distribution identity: {dist.metadata['Name']}")
    if any(metadata.distributions(name="alphaforge")):
        raise SystemExit("The legacy distribution is also installed")
    if HOMEPAGE not in dist.metadata.get_all("Project-URL", []):
        raise SystemExit("Distribution homepage does not identify the Alphaforge repository")
    if dist.version != alphaforge.__version__:
        raise SystemExit("Import version differs from installed distribution metadata")
    package_file = "alphaforge/__init__.py"
    owned = {path.as_posix() for path in dist.files or ()}
    if (
        package_file not in owned
        or Path(alphaforge.__file__).resolve() != Path(dist.locate_file(package_file)).resolve()
    ):
        raise SystemExit("The alphaforge import did not come from the installed wheel")

    entries = {entry.name: entry for entry in dist.entry_points if entry.group == ADAPTER_GROUP}
    if entries.keys() != ADAPTERS:
        raise SystemExit(f"Unexpected adapter entry points: {sorted(entries)}")
    for entry in entries.values():
        entry.load()
    for path in RESOURCES:
        resource = resources.files("alphaforge").joinpath("/".join(path))
        if "/".join(("alphaforge", *path)) not in owned or not resource.read_bytes():
            raise SystemExit(f"Missing packaged resource: {'/'.join(path)}")
    print(f"Verified {DISTRIBUTION} {dist.version}, import, resources, and adapter entry points")


if __name__ == "__main__":
    main()
