"""Publish First Rate Parquet artifacts at their stable paths."""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import mkdtemp
from typing import BinaryIO

import pandas as pd

_PENDING_NAME = ".first-rate.pending"
_STAGE_NAME = re.compile(r"\.first-rate-[a-z0-9_]+")
_ACQUISITION_PATH = Path("manifests/acquisitions.json")

def parquet_sha256(handle: BinaryIO) -> str:
    """Hash all bytes in the opened artifact, including its Parquet metadata."""
    handle.seek(0)
    digest = sha256()
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def _publication_lock(root: Path, *, reader: bool = False) -> Iterator[None]:
    # Both locks are released by the OS if the process exits.
    if sys.platform == "win32":
        import msvcrt

        lock_path = root / ".first-rate.lock"
        handle: BinaryIO
        try:
            handle = lock_path.open("a+b")
        except PermissionError:
            if not reader:
                raise
            try:
                handle = lock_path.open("rb")
            except FileNotFoundError:
                # Older read-only Windows archives have no lock file.
                if (root / _PENDING_NAME).exists():
                    raise
                yield
                return
        with handle:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
            yield
    else:
        import fcntl

        descriptor = os.open(root, os.O_RDONLY)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX)
            yield
        finally:
            os.close(descriptor)


def _present(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def _link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.is_symlink():
        shutil.copy2(source, destination, follow_symlinks=False)
        return
    try:
        destination.hardlink_to(source)
    except OSError:
        shutil.copy2(source, destination)


def _backup_outputs(root: Path, staging: Path, paths: Iterable[Path]) -> list[Path]:
    backups = []
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.is_dir():
            raise IsADirectoryError(path)
        if _present(path):
            relative = path.relative_to(root)
            _link_or_copy(path, staging / "previous" / relative)
            backups.append(relative)
    return backups


def _install_journal(root: Path, staging: Path, paths: tuple[Path, ...], backups: list[Path]) -> None:
    journal = {
        "staging": staging.name,
        "paths": [path.as_posix() for path in paths],
        "backups": [path.as_posix() for path in backups],
    }
    pending = staging / "journal.json"
    pending.write_text(json.dumps(journal), encoding="utf-8")
    pending.replace(root / _PENDING_NAME)


def _recover_pending(root: Path, artifact_paths: tuple[Path, ...]) -> None:
    pending = root / _PENDING_NAME
    if not pending.exists():
        return
    journal = json.loads(pending.read_text(encoding="utf-8"))
    name = journal.get("staging") if isinstance(journal, dict) else None
    planned = journal.get("paths") if isinstance(journal, dict) else None
    saved = journal.get("backups") if isinstance(journal, dict) else None
    if (
        not isinstance(name, str) or not _STAGE_NAME.fullmatch(name)
        or not isinstance(planned, list) or not isinstance(saved, list)
        or any(not isinstance(path, str) or Path(path) not in artifact_paths for path in planned)
        or any(not isinstance(path, str) or path not in planned for path in saved)
    ):
        raise RuntimeError(f"Invalid First Rate publication journal at {pending}")
    staging = root / name
    backups = set(map(Path, saved))
    if staging.is_symlink() or not staging.is_dir() or any(
        not _present(staging / "previous" / path) for path in backups
    ):
        raise RuntimeError(f"First Rate publication recovery files are missing at {staging}")

    failed = []
    for relative in map(Path, reversed(planned)):
        if (staging / relative).exists():
            continue  # Replacement did not move the staged file.
        path = root / relative
        try:
            if relative in backups:
                restore = staging / "restoring" / relative
                restore.unlink(missing_ok=True)
                # Keep the original backup so another recovery can start over.
                _link_or_copy(staging / "previous" / relative, restore)
                restore.replace(path)
            else:
                path.unlink(missing_ok=True)
        except OSError as exc:
            failed.append(f"{path} ({exc})")
    if failed:
        raise RuntimeError(
            f"Could not restore First Rate artifacts {', '.join(failed)}. "
            f"Recovery files are retained in {staging}."
        )
    try:
        pending.unlink()
    except OSError as exc:
        raise RuntimeError(f"Clearing {pending} requires writable First Rate artifact storage") from exc
    shutil.rmtree(staging, ignore_errors=True)


@contextmanager
def read_artifacts(root: Path, paths: tuple[Path, ...]) -> Iterator[bool]:
    """Pin publication while reading. Recover an interrupted writer first."""
    if not root.is_dir():
        yield False
        return
    with _publication_lock(root, reader=True):
        _recover_pending(root, paths)
        yield True


def publish_parquet(
    root: Path,
    frames: Mapping[Path, pd.DataFrame],
    *,
    acquisition_receipts: Callable[[Mapping[Path, Path]], str],
) -> None:
    """Serialize output first and restore prior files if publication fails."""
    root.mkdir(parents=True, exist_ok=True)
    staging = Path(mkdtemp(prefix=".first-rate-", dir=root))
    relative_paths = (*tuple(path.relative_to(root) for path in frames), _ACQUISITION_PATH)
    cleanup = True
    try:
        staged = {path: staging / path.relative_to(root) for path in frames}
        for path, frame in frames.items():
            staged[path].parent.mkdir(parents=True, exist_ok=True)
            frame.to_parquet(staged[path], index=False)
        receipt_path = staging / _ACQUISITION_PATH
        receipt_path.write_text(acquisition_receipts(staged), encoding="utf-8")
        staged[root / _ACQUISITION_PATH] = receipt_path

        with _publication_lock(root):
            _recover_pending(root, relative_paths)
            backups = _backup_outputs(root, staging, staged)
            cleanup = False
            try:
                _install_journal(root, staging, relative_paths, backups)
                for path, temporary in staged.items():
                    temporary.replace(path)
                (root / _PENDING_NAME).unlink()
            except BaseException:
                _recover_pending(root, relative_paths)
                cleanup = True
                raise
            cleanup = True
    finally:
        if cleanup:
            shutil.rmtree(staging, ignore_errors=True)
