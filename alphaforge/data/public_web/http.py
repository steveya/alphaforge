from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Mapping, Optional
from urllib.error import HTTPError
from urllib.parse import SplitResult, urlencode, urlsplit
from urllib.request import Request, urlopen
from uuid import UUID, uuid4

_CREDENTIAL_HEADERS = frozenset({
    "authorization", "proxy-authorization", "cookie", "username", "password", "token", "x-api-key",
})
_MAX_RECEIPT_HEADER = 2048


def _endpoint(parsed: SplitResult) -> str:
    host = parsed.netloc.rsplit("@", 1)[-1]
    return parsed._replace(netloc=host, query="", fragment="").geturl()


@dataclass(frozen=True)
class HttpAcquisition:
    """An acquired response and its original successful retrieval time."""

    payload: bytes
    retrieved_at: datetime
    sha256: str
    acquisition_id: str


class CachedHttpClient:
    def __init__(
        self,
        *,
        cache_dir: str | Path | None = None,
        user_agent: str = "alphaforge/public-web",
        timeout_seconds: int = 30,
        retries: int = 3,
        backoff_seconds: float = 1.0,
        cache_partition: str = "monthly",
    ) -> None:
        self.cache_dir = Path(cache_dir or Path.home() / ".cache/alphaforge/public_web")
        self.user_agent = user_agent
        self.timeout_seconds = timeout_seconds
        self.retries = retries
        self.backoff_seconds = backoff_seconds
        self.cache_partition = cache_partition

    def _cache_path(
        self,
        *,
        source: str,
        artifact_name: str,
        url: str,
        params: Optional[Mapping[str, str]] = None,
        data: bytes | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> Path:
        query = urlencode(sorted((params or {}).items()))
        digest = hashlib.sha256(f"{url}?{query}".encode())
        if data is not None or headers:
            request_headers = sorted((name.lower(), value) for name, value in (headers or {}).items())
            digest.update(json.dumps([data is not None, request_headers]).encode())
            if data is not None:
                digest.update(data)
        cache_key = digest.hexdigest()[:12]
        if self.cache_partition == "monthly":
            today = time.gmtime()
            source_dir = (
                self.cache_dir / source / str(today.tm_year) / f"{today.tm_mon:02d}"
            )
        else:
            source_dir = self.cache_dir / source
        source_dir = source_dir / ".responses-v1"
        safe_name = artifact_name.replace(os.sep, "_")
        return source_dir / f"{cache_key}_{safe_name}"

    def get_bytes(
        self,
        *,
        url: str,
        source: str,
        artifact_name: str,
        params: Optional[Mapping[str, str]] = None,
        force: bool = False,
        data: bytes | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> bytes:
        return self.get_response(
            url=url, source=source, artifact_name=artifact_name, params=params,
            force=force, data=data, headers=headers,
        ).payload

    def get_response(
        self,
        *,
        url: str,
        source: str,
        artifact_name: str,
        params: Optional[Mapping[str, str]] = None,
        force: bool = False,
        data: bytes | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> HttpAcquisition:
        """Read a verified cached response or acquire a new response version."""
        parsed = urlsplit(url)
        query = "&".join(part for part in (parsed.query, urlencode(params or {})) if part)
        full_url = parsed._replace(query=query, fragment="").geturl()
        path = self._cache_path(
            source=source,
            artifact_name=artifact_name,
            url=url,
            params=params,
            data=data,
            headers=headers,
        )

        if not force:
            cached = self._read_cache_file(path)
            if cached is not None:
                return cached

        payload = self._download_with_retry(full_url, data=data, headers=headers)
        response = HttpAcquisition(
            payload=payload,
            retrieved_at=datetime.fromtimestamp(time.time(), tz=timezone.utc),
            sha256=hashlib.sha256(payload).hexdigest(),
            acquisition_id=uuid4().hex,
        )
        self._write_cache_file(path, response)
        return response

    def get_cached_response(
        self, *, url: str, source: str, artifact_name: str,
        params: Optional[Mapping[str, str]] = None,
    ) -> HttpAcquisition | None:
        """Read a verified cached GET response without downloading it."""
        return self._read_cache_file(
            self._cache_path(url=url, source=source, artifact_name=artifact_name, params=params)
        )

    # Preserve the built-in readers so source adapters can recognize overrides.
    _default_get_bytes = get_bytes
    _default_get_response = get_response

    @staticmethod
    def _read_cache_file(path: Path) -> HttpAcquisition | None:
        try:
            with path.open("rb") as handle:
                header = handle.readline(_MAX_RECEIPT_HEADER + 1)
                if len(header) > _MAX_RECEIPT_HEADER or not header.endswith(b"\n"):
                    return None
                metadata = json.loads(header)
                uuid_hex = metadata["acquisition_id"]
                if not isinstance(uuid_hex, str):
                    return None
                acquired_at = datetime.fromisoformat(metadata["retrieved_at"])
                acquisition_id = UUID(hex=uuid_hex).hex
                sha256 = metadata["sha256"]
                if acquired_at.utcoffset() != timedelta(0) or not isinstance(sha256, str):
                    return None
                payload = handle.read()
        except (FileNotFoundError, KeyError, TypeError, ValueError):
            return None

        if hashlib.sha256(payload).hexdigest() != sha256:
            return None
        return HttpAcquisition(payload, acquired_at, sha256, acquisition_id)

    @staticmethod
    def _write_cache_file(path: Path, response: HttpAcquisition) -> None:
        metadata = {
            "retrieved_at": response.retrieved_at.isoformat(),
            "sha256": response.sha256,
            "acquisition_id": response.acquisition_id,
        }
        # Readers see the old or new complete entry through a single file open.
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                handle.write(json.dumps(metadata).encode() + b"\n")
                handle.write(response.payload)
                handle.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)

    def _download_with_retry(
        self, url: str, *, data: bytes | None = None, headers: Mapping[str, str] | None = None
    ) -> bytes:
        last_error: Exception | None = None
        for attempt in range(1, self.retries + 1):
            try:
                req = Request(url, data=data, headers={"User-Agent": self.user_agent})
                for name, value in (headers or {}).items():
                    if name.lower() in _CREDENTIAL_HEADERS:
                        req.add_unredirected_header(name, value)
                    else:
                        req.add_header(name, value)
                with urlopen(req, timeout=self.timeout_seconds) as resp:
                    return resp.read()
            except Exception as exc:
                last_error = exc
                if attempt < self.retries:
                    time.sleep(self.backoff_seconds * attempt)
        if last_error is None:
            raise RuntimeError("download failed with unknown error")
        reason = f"HTTP {last_error.code}" if isinstance(last_error, HTTPError) else type(last_error).__name__
        raise RuntimeError(f"download failed for {_endpoint(urlsplit(url))}: {reason}") from None
