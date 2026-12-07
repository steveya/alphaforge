from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Mapping, Optional
from urllib.error import HTTPError
from urllib.parse import SplitResult, urlencode, urlsplit
from urllib.request import Request, urlopen

_CREDENTIAL_HEADERS = frozenset({
    "authorization", "proxy-authorization", "cookie", "username", "password", "token", "x-api-key",
})

def _endpoint(parsed: SplitResult) -> str:
    host = parsed.netloc.rsplit("@", 1)[-1]
    return parsed._replace(netloc=host, query="", fragment="").geturl()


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
        source_dir.mkdir(parents=True, exist_ok=True)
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

        if path.exists() and not force:
            return path.read_bytes()

        payload = self._download_with_retry(full_url, data=data, headers=headers)
        self._write_cache_file(path, payload)
        metadata = {
            "url": _endpoint(parsed),
            "cached_at_epoch": time.time(),
        }
        self._write_cache_file(path.with_suffix(path.suffix + ".json"), json.dumps(metadata).encode())
        return payload

    @staticmethod
    def _write_cache_file(path: Path, content: bytes) -> None:
        # Readers may open the cache concurrently with a download or forced refresh.
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                handle.write(content)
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
