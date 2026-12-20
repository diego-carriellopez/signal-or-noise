"""HTTP access that survives a TLS-intercepting antivirus proxy.

This machine runs an AVG filter that MITMs TLS. Its root CA lives in the Windows
certificate store, which certifi's bundle knows nothing about, so plain `requests`
fails every HTTPS call with CERTIFICATE_VERIFY_FAILED. `truststore` redirects
Python's SSL verification at the OS store and the problem disappears.

`curl` already trusts the OS store, so it is the fallback when truststore cannot
be imported or injected.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import requests

_INJECTED = False
_SESSION: requests.Session | None = None


def install() -> str:
    """Make HTTPS work in this process. Idempotent. Returns the mode in use."""
    global _INJECTED
    if _INJECTED:
        return "truststore"
    try:
        import truststore

        truststore.inject_into_ssl()
        _INJECTED = True
        return "truststore"
    except Exception:
        return "curl-fallback"


def session() -> requests.Session:
    """Shared connection-pooled session.

    The archive is thousands of small files. Without keep-alive each one pays a
    fresh TCP and TLS handshake, which dominates the transfer time and made a
    45-symbol panel build take about an hour. The pool is sized for the download
    thread count in `data.load_klines`.
    """
    global _SESSION
    install()
    if _SESSION is None:
        s = requests.Session()
        adapter = requests.adapters.HTTPAdapter(
            pool_connections=16, pool_maxsize=16, max_retries=2
        )
        s.mount("https://", adapter)
        s.mount("http://", adapter)
        _SESSION = s
    return _SESSION


def get(url: str, timeout: int = 60) -> bytes:
    """Fetch a URL, returning the raw body. Raises on any non-200."""
    try:
        r = session().get(url, timeout=timeout)
        r.raise_for_status()
        return r.content
    except requests.exceptions.SSLError:
        return _curl(url, timeout)


def download(url: str, dest: Path, timeout: int = 300) -> Path:
    """Stream a URL to `dest`. Writes to a .part file and renames, so an
    interrupted download never leaves a truncated file that looks complete."""
    install()
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    try:
        with requests.get(url, timeout=timeout, stream=True) as r:
            r.raise_for_status()
            with open(part, "wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
    except requests.exceptions.SSLError:
        part.write_bytes(_curl(url, timeout))
    part.replace(dest)
    return dest


def exists(url: str, timeout: int = 30) -> bool:
    """HEAD check. Used to probe which months an archive actually has."""
    install()
    try:
        return requests.head(url, timeout=timeout, allow_redirects=True).status_code == 200
    except requests.exceptions.SSLError:
        curl = shutil.which("curl")
        if curl is None:
            raise
        out = subprocess.run(
            [curl, "-sSI", "-m", str(timeout), url], capture_output=True, text=True
        )
        return " 200" in out.stdout.split("\n")[0]
    except requests.RequestException:
        return False


def _curl(url: str, timeout: int) -> bytes:
    curl = shutil.which("curl")
    if curl is None:
        raise RuntimeError(
            "TLS verification failed and curl is unavailable. "
            "Install truststore (`pip install truststore`) or curl."
        )
    out = subprocess.run(
        [curl, "-sSfL", "-m", str(timeout), url], capture_output=True
    )
    if out.returncode != 0:
        raise RuntimeError(f"curl failed for {url}: {out.stderr.decode()[:300]}")
    return out.stdout
