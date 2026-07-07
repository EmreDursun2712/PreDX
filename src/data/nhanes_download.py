"""Download NHANES 2017-2018 (cycle J) XPT modules from CDC.

Robust against:
  * default User-Agent being blocked by CDC.
  * Old vs. new URL paths.
  * Silent "200 OK + HTML error page" responses (verified by magic bytes).
"""
from __future__ import annotations
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.config import NHANES_BASE_URL, NHANES_MODULES, NHANES_RAW

# Browser-like UA — CDC blocks the default Python-urllib UA.
HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/124.0 Safari/537.36"),
    "Accept": "*/*",
}

# Multiple URL patterns to try (CDC has moved files over time).
URL_PATTERNS = [
    NHANES_BASE_URL + "{m}.XPT",                                      # default (config)
    "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/{m}.xpt",  # newer
    "https://wwwn.cdc.gov/Nchs/Nhanes/2017-2018/{m}.xpt",             # lowercase ext
]


def _looks_like_xpt(data: bytes) -> bool:
    """SAS XPORT files start with 'HEADER RECORD*****LIBRARY' (printable ASCII).
    A 200 OK + HTML error page from CDC starts with '<'."""
    if len(data) < 80:
        return False
    head = data[:80]
    return head.startswith(b"HEADER RECORD")


def _fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def download_module(module: str, dest_dir: Path = NHANES_RAW) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    fpath = dest_dir / f"{module}.XPT"
    if fpath.exists() and fpath.stat().st_size > 0:
        # Re-validate: if it's a previously-saved HTML error page, redownload.
        head = fpath.read_bytes()[:80]
        if head.startswith(b"HEADER RECORD"):
            return fpath
        print(f"  cached file invalid ({len(head)} bytes head), redownloading")

    last_err: Exception | None = None
    for pattern in URL_PATTERNS:
        url = pattern.format(m=module)
        try:
            print(f"  GET {url}")
            data = _fetch(url)
            if _looks_like_xpt(data):
                fpath.write_bytes(data)
                return fpath
            else:
                snippet = data[:120].decode("utf-8", errors="replace").replace("\n", " ")
                print(f"     not an XPT file ({len(data)} bytes); head: {snippet!r}")
                last_err = ValueError(f"not an XPT file from {url}")
        except Exception as e:
            print(f"     {type(e).__name__}: {e}")
            last_err = e

    raise RuntimeError(f"All URL patterns failed for {module}: {last_err}")


def main():
    NHANES_RAW.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {len(NHANES_MODULES)} NHANES J modules -> {NHANES_RAW}")
    failures = []
    for m, desc in NHANES_MODULES.items():
        try:
            p = download_module(m)
            print(f"  OK   {m:8s} ({p.stat().st_size/1024:.0f} KB) - {desc}")
        except Exception as e:
            print(f"  FAIL {m:8s}: {e}")
            failures.append(m)
    if failures:
        print(f"\n{len(failures)} module(s) failed: {failures}")
        sys.exit(1)
    print("\nAll modules downloaded and validated.")


if __name__ == "__main__":
    main()
