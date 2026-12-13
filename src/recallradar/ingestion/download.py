"""Download the NHTSA flat files (public, no account needed) and unzip them into data/raw.

Only the monthly refresh calls this; on a PC the files are normally downloaded by hand (see README).
"""
import shutil
import time
import urllib.request
import zipfile
from datetime import UTC, datetime
from pathlib import Path

from recallradar.utils.logger import get_logger

log = get_logger("download")
BASE = "https://static.nhtsa.gov/odi/ffdd/"
FILES = {"cmpl/FLAT_CMPL.zip": "FLAT_CMPL.txt", "rcl/FLAT_RCL_PRE_2010.zip": "FLAT_RCL_PRE_2010.txt",
         "rcl/FLAT_RCL_POST_2010.zip": "FLAT_RCL_POST_2010.txt", "inv/FLAT_INV.zip": "FLAT_INV.txt"}
DATE_FILE = "DOWNLOAD_DATE.txt"


def fetch(url: str, target: Path, tries: int = 4, opener=urllib.request.urlopen) -> int:
    """Stream one file to disk, trying again after a pause when the connection fails. Returns its size in bytes."""
    if not url.startswith(BASE):
        raise ValueError(f"Only files from {BASE} are downloaded, not {url}")
    for attempt in range(1, tries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "RecallRadar-refresh"})
            with opener(request, timeout=120) as response, open(target, "wb") as out:  # nosec B310 - the address is checked above
                shutil.copyfileobj(response, out, length=1 << 20)
            return target.stat().st_size
        except OSError as err:
            if attempt == tries:
                raise
            log.warning("Download of %s failed (%s), try %d of %d in %d s", url, err, attempt + 1, tries, 15 * attempt)
            time.sleep(15 * attempt)
    return 0


def unzip_one(archive: Path, name: str, folder: Path) -> Path:
    """Take the one expected text file out of the archive; never write outside the folder."""
    with zipfile.ZipFile(archive) as z:
        member = next((m for m in z.namelist() if Path(m).name == name), None)
        if member is None:
            raise ValueError(f"{archive.name} does not contain {name}")
        with z.open(member) as src, open(folder / name, "wb") as out:
            shutil.copyfileobj(src, out, length=1 << 20)
    return folder / name


def download_all(folder: Path) -> str:
    """All four files; returns the download date (UTC) that the dashboard shows."""
    folder.mkdir(parents=True, exist_ok=True)
    for path, name in FILES.items():
        start, archive = time.time(), folder / Path(path).name
        size = fetch(BASE + path, archive)
        text = unzip_one(archive, name, folder)
        archive.unlink()
        log.info("Downloaded %s: %.0f MB zipped, %.0f MB unzipped, %.0f s", name, size / 1e6, text.stat().st_size / 1e6,
                 time.time() - start, extra={"file": name, "zipped_mb": round(size / 1e6, 1)})
    now = datetime.now(UTC)
    (folder / DATE_FILE).write_text(f"downloaded {now:%Y-%m-%d %H:%M} UTC\n", encoding="utf-8")
    return f"{now:%Y-%m-%d}"


def download_date(folder: Path) -> str:
    """The date written next to the raw files, e.g. 2026-12-12."""
    return (folder / DATE_FILE).read_text(encoding="utf-8").split()[1]
