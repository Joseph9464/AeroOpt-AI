"""Fetch the archived NASA PCoE C-MAPSS FD001 and FD003 files; never generate substitutes."""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
from urllib.request import urlopen
from zipfile import ZipFile

URL = "https://zenodo.org/records/15346912/files/CMAPSSData.zip?download=1"
MD5 = "79a22f36e80606c69d0e9e4da5bb2b7a"
NAMES = tuple(f"{part}_{subset}.txt" for subset in ("FD001", "FD003") for part in ("train", "test", "RUL"))


def acquire(destination):
    with urlopen(URL, timeout=90) as response:
        payload = response.read(30_000_001)
    if len(payload) > 30_000_000 or hashlib.md5(payload).hexdigest() != MD5:
        raise ValueError("Archive size or published MD5 mismatch")
    files = {}
    with ZipFile(io.BytesIO(payload)) as archive:
        for name in NAMES:
            matches = [info for info in archive.infolist() if PurePosixPath(info.filename).name == name]
            if len(matches) != 1 or matches[0].file_size > 30_000_000:
                raise ValueError(f"Expected exactly one bounded archive member: {name}")
            files[name] = archive.read(matches[0])
    destination.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        path = destination / name
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"Refusing to overwrite different data at {path}")
    for name, data in files.items():
        (destination / name).write_bytes(data)
    manifest = {"source": URL, "record":"https://zenodo.org/records/15346912",
                "archive_md5": MD5, "archive_sha256": hashlib.sha256(payload).hexdigest(),
                "file_sha256": {name:hashlib.sha256(data).hexdigest() for name,data in files.items()}}
    (destination / "provenance.json").write_text(json.dumps(manifest, indent=2),encoding="utf-8")
    print(json.dumps(manifest,indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--destination",type=Path,default=Path("data/nasa_fd001"))
    acquire(parser.parse_args().destination)
