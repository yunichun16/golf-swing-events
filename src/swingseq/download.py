"""Download GolfDB (labels + 160x160 clips, about 700 MB) and build data/annotations.json.

    uv run swingseq-data

Sources are the GolfDB authors' own: the labels from their GitHub repository and
the preprocessed clips from the Google Drive link in their README.
GolfDB is licensed CC BY-NC 4.0 (McNally et al., CVPR Workshops 2019).
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from . import prepare

MAT_URL = "https://raw.githubusercontent.com/wmcnally/golfdb/master/data/golfDB.mat"
DRIVE_ID = "1uBwRxFxW04EqG87VCoX3l6vXeV5T5JYJ"
VIDEOS_URL = f"https://drive.usercontent.google.com/download?id={DRIVE_ID}&export=download&confirm=t"
NUM_VIDEOS = 1400


def fetch(url: str, dest: Path) -> None:
    """Stream a URL to a file, with a progress line. Writes to .part first."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "swingseq-data"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(part, "wb") as f:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        while chunk := resp.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            pct = f" ({100 * done / total:.0f}%)" if total else ""
            print(f"\r  {dest.name}: {done / 1e6:.0f} MB{pct}", end="", flush=True)
    print()
    part.replace(dest)


def check_zip(path: Path) -> None:
    """Refuse anything that is not exactly the expected folder of numbered .mp4 clips."""
    if not zipfile.is_zipfile(path):
        raise SystemExit(
            f"{path} is not a zip file. Google Drive may have returned an error page "
            f"(for example a download quota). Download videos_160.zip by hand from the link in "
            f"the GolfDB README and place it at {path}, then run this again."
        )
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
    bad = [n for n in names if not (n.startswith("videos_160/") and n.endswith(".mp4") and n[11:-4].isdigit())]
    if bad:
        raise SystemExit(f"unexpected files in {path}, not extracting: {bad[:5]}")
    if len(names) != NUM_VIDEOS:
        raise SystemExit(f"expected {NUM_VIDEOS} clips in {path}, found {len(names)}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--keep-zip", action="store_true", help="keep videos_160.zip after extracting")
    args = p.parse_args()

    data = Path(args.data_dir)
    mat = data / "raw" / "golfDB.mat"
    archive = data / "raw" / "videos_160.zip"
    videos = data / "videos_160"

    if mat.exists():
        print(f"labels already present: {mat}")
    else:
        print("downloading labels")
        fetch(MAT_URL, mat)

    have = len(list(videos.glob("*.mp4"))) if videos.exists() else 0
    if have == NUM_VIDEOS:
        print(f"clips already present: {videos} ({have} files)")
    else:
        if not archive.exists():
            print("downloading clips (about 700 MB)")
            fetch(VIDEOS_URL, archive)
        check_zip(archive)
        print("extracting clips")
        if videos.exists():
            shutil.rmtree(videos)
        with zipfile.ZipFile(archive) as z:
            z.extractall(data)
        if not args.keep_zip:
            archive.unlink()

    print("building annotations")
    sys.argv = ["swingseq-prepare", "--mat", str(mat), "--videos", str(videos), "--out", str(data / "annotations.json")]
    prepare.main()


if __name__ == "__main__":
    main()
