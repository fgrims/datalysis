"""Download and extract the public datasets into data/<name>/.

Only the Python standard library is used (urllib, zipfile). The script is idempotent:
an archive already downloaded is not downloaded again, and a dataset already extracted
(detected through a marker file) is not extracted again.

BiMoVE is not public and cannot be downloaded: place it by hand under data/bimove/
(see README.md).

Usage:
    python datasets/download.py                  # every public dataset
    python datasets/download.py pamap2 wisdm     # only some of them
    python datasets/download.py --list           # show names, URLs and target folders
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"  # archives are kept in <data-dir>/_downloads/


def _junk(member: str) -> bool:
    """macOS artefacts shipped inside some UCI archives."""
    return "__MACOSX" in member or member.endswith(".DS_Store")


# --------------------------------------------------------------------------- extractors
def extract_all_nested(zip_path: Path, dest: Path, max_nesting: int = 3) -> None:
    """Extract everything, then recursively extract any .zip found inside (PAMAP2 and
    UCI HAR ship the real data in a zip nested inside the downloaded one)."""
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            if not _junk(member):
                zf.extract(member, dest)
    for depth in range(max_nesting):
        nested = list(dest.rglob("*.zip"))
        if not nested:
            break
        print(f"  {len(nested)} nested zip(s) found (level {depth + 1}), extracting...")
        for nested_zip in nested:
            with zipfile.ZipFile(nested_zip) as zf:
                for member in zf.namelist():
                    if not _junk(member):
                        zf.extract(member, nested_zip.parent)
            nested_zip.unlink()


def extract_wisdm(zip_path: Path, dest: Path) -> None:
    """The outer WISDM zip contains a nested wisdm-dataset.zip (~300 MB) that also holds
    precomputed features (arff_files/) and C++ sources (arffmagic-master/), not needed
    here: only raw/, README.txt and activity_key.txt are extracted."""
    keep = ("wisdm-dataset/raw/", "wisdm-dataset/README.txt", "wisdm-dataset/activity_key.txt")
    with zipfile.ZipFile(zip_path) as outer:
        nested = [n for n in outer.namelist() if n.endswith(".zip")]
        if not nested:
            raise RuntimeError(f"no nested zip found in {zip_path} (unexpected format)")
        print(f"  nested zip: {nested[0]}, extracting only raw/ + README + activity_key...")
        tmp_nested = dest / "_nested.zip"
        with outer.open(nested[0]) as src, open(tmp_nested, "wb") as dst:
            shutil.copyfileobj(src, dst)
    with zipfile.ZipFile(tmp_nested) as inner:
        for member in inner.namelist():
            if not _junk(member) and member.startswith(keep):
                inner.extract(member, dest)
    tmp_nested.unlink()


def extract_usc_had(zip_path: Path, dest: Path) -> None:
    """The USC-HAD zip is not nested: it holds a "USC-HAD/" folder with Subject1..14/ and
    two MATLAB plotting scripts. The "USC-HAD/" prefix is stripped so that the data end
    up directly in data/usc_had/SubjectN/."""
    prefix = "USC-HAD/"
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            if _junk(member) or not member.startswith(prefix):
                continue
            rel = member[len(prefix):]
            if not rel or rel.endswith("/"):
                continue
            target = dest / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)


def extract_opportunity(zip_path: Path, dest: Path) -> None:
    """The OPPORTUNITY zip also contains doc/ (PDFs) and scripts/ (MATLAB baselines):
    only dataset/ and the README are extracted."""
    keep = ("OpportunityUCIDataset/dataset/", "OpportunityUCIDataset/README")
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            if _junk(member) or member.endswith("/") or not member.startswith(keep):
                continue
            zf.extract(member, dest)


# --------------------------------------------------------------------------- registry
# marker: glob pattern (relative to data/<name>/) whose presence means "already extracted"
DATASETS = {
    "pamap2": {
        "url": "https://archive.ics.uci.edu/static/public/231/pamap2+physical+activity+monitoring.zip",
        "marker": "**/subject*.dat",
        "extract": extract_all_nested,
    },
    "uci_har": {
        "url": "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip",
        "marker": "**/X_train.txt",
        "extract": extract_all_nested,
    },
    "wisdm": {
        "url": "https://archive.ics.uci.edu/static/public/507/"
               "wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset.zip",
        "marker": "wisdm-dataset/raw/phone/accel/data_1600_accel_phone.txt",
        "extract": extract_wisdm,
    },
    "usc_had": {
        "url": "https://sipi.usc.edu/had/USC-HAD.zip",
        "marker": "Subject1/a1t1.mat",
        "extract": extract_usc_had,
    },
    "opportunity": {
        "url": "https://archive.ics.uci.edu/static/public/226/opportunity+activity+recognition.zip",
        "marker": "OpportunityUCIDataset/dataset/S1-ADL1.dat",
        "extract": extract_opportunity,
    },
}


def is_extracted(name: str, data_dir: Path = DATA_DIR) -> bool:
    return any((data_dir / name).glob(DATASETS[name]["marker"]))


def download(url: str, zip_path: Path) -> None:
    if zip_path.exists():
        print(f"[skip] {zip_path} already present, not downloading again")
        return
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = zip_path.with_suffix(zip_path.suffix + ".part")

    def _report(block_num: int, block_size: int, total_size: int) -> None:
        if block_num % 500 != 0:
            return
        done = block_num * block_size
        if total_size > 0:
            print(f"  {done / 1e6:.1f} MB / {total_size / 1e6:.1f} MB ({min(100, done * 100 // total_size)}%)",
                  flush=True)
        else:
            print(f"  {done / 1e6:.1f} MB", flush=True)

    print(f"Downloading {url}")
    urllib.request.urlretrieve(url, tmp_path, reporthook=_report)
    tmp_path.rename(zip_path)
    print(f"Downloaded {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")


def fetch(name: str, data_dir: Path = DATA_DIR, keep_zip: bool = True) -> None:
    spec = DATASETS[name]
    dest = data_dir / name
    print(f"=== {name}")
    if is_extracted(name, data_dir):
        print(f"[skip] already extracted in {dest}")
        return
    zip_path = data_dir / "_downloads" / f"{name}.zip"
    download(spec["url"], zip_path)
    dest.mkdir(parents=True, exist_ok=True)
    print(f"Extracting into {dest}")
    spec["extract"](zip_path, dest)
    if not is_extracted(name, data_dir):
        raise RuntimeError(f"{name}: extraction finished but marker {spec['marker']!r} not found in {dest}")
    print(f"Extracted {name}")
    if not keep_zip:
        zip_path.unlink()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help=f"datasets to fetch (default: all of {', '.join(DATASETS)})")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR, help="where to put the datasets (default: data/)")
    ap.add_argument("--delete-zip", action="store_true", help="delete the downloaded archive after extraction")
    ap.add_argument("--list", action="store_true", help="list the downloadable datasets and exit")
    a = ap.parse_args()

    if a.list:
        for n, s in DATASETS.items():
            print(f"{n:12s} -> data/{n}/   {s['url']}")
        print("bimove       -> data/bimove/   (not public: copy it by hand)")
        return 0
    names = a.names or list(DATASETS)
    unknown = [n for n in names if n not in DATASETS]
    if unknown:
        print(f"[error] unknown or non-downloadable dataset(s): {unknown}. Available: {list(DATASETS)}",
              file=sys.stderr)
        return 1
    for n in names:
        fetch(n, data_dir=a.data_dir, keep_zip=not a.delete_zip)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
