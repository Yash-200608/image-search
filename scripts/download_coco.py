import zipfile
from pathlib import Path

import httpx

ROOT = Path("data/coco")
FILES = {
    "val2017.zip": "http://images.cocodataset.org/zips/val2017.zip",
    "annotations.zip": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
}


def download(url: str, target: Path) -> None:
    if target.exists():
        return
    partial = target.with_suffix(".part")
    with httpx.stream("GET", url, timeout=120, follow_redirects=True) as response:
        response.raise_for_status()
        with partial.open("wb") as handle:
            for chunk in response.iter_bytes(1 << 20):
                handle.write(chunk)
    partial.rename(target)


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        download(url, ROOT / name)
        print("downloaded", name, flush=True)
    with zipfile.ZipFile(ROOT / "val2017.zip") as archive:
        archive.extractall(ROOT)
    with zipfile.ZipFile(ROOT / "annotations.zip") as archive:
        archive.extract("annotations/instances_val2017.json", ROOT)
    print("ready", len(list((ROOT / "val2017").glob("*.jpg"))), "images")


if __name__ == "__main__":
    main()
