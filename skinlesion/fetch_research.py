"""Optional, noncommercial reproduction data. Never fetch the held-out test images."""

import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

from skinlesion.config import SPLITS_DIR
from skinlesion.external import select
from skinlesion.probes import subset


def download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    temp = path.with_suffix(path.suffix + ".part")
    subprocess.run(
        ["curl", "-fsSL", "--retry", "3", "--max-time", "90", url, "-o", str(temp)],
        check=True,
    )
    temp.replace(path)


def fetch(folder):
    for name in ["GroundTruth", "Metadata"]:
        download(
            "https://isic-archive.s3.amazonaws.com/challenges/2019/ISIC_2019_Training_"
            + name
            + ".csv",
            folder / (name + ".csv"),
        )
    for split, rows in [
        ("val", list(csv.DictReader((SPLITS_DIR / "val.csv").open()))),
        ("train", subset()),
        ("bcn", select(folder)),
    ]:
        print(f"Fetching {len(rows)} {split} images", flush=True)

        def fetch_one(row):
            name = row["image_id"] + ".jpg"
            download(
                "https://isic-archive.s3.us-east-1.amazonaws.com/images/" + name,
                folder / split / name,
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(fetch_one, rows))


if __name__ == "__main__":
    fetch(Path(sys.argv[1]))
