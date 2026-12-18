"""Exploratory BCN check using the ISIC 2019 challenge training metadata."""

import csv, random, json, sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score, confusion_matrix
from skinlesion.config import SPLITS_DIR, DECISION_THRESHOLD, ROOT
from skinlesion.analysis import checkpoint
from skinlesion.inference import preprocess_image


def select(folder):
    labels = {
        r["image"]: next(k for k, v in r.items() if v == "1.0")
        for r in csv.DictReader(open(folder / "GroundTruth.csv"))
    }
    excluded = {
        r["image_id"]
        for split in ("train", "val", "test")
        for r in csv.DictReader(open(SPLITS_DIR / f"{split}.csv"))
    }
    lesions = {}
    for r in csv.DictReader(open(folder / "Metadata.csv")):
        i = r["image"]
        if (
            r["lesion_id"].startswith("BCN_")
            and i not in excluded
            and labels[i] not in ("SCC", "UNK", "AK")
        ):
            lesions.setdefault(r["lesion_id"], dict(image_id=i, dx=labels[i]))
    return random.Random(42).sample(list(lesions.values()), 300)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    rows = select(folder)
    y = [int(r["dx"] in ("MEL", "BCC")) for r in rows]
    torch.set_num_threads(3)
    scores = []
    with torch.inference_mode():
        model = checkpoint(0)[0]
        for r in rows:
            with Image.open(folder / "bcn" / (r["image_id"] + ".jpg")) as im:
                scores.append(float(model(preprocess_image(im)).softmax(1)[0, 1]))
    tn, fp, fn, tp = (
        confusion_matrix(y, np.array(scores) >= DECISION_THRESHOLD).ravel().tolist()
    )
    report = dict(auc=roc_auc_score(y, scores), tn=tn, fp=fp, fn=fn, tp=tp, n=len(rows))
    print(report)
    (ROOT / "web/public/external.json").write_text(json.dumps(report))
