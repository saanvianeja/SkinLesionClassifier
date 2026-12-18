"""Limited-data architecture comparison. Frozen features, identical training rows."""

import csv, random, json, sys
from pathlib import Path
from collections import Counter

import numpy as np
import torch
from PIL import Image
from torchvision import models
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from skinlesion.config import ROOT, SPLITS_DIR
from skinlesion.transforms import eval_transforms


def subset():
    rows = list(csv.DictReader(open(SPLITS_DIR / "train.csv")))
    random.Random(42).shuffle(rows)
    unique = {}
    counts = Counter()
    for r in rows:
        if r["lesion_id"] not in unique and counts[r["dx"]] < 300:
            unique[r["lesion_id"]] = r
            counts[r["dx"]] += 1
    return list(unique.values())


def run(folder):
    train = subset()
    val = list(csv.DictReader(open(SPLITS_DIR / "val.csv")))
    torch.set_num_threads(3)
    transform = eval_transforms()
    results = []
    for name, create in [
        ("EfficientNet-B0", models.efficientnet_b0),
        ("ResNet-50", models.resnet50),
        ("ConvNeXt Tiny", models.convnext_tiny),
    ]:
        model = create(weights="DEFAULT").eval()
        if name == "ResNet-50":
            model.fc = torch.nn.Identity()
        else:
            model.classifier[-1] = torch.nn.Identity()

        def encode(split, rows):
            with torch.inference_mode():
                features = []
                for i in range(0, len(rows), 16):
                    images = [
                        transform(
                            Image.open(
                                folder / split / (r["image_id"] + ".jpg")
                            ).convert("RGB")
                        )
                        for r in rows[i : i + 16]
                    ]
                    features.append(model(torch.stack(images)).numpy())
            return np.concatenate(features)

        x = encode("train", train)
        v = encode("val", val)
        binary = LogisticRegression(max_iter=1000, class_weight="balanced").fit(
            x, [int(r["label"]) for r in train]
        )
        multi = LogisticRegression(max_iter=1000, class_weight="balanced").fit(
            x, [r["dx"] for r in train]
        )
        results.append(
            dict(
                name=name,
                n=len(x),
                auc=roc_auc_score(
                    [int(r["label"]) for r in val], binary.predict_proba(v)[:, 1]
                ),
                macro=balanced_accuracy_score([r["dx"] for r in val], multi.predict(v)),
            )
        )
        print(results[-1], flush=True)
        (ROOT / "web/public/probes.json").write_text(json.dumps(results))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
