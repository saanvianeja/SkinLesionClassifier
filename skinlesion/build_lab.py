"""Rebuild the educational dashboard from validation images only."""

import argparse
import csv
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

from skinlesion.config import (
    ROOT,
    SPLITS_DIR,
    FINETUNED_PATH,
    FROZEN_BASELINE_PATH,
    DECISION_THRESHOLD,
)
from skinlesion.labels import DX_TO_NAME
from skinlesion.model import load_model
from skinlesion.transforms import eval_transforms


def build(folder: Path):
    rows = list(csv.DictReader((SPLITS_DIR / "val.csv").open()))
    files = [
        folder / (r["image_id"] + ".jpg")
        if (folder / (r["image_id"] + ".jpg")).exists()
        else folder / r["image_path"]
        for r in rows
    ]
    y = np.array([int(r["label"]) for r in rows])
    result = {
        "threshold": DECISION_THRESHOLD,
        "names": DX_TO_NAME,
        "models": [],
        "labels": y.tolist(),
        "dx": [r["dx"] for r in rows],
        "sex": [r["sex"] for r in rows],
        "cases": [],
    }
    torch.set_num_threads(4)
    transform = eval_transforms()
    for path in [FINETUNED_PATH, FROZEN_BASELINE_PATH]:
        model, _ = load_model(path)
        scores = []
        elapsed = 0
        with torch.inference_mode():
            for i in range(0, len(rows), 16):
                batch = torch.stack(
                    [transform(Image.open(p).convert("RGB")) for p in files[i : i + 16]]
                )
                start = time.perf_counter()
                scores.extend(model(batch).softmax(1)[:, 1].tolist())
                elapsed += time.perf_counter() - start
        summary = dict(
            auc=roc_auc_score(y, scores),
            ap=average_precision_score(y, scores),
            brier=brier_score_loss(y, scores),
            ms=1000 * elapsed / len(y),
            sha=hashlib.sha256(path.read_bytes()).hexdigest(),
            size=path.stat().st_size,
        )
        print(summary, flush=True)
        result["models"].append(dict(**summary, scores=scores))
    scores = np.array(result["models"][0]["scores"])
    used = set()
    for dx in DX_TO_NAME:
        for correct in (True, False):
            candidates = [
                i
                for i, r in enumerate(rows)
                if r["dx"] == dx
                and r["lesion_id"] not in used
                and ((scores[i] >= DECISION_THRESHOLD) == y[i]) == correct
            ]
            if not candidates:
                continue
            i = sorted(candidates, key=lambda j: scores[j])[len(candidates) // 2]
            used.add(rows[i]["lesion_id"])
            result["cases"].append(dict(id=rows[i]["image_id"], index=i))
    (ROOT / "web/public/lab.json").write_text(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    build(parser.parse_args().folder)
