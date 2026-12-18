"""Experimental similarity gate using a disjoint HAM training reference/calibration split."""

import sys
from pathlib import Path
import torch
import numpy as np
from PIL import Image
from skinlesion.probes import subset
from skinlesion.analysis import checkpoint
from skinlesion.transforms import eval_transforms
from skinlesion.config import ARTIFACTS_DIR


def fit(folder):
    rows = subset()
    model, sha = checkpoint(1)
    transform = eval_transforms()
    torch.set_num_threads(2)
    vectors = []
    with torch.inference_mode():
        for i in range(0, len(rows), 16):
            batch = torch.stack(
                [
                    transform(
                        Image.open(folder / (r["image_id"] + ".jpg")).convert("RGB")
                    )
                    for r in rows[i : i + 16]
                ]
            )
            vectors.append(
                torch.nn.functional.normalize(
                    model.features(batch).mean((2, 3))
                ).numpy()
            )
    x = np.concatenate(vectors)
    center = x[:1000].mean(axis=0)
    center /= np.linalg.norm(center)
    cutoff = np.quantile(x[1000:] @ center, 0.01, method="lower")
    print("Similarity cutoff", cutoff)
    np.savez(ARTIFACTS_DIR / "reference.npz", center=center, cutoff=cutoff, sha=sha)


if __name__ == "__main__":
    fit(Path(sys.argv[1]))
