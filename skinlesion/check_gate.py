"""Report coverage and flip instability separately from the ungated benchmark."""

import csv, json, sys
from pathlib import Path
import torch
from PIL import Image
from skinlesion.analysis import checkpoint, reference, decode
from skinlesion.config import SPLITS_DIR, ROOT, DECISION_THRESHOLD
from skinlesion.transforms import eval_transforms


def evaluate(folder):
    torch.set_num_threads(3)
    center, cutoff = reference()
    transform = eval_transforms()
    rows = list(csv.DictReader((SPLITS_DIR / "val.csv").open()))
    selected = []
    for r in rows:
        try:
            decode((folder / (r["image_id"] + ".jpg")).read_bytes())
        except ValueError:
            continue
        selected.append(r)
    accepted = unstable = missed = 0
    with torch.inference_mode():
        for start in range(0, len(selected), 16):
            chunk = selected[start : start + 16]
            x = torch.stack(
                [
                    transform(
                        Image.open(folder / (r["image_id"] + ".jpg")).convert("RGB")
                    )
                    for r in chunk
                ]
            )
            z = checkpoint(1)[0].features(x).mean((2, 3))
            keep = (torch.nn.functional.normalize(z) @ center) >= cutoff
            accepted += int(keep.sum())
            missed += sum(int(r["label"]) for i, r in enumerate(chunk) if not keep[i])
            model = checkpoint(0)[0]
            pos = model(x).softmax(1)[:, 1] >= DECISION_THRESHOLD
            flip = model(x.flip(3)).softmax(1)[:, 1] >= DECISION_THRESHOLD
            unstable += int(((pos != flip) & keep).sum())
    report = dict(
        n=len(rows),
        quality_rejected=len(rows) - len(selected),
        accepted=accepted,
        unstable=unstable,
        positive_similarity_rejections=missed,
    )
    print(report)
    (ROOT / "web/public/gate.json").write_text(json.dumps(report))


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
