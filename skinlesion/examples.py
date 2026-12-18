"""Precompute gallery explanations so the sample lab works without a Python server."""

import json
import torch
from skinlesion.analysis import explain, decode
from skinlesion.config import ROOT

if __name__ == "__main__":
    torch.set_num_threads(2)
    folder = ROOT / "web/public"
    data = json.loads((folder / "lab.json").read_text())
    for case in data["cases"]:
        path = folder / "cases" / case["id"]
        image = decode(path.with_suffix(".jpg").read_bytes())
        results = [explain(image, m) for m in (0, 1)]
        for m, out in enumerate(results):
            assert abs(out["score"] - data["models"][m]["scores"][case["index"]]) < 1e-4
        path.with_suffix(".json").write_text(json.dumps(results))
