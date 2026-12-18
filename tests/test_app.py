from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import csv
import json
import numpy as np
import pytest
import torch
from PIL import Image
from fastapi.testclient import TestClient
from skinlesion.api import app
from skinlesion.analysis import checkpoint, decode, explain, MAX_BYTES
from skinlesion.config import ROOT, DECISION_THRESHOLD, SPLITS_DIR
from skinlesion.inference import predict_from_pil
from skinlesion.final_test import _bootstrap_ci

public = ROOT / "web/public"
data = json.loads((public / "lab.json").read_text())
cases = data["cases"]
client = TestClient(app)


def sample(i=0):
    return (public / "cases" / (cases[i]["id"] + ".jpg")).read_bytes()


def send(body, index=0):
    return client.post(
        "/api/analyze",
        params={"model": index},
        headers={"Content-Type": "application/octet-stream"},
        content=body,
    )


def test_health_and_gallery():
    assert client.get("/api/health").json()["versions"] == [
        m["sha"] for m in data["models"]
    ]
    assert data["threshold"] == DECISION_THRESHOLD
    assert len(data["labels"]) == 1500
    for case in cases:
        out = json.loads((public / "cases" / (case["id"] + ".json")).read_text())
        for i, r in enumerate(out):
            assert r["score"] == pytest.approx(
                data["models"][i]["scores"][case["index"]], abs=1e-4
            )
            assert r["version"] == data["models"][i]["sha"]
            assert np.array(r["maps"]).shape == (2, 7, 7)
            assert np.isfinite(r["maps"]).all()


def test_splits():
    seen = set()
    for split in ("train", "val", "test"):
        ids = {
            r["lesion_id"] for r in csv.DictReader(open(SPLITS_DIR / (split + ".csv")))
        }
        assert not seen.intersection(ids)
        seen.update(ids)
    assert len(seen) == 7470


@pytest.mark.parametrize("size", [(20, 20), (224, 224), (4001, 3000)])
def test_reject(size):
    b = BytesIO()
    Image.new("RGB", size, "white").save(b, "PNG")
    assert send(b.getvalue()).status_code == 422


def test_bad_input():
    assert send(b"not an image").status_code == 422
    assert send(b"a" * (MAX_BYTES + 1)).status_code == 413
    assert send(sample(), 2).status_code == 400
    assert client.post("/api/analyze", content=sample()).status_code == 400


@pytest.mark.parametrize("m", [0, 1])
def test_real_image(m):
    out = send(sample(2), m)
    assert out.status_code == 200 and out.headers["cache-control"] == "no-store"
    baseline = predict_from_pil(
        decode(sample(2)), model=checkpoint(m)[0], device=torch.device("cpu")
    )
    assert out.json()["score"] == pytest.approx(
        baseline["malignant_probability"], abs=1e-5
    )
    assert isinstance(out.json()["unstable"], bool)


def test_concurrency():
    def run(i):
        return explain(decode(sample(i)))

    with ThreadPoolExecutor(2) as pool:
        for i, r in enumerate(pool.map(run, [0, 1, 2, 3])):
            assert r["score"] == pytest.approx(
                data["models"][0]["scores"][cases[i]["index"]], abs=1e-4
            )
            assert np.allclose(r["maps"], run(i)["maps"], atol=1e-4)
    assert all(p.grad is None for p in checkpoint(0)[0].parameters())


def test_cluster_bootstrap():
    r = _bootstrap_ci(
        np.array([0, 0, 1, 1]),
        np.array([0, 0.1, 0.8, 0.9]),
        DECISION_THRESHOLD,
        50,
        42,
        ["a", "a", "b", "b"],
    )
    assert r["unit"] == "lesion"
    assert r["roc_auc"]["mean"] == 1
