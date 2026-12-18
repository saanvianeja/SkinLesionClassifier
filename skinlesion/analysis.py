"""Bounded image decoding and request-local attribution for MobileNetV2."""

from io import BytesIO
from functools import lru_cache
import hashlib
import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from skinlesion.config import FINETUNED_PATH, FROZEN_BASELINE_PATH, DECISION_THRESHOLD
from skinlesion.inference import preprocess_image
from skinlesion.model import load_model

MAX_BYTES = 8 * 1024 * 1024
PATHS = (FINETUNED_PATH, FROZEN_BASELINE_PATH)


def decode(data):
    if len(data) > MAX_BYTES:
        raise ValueError("Choose a JPEG or PNG under 8 MiB.")
    try:
        with Image.open(BytesIO(data), formats=["JPEG", "PNG"]) as src:
            if (
                src.width * src.height > 12_000_000
                or min(src.size) < 224
                or getattr(src, "is_animated", False)
            ):
                raise ValueError(
                    "Use one still image, at least 224 px per side and at most 12 megapixels."
                )
            if "A" in src.mode or "transparency" in src.info:
                if src.convert("RGBA").getextrema()[3][0] < 255:
                    raise ValueError("Transparent images are unsupported.")
            image = ImageOps.exif_transpose(src).convert("RGB")
    except (
        UnidentifiedImageError,
        OSError,
        SyntaxError,
        Image.DecompressionBombError,
    ) as exc:
        raise ValueError("Cannot read this image. Try an intact JPEG or PNG.") from exc
    image.info.clear()
    gray = np.asarray(image.convert("L").resize((224, 224)), dtype=float)
    if gray.mean() < 28 or gray.mean() > 245 or gray.std() < 6:
        raise ValueError(
            "Insufficient contrast or extreme exposure. Choose another image."
        )
    if np.diff(gray, axis=0).std() + np.diff(gray, axis=1).std() < 2:
        raise ValueError("Too little detail to analyze. Choose a sharper image.")
    return image


@lru_cache(maxsize=2)
def checkpoint(index):
    path = PATHS[index]
    model, _ = load_model(path)
    model.requires_grad_(False)
    return model, hashlib.sha256(path.read_bytes()).hexdigest()


def explain(image, index=0):
    model, version = checkpoint(index)
    # Split before the final batch norm. No shared hooks or parameter gradients.
    with torch.no_grad():
        x = model.features[:-1](preprocess_image(image))
        last = model.features[-1]
        act = last[0](x)
    with torch.enable_grad():
        act.requires_grad_(True)
        features = last[2](last[1](act))
        logits = model.classifier(features.mean((2, 3)))[0]
        score = float(logits.detach().softmax(0)[1])
        maps = []
        for target in (0, 1):
            (grad,) = torch.autograd.grad(logits[target], act, retain_graph=target == 0)
            cam = (grad.mean((2, 3), keepdim=True) * act.detach()).sum(1)[0].relu()
            cam = cam - cam.min()
            maps.append((cam / cam.max().clamp_min(1e-12)).tolist())
    return dict(
        score=score,
        threshold=DECISION_THRESHOLD,
        version=version,
        maps=maps,
        width=image.width,
        height=image.height,
    )


@lru_cache(maxsize=1)
def reference():
    with np.load(PATHS[1].parent / "reference.npz", allow_pickle=False) as ref:
        if ref["sha"].item() != checkpoint(1)[1]:
            raise RuntimeError("Reference and checkpoint mismatch")
        return torch.from_numpy(ref["center"]), float(ref["cutoff"])


def checked_analysis(image, index=0):
    center, cutoff = reference()
    with torch.no_grad():
        batch = preprocess_image(image)
        vec = checkpoint(1)[0].features(batch).mean((2, 3))
        similarity = float(torch.nn.functional.normalize(vec)[0] @ center)
        if similarity < cutoff:
            raise ValueError(
                "Image differs from training examples. Analysis withheld. Choose a supported dermoscopic image."
            )
        flipped = float(checkpoint(index)[0](batch.flip(3)).softmax(1)[0, 1])
    output = explain(image, index)
    output["unstable"] = (flipped >= DECISION_THRESHOLD) != (
        output["score"] >= DECISION_THRESHOLD
    )
    return output
