"""Same-origin local application. Uploads and responses are never written to disk."""

import logging
from threading import BoundedSemaphore
from time import monotonic
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from skinlesion.analysis import MAX_BYTES, decode, checked_analysis, checkpoint
from skinlesion.config import ROOT

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
slots = BoundedSemaphore(2)
torch.set_num_threads(2)
logger = logging.getLogger("uvicorn.error")


@app.middleware("http")
async def protect(request: Request, call_next):
    response = await call_next(request)
    response.headers.update(
        {
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Content-Security-Policy": "default-src 'self'; font-src 'self' data:; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'",
            "Cache-Control": "no-store",
        }
    )
    return response


@app.get("/api/health")
def health():
    try:
        return {"versions": [checkpoint(i)[1] for i in (0, 1)]}
    except (OSError, RuntimeError) as exc:
        raise HTTPException(
            503, "Model unavailable. Check the installed weights."
        ) from exc


@app.post("/api/analyze")
async def analyze(request: Request, model: int = 0):
    if (
        model not in (0, 1)
        or request.headers.get("content-type") != "application/octet-stream"
    ):
        raise HTTPException(400, "Use a supported model and binary image.")
    if not slots.acquire(blocking=False):
        raise HTTPException(429, "Both analysis slots are busy. Please retry shortly.")
    try:
        data = bytearray()
        async for part in request.stream():
            if len(data) + len(part) > MAX_BYTES:
                raise HTTPException(413, "Image exceeds 8 MiB.")
            data.extend(part)
        start = monotonic()
        image = await run_in_threadpool(decode, data)
        result = await run_in_threadpool(checked_analysis, image, model)
        logger.info(
            "Analysis model=%d duration_ms=%d", model, 1000 * (monotonic() - start)
        )
        return result
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except (OSError, RuntimeError) as exc:
        raise HTTPException(
            503, "Model unavailable. Check installed weights and retry."
        ) from exc
    finally:
        slots.release()


app.mount("/", StaticFiles(directory=ROOT / "web/dist", html=True, check_dir=False))
