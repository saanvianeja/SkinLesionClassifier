"""End-to-end smoke test of both the local upload flow and the standalone demo."""

import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def check(browser, url, offline=False):
    page = browser.new_page(offline=offline)
    errors = []
    page.on("pageerror", lambda exc: errors.append(str(exc)))
    page.goto(url)
    page.set_default_timeout(30000)

    def btn(name):
        return page.get_by_role("button", name=name, exact=True)

    page.locator("canvas").wait_for()
    assert page.locator(".layer img").evaluate("i => i.naturalWidth") > 0
    original = page.locator(".file").inner_text()
    btn("Next case").click()
    assert page.locator(".file").inner_text() != original
    btn("Previous case").click()
    assert page.locator(".file").inner_text() == original
    page.locator("canvas").wait_for()
    btn("Expand image").click()
    page.locator("dialog[open] canvas").wait_for()
    page.get_by_label("Compare original and heatmap").press("ArrowRight")
    assert page.get_by_label("Compare original and heatmap").input_value() == "51"
    page.keyboard.press("Escape")
    btn("Expand image").wait_for()
    btn("Dark mode").click()
    btn("Reveal dataset label").click()
    btn("Zoom in").click()
    btn("Reset view").click()
    btn("Heatmap").click()
    page.get_by_label("Checkpoint").select_option("1")
    page.locator("canvas").wait_for()
    with page.expect_download() as pdf:
        btn("Download PDF report").click()
    assert pdf.value.path().read_bytes().startswith(b"%PDF")
    btn("Case library").click()
    assert page.locator(".gallery button").count() == 14
    search = page.get_by_label("Search cases")
    search.fill("Melanoma")
    assert page.locator(".gallery button").count() == 2
    search.fill("no such case")
    btn("Clear filters").click()
    btn("False negative").click()
    assert page.locator(".gallery button").count() == 3
    page.locator(".gallery button").first.click()
    btn("Model lab").click()
    page.get_by_label("Experimental threshold").press("ArrowRight")
    page.get_by_text("0.30", exact=True).wait_for()
    page.get_by_text("View confusion matrix").click()
    assert page.locator(".distribution div").count() == 4
    page.get_by_text("ConvNeXt Tiny").wait_for()
    page.get_by_text("Upload checks and stability").wait_for()
    btn("Learn").click()
    btn("Positive").click()
    btn("Next case").click()
    btn("Analyze").click()
    if offline:
        assert btn("Upload image").count() == 0
    else:
        btn("Upload image").click()
        page.locator("input[type=file]").set_input_files(
            ROOT / "web/public/cases/ISIC_0026994.jpg"
        )
        page.locator("input[type=checkbox]").check()
        btn("Analyze image").click()
        page.get_by_text("Basic quality checks passed", exact=False).wait_for()
        btn("Clear upload").click()
    for width in (320, 375, 740, 991, 1140, 1280):
        page.set_viewport_size({"width": width, "height": 812})
        toolbar = page.locator(".navigator").bounding_box()
        modes = page.locator(".modes").bounding_box()
        assert (
            toolbar["y"] + toolbar["height"] <= modes["y"]
            or toolbar["x"] + toolbar["width"] <= modes["x"]
        )
    page.set_viewport_size({"width": 375, "height": 812})
    for name in ("Analyze", "Model lab", "Case library", "Learn"):
        btn(name).click()
        assert page.evaluate("document.body.scrollWidth") <= 375
    assert not errors, errors
    page.close()
    print("Passed", url, flush=True)


if __name__ == "__main__":
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}/"
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "skinlesion.api:app",
            "--port",
            str(port),
            "--no-access-log",
        ],
        cwd=ROOT,
    )
    try:
        for _ in range(120):
            try:
                urllib.request.urlopen(url + "api/health", timeout=60).close()
                break
            except OSError:
                if server.poll() is not None:
                    raise
                time.sleep(0.5)
        else:
            raise RuntimeError("Server unavailable")
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel=os.getenv("BROWSER_CHANNEL"))
            check(browser, url)
            check(browser, (ROOT / "web/offline/index.html").as_uri(), True)
            browser.close()
    finally:
        server.terminate()
        server.wait(timeout=15)
