import { dataFile, photo } from "./assets";
import { useEffect, useRef, useState } from "react";
import {
  Download,
  Minus,
  Plus,
  RotateCcw,
  Focus,
  Expand,
  Shrink,
  Columns2,
  ImageIcon,
  Blend,
  Activity,
  Eye,
  Info,
  ArrowUpRight,
} from "lucide-react";
import { names, type Case, type Data } from "./lab";

type Result = {
  unstable?: boolean;
  maps: number[][][];
  score: number;
  threshold: number;
  width: number;
  height: number;
  version: string;
};
function heatmap(values: number[][]) {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = values.length;
  const ctx = canvas.getContext("2d")!;
  values.forEach((r, y) =>
    r.forEach((v, x) => {
      ctx.fillStyle =
        "hsla(" + 232 * (1 - v) + ",95%,50%," + (0.45 + 0.55 * v) + ")";
      ctx.fillRect(x, y, 1, 1);
    }),
  );
  return canvas;
}
export function Viewer({
  d,
  item,
  file,
  openLab,
  navigator,
}: {
  d: Data;
  item: Case;
  file: File | null;
  openLab: () => void;
  navigator: React.ReactNode;
}) {
  const [expanded, expand] = useState(false);
  const modal = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    if (expanded) {
      modal.current?.showModal();
      const old = document.body.style.overflow;
      document.body.style.overflow = "hidden";
      return () => {
        document.body.style.overflow = old;
      };
    }
  }, [expanded]);
  const [m, model] = useState(0),
    [r, result] = useState<Result>(),
    [error, fail] = useState(""),
    [retry, again] = useState(0);
  const [url, source] = useState(""),
    [mode, set] = useState("Compare"),
    [opacity, blend] = useState(55),
    [split, move] = useState(50),
    [zoom, scale] = useState(1);
  const [target, choose] = useState(0),
    [offset, pan] = useState([0, 0]),
    [reveal, show] = useState(false);
  const canvas = useRef<HTMLCanvasElement>(null),
    img = useRef<HTMLImageElement>(null),
    drag = useRef<number[]>([]);
  const id = file ? "Uploaded image" : item.id;
  useEffect(() => {
    const ac = new AbortController(),
      signal = ac.signal;
    let local = "";
    async function run() {
      try {
        let out: Result;
        if (file) {
          const response = await fetch("./api/analyze?model=" + m, {
            method: "POST",
            headers: { "Content-Type": "application/octet-stream" },
            body: file,
            signal,
          });
          if (
            !response.headers.get("content-type")?.includes("application/json")
          )
            throw Error(
              "Uploads require the local Python server. Try a gallery example.",
            );
          out = await response.json();
          if (!response.ok)
            throw Error((out as any).detail || "Analysis unavailable");
          local = URL.createObjectURL(file);
        } else {
          out = (await dataFile("cases/" + item.id + ".json"))[m];
        }
        if (signal.aborted) return;
        if (out.version !== d.models[m].sha || out.threshold !== d.threshold)
          throw Error(
            "Checkpoint mismatch. Refresh the app or rebuild the gallery.",
          );
        source(file ? local : photo(item.id));
        choose(Number(out.score >= out.threshold));
        result(out);
      } catch (e) {
        if (!signal.aborted) fail((e as Error).message);
      }
    }
    result(undefined);
    fail("");
    run();
    return () => {
      ac.abort();
      if (local) URL.revokeObjectURL(local);
    };
  }, [file, m, item, retry, d]);
  useEffect(() => {
    if (r && canvas.current)
      canvas.current
        .getContext("2d")!
        .drawImage(heatmap(r.maps[target]), 0, 0, 560, 560);
  }, [r, target, expanded]);
  const [saving, save] = useState(false);
  async function pdf() {
    if (!r || !img.current) return;
    save(true);
    try {
      const { jsPDF } = await import("jspdf");
      const doc = new jsPDF(),
        image = img.current;
      const c = document.createElement("canvas");
      const ratio = Math.min(880 / r.width, 680 / r.height);
      c.width = r.width * ratio;
      c.height = r.height * ratio;
      const ctx = c.getContext("2d")!;
      ctx.drawImage(image, 0, 0, c.width, c.height);
      doc
        .setTextColor("#142e32")
        .setFontSize(24)
        .text("DermaLens   /   Analysis", 18, 24);
      doc
        .setFontSize(10)
        .text(
          "Educational model output only. Never use for diagnosis or care decisions.",
          18,
          34,
        );
      doc.text(id + "   |   " + new Date().toISOString().slice(0, 10), 18, 45);
      const w = c.width / 10,
        h = c.height / 10;
      doc.addImage(c.toDataURL("image/jpeg"), "JPEG", 18, 52, w, h);
      ctx.globalAlpha = opacity / 100;
      ctx.drawImage(heatmap(r.maps[target]), 0, 0, c.width, c.height);
      doc.addImage(c.toDataURL("image/jpeg"), "JPEG", 108, 52, w, h);
      doc
        .text("Original", 18, 126)
        .text(
          "Grad-CAM / " +
            (target ? "positive" : "negative") +
            " / " +
            opacity +
            "%",
          108,
          126,
        );
      doc.setFontSize(14).text("MobileNetV2   /   " + names[m], 18, 144);
      doc
        .setFontSize(11)
        .text(
          [
            "Score: " +
              r.score.toFixed(5) +
              "     Cutoff: " +
              r.threshold +
              "     Class: " +
              (r.score >= r.threshold ? "positive" : "negative"),
            "Model SHA-256: " + r.version.slice(0, 16),
            "",
            "This score is uncalibrated. It does not estimate personal cancer risk.",
            "The experimental positive group includes melanoma, basal cell carcinoma",
            "and the mixed AKIEC category. Either class can be wrong.",
            "Grad-CAM highlights model attribution, not cancerous tissue.",
            "Only dermoscopic images are supported. Phone photographs are unsuitable.",
            "",
            r.unstable
              ? "Decision changed under horizontal flip. Treat as unstable."
              : "",
            file
              ? "Contains the uploaded image. Store privately."
              : "Image: MILK study team via ISIC Archive, CC BY-NC. Overlay added.",
            file
              ? ""
              : "https://api.isic-archive.com/api/v2/images/" + id + "/",
          ],
          18,
          157,
          { lineHeightFactor: 1.55 },
        );
      doc.save("DermaLens-" + (file ? "private" : id) + ".pdf");
    } catch {
      fail("Report creation failed. Please retry.");
    } finally {
      save(false);
    }
  }
  const viewer = (
    <section className="viewer">
      <div className="row filebar">
        <span className="file">
          <Focus />
          {id}
        </span>
        {!expanded && navigator}
        <button
          className="expand"
          aria-label={expanded ? "Close expanded view" : "Expand image"}
          onClick={() => expand(!expanded)}
        >
          {expanded ? <Shrink /> : <Expand />}
        </button>
      </div>
      <div className="modes">
        <div className="tabs">
          {["Original", "Compare", "Heatmap"].map((v) => (
            <button key={v} aria-pressed={v === mode} onClick={() => set(v)}>
              {v === "Original" ? (
                <ImageIcon />
              ) : v === "Compare" ? (
                <Columns2 />
              ) : (
                <Blend />
              )}
              {v}
            </button>
          ))}
        </div>
      </div>
      {r ? (
        <>
          <div
            className="stage"
            onPointerDown={(e) => {
              if (
                zoom > 1 &&
                e.target instanceof HTMLElement &&
                e.target.tagName !== "INPUT"
              ) {
                drag.current = [e.clientX - offset[0], e.clientY - offset[1]];
                e.currentTarget.setPointerCapture(e.pointerId);
              }
            }}
            onPointerMove={(e) => {
              if (drag.current.length) {
                const el = e.currentTarget;
                pan(
                  [e.clientX, e.clientY].map((v, i) => {
                    const max =
                      ((zoom - 1) * (i ? el.clientHeight : el.clientWidth)) / 2;
                    return Math.max(-max, Math.min(max, v - drag.current[i]));
                  }),
                );
              }
            }}
            onLostPointerCapture={() => (drag.current = [])}
            style={{ touchAction: zoom > 1 ? "none" : "auto" }}
          >
            {mode === "Compare" && (
              <div aria-hidden="true" className="labels">
                {split > 20 && <span>Original</span>}
                {split < 80 && <span className="camlabel">Grad-CAM</span>}
              </div>
            )}
            <div
              className="photo"
              style={{
                aspectRatio: r.width + "/" + r.height,
                maxWidth: "min(100%, " + (r.width / r.height) * 100 + "cqh)",
              }}
            >
              <div
                className="layer"
                style={{
                  transform:
                    "translate(" +
                    offset[0] +
                    "px," +
                    offset[1] +
                    "px) scale(" +
                    zoom +
                    ")",
                }}
              >
                <img
                  ref={img}
                  src={url}
                  alt="Dermoscopic input"
                  draggable="false"
                />
              </div>
              <div
                className="layer"
                style={{
                  clipPath:
                    "inset(0 0 0 " +
                    (mode === "Compare"
                      ? split
                      : mode === "Heatmap"
                        ? 0
                        : 100) +
                    "%)",
                }}
              >
                <canvas
                  width="560"
                  height="560"
                  ref={canvas}
                  style={{
                    opacity: opacity / 100,
                    transform:
                      "translate(" +
                      offset[0] +
                      "px," +
                      offset[1] +
                      "px) scale(" +
                      zoom +
                      ")",
                  }}
                />
              </div>
              {mode === "Compare" && (
                <>
                  <div className="divider" style={{ left: split + "%" }}>
                    <span>
                      <Columns2 />
                    </span>
                  </div>
                  <input
                    type="range"
                    className="wipe"
                    style={zoom === 1 ? { height: "100%", top: 0 } : undefined}
                    aria-label="Compare original and heatmap"
                    value={split}
                    onChange={(e) => move(+e.target.value)}
                  />
                </>
              )}
            </div>
          </div>
          <div className="row controls">
            <label>
              Opacity{" "}
              <input
                type="range"
                aria-label="Heatmap opacity"
                disabled={mode === "Original"}
                value={opacity}
                onChange={(e) => blend(+e.target.value)}
              />
              {opacity}%
            </label>
            <div className="tools">
              <button
                aria-label="Zoom out"
                disabled={zoom === 1}
                onClick={() => {
                  scale(zoom - 0.5);
                  pan([0, 0]);
                }}
              >
                <Minus />
              </button>
              {zoom}×
              <button
                aria-label="Zoom in"
                disabled={zoom === 3}
                onClick={() => scale(zoom + 0.5)}
              >
                <Plus />
              </button>
              <button
                aria-label="Reset view"
                onClick={() => {
                  pan([0, 0]);
                  scale(1);
                  move(50);
                  blend(55);
                }}
              >
                <RotateCcw />
              </button>
            </div>
          </div>
          <div className="row bottom">
            <label>
              Explain{" "}
              <select value={target} onChange={(e) => choose(+e.target.value)}>
                <option value="0">Negative class</option>
                <option value="1">Positive class</option>
              </select>
            </label>
            <small>
              Low <i className="gradient" /> High
            </small>
          </div>
          <small>
            {zoom > 1 ? "Drag the image away from the slider to pan. " : ""}
            Warm colors show model influence for the selected class, not disease
            location.
          </small>
        </>
      ) : (
        <div className="stage" role="status">
          {error ? "Image unavailable" : "Preparing image…"}
        </div>
      )}
    </section>
  );
  return (
    <div className="workspace">
      {expanded ? (
        <dialog
          ref={modal}
          className="focused"
          aria-label="Expanded image viewer"
          onCancel={() => expand(false)}
        >
          {viewer}
        </dialog>
      ) : (
        viewer
      )}
      <section className="result">
        <div className="row">
          <h2>
            <Activity />
            Model output
          </h2>
          <select
            aria-label="Checkpoint"
            value={m}
            onChange={(e) => {
              result(undefined);
              model(+e.target.value);
            }}
          >
            {names.map((v, i) => (
              <option key={v} value={i}>
                {v}
              </option>
            ))}
          </select>
        </div>
        {error && (
          <p role="alert">
            {error} <button onClick={() => again(retry + 1)}>Retry</button>
          </p>
        )}
        {r && (
          <>
            <div className="readout">
              <small>Positive class score</small>
              <div className="scoreline">
                <div className="big">{r.score.toFixed(3)}</div>
                <span className="decision">
                  {r.score >= r.threshold ? "Positive" : "Negative"} class
                </span>
              </div>
              <div className="meter">
                <b style={{ width: r.score * 100 + "%" }} />
                <i style={{ left: r.threshold * 100 + "%" }} />
              </div>
              <div className="row">
                <small>0</small>
                <small style={{ left: r.threshold * 100 + "%" }}>
                  Cutoff {r.threshold}
                </small>
                <small>1</small>
              </div>
            </div>
            {!file && (
              <details>
                <summary>Compare both checkpoints</summary>
                {d.models.map((entry, i) => (
                  <div className="row compare" key={i}>
                    <span>{names[i]}</span>
                    <span className="comparebar">
                      <i
                        style={{ width: entry.scores[item.index] * 100 + "%" }}
                      />
                    </span>
                    <strong>{entry.scores[item.index].toFixed(3)}</strong>
                  </div>
                ))}
              </details>
            )}

            <p>
              The score{" "}
              {r.score >= r.threshold ? "meets or exceeds" : "falls below"} the{" "}
              {r.threshold} cutoff. The score does not estimate personal cancer
              risk.
            </p>
            {file ? (
              <div className="note">
                Basic quality checks passed · {r.width} × {r.height}. Similarity
                checks cannot verify image type.{" "}
                {r.unstable && (
                  <strong>
                    Unstable output. The decision changed after flipping the
                    image.
                  </strong>
                )}
              </div>
            ) : (
              <div className="note">
                {!reveal ? (
                  <button onClick={() => show(true)}>
                    <Eye /> Reveal dataset label <ArrowUpRight />
                  </button>
                ) : (
                  <>
                    <strong>{d.names[d.dx[item.index]]}</strong>
                    <br />
                    {Number(r.score >= r.threshold) === d.labels[item.index]
                      ? "Matches the dataset group"
                      : d.labels[item.index]
                        ? "False negative · missed positive"
                        : "False positive · false alarm"}
                  </>
                )}
              </div>
            )}
            <div className="hint">
              <Info />
              {m === 0
                ? "Original test results included 292 false alarms and 50 missed positives."
                : "This baseline uses the fine-tuned model’s cutoff for comparison only."}
            </div>
            <button className="wide" disabled={saving} onClick={pdf}>
              <Download />
              {saving ? "Creating report…" : "Download PDF report"}
            </button>
            <button className="link" onClick={openLab}>
              Explore model performance <ArrowUpRight />
            </button>
          </>
        )}
      </section>
    </div>
  );
}
