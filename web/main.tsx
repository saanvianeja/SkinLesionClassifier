import { dataFile, photo, offline } from "./assets";
import { useState, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
import {
  Sun,
  Moon,
  Search,
  ChevronLeft,
  ChevronRight,
  Upload,
  ArrowRight,
  ShieldCheck,
  X,
  Check,
  BookOpen,
  ChartNoAxesCombined,
  Images,
  ScanLine,
} from "lucide-react";
import { Lab, type Data, type Case } from "./lab";
import { Viewer } from "./viewer";
import "@fontsource-variable/manrope";
import "./style.css";
import "./workspace.css";

const pages = ["Analyze", "Case library", "Model lab", "Learn"];
function App({ d }: { d: Data }) {
  const [dark, toggle] = useState(() => {
    try {
      return localStorage.getItem("dermalens-theme") === "dark";
    } catch {
      return false;
    }
  });
  const [search, query] = useState("");
  const cases = [2, 0, 5, 6, 10, 9, 12, 1, 3, 4, 7, 8, 11, 13].map(
    (i) => d.cases[i],
  );
  const rail = useRef<HTMLDivElement>(null);
  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    try {
      localStorage.setItem("dermalens-theme", dark ? "dark" : "light");
    } catch {}
  }, [dark]);
  const [page, go] = useState(0),
    [item, pick] = useState(d.cases[2]),
    [file, upload] = useState<File | null>(null),
    [filter, select] = useState("All cases");
  const [question, next] = useState(0),
    [answer, guess] = useState<number>(),
    [score, points] = useState(0);
  const [available, ready] = useState(false);
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    if (offline) return;
    fetch("./api/health")
      .then((r) => r.json())
      .then((v) => ready(v.versions?.[0] === d.models[0].sha))
      .catch(() => ready(false));
  }, [d]);
  function visit(n: number) {
    go(n);
    window.scrollTo(0, 0);
  }
  function open(c: Case) {
    pick(c);
    upload(null);
    visit(0);
  }
  const position = cases.indexOf(item);
  function step(direction: number) {
    pick(cases[(position + direction + cases.length) % cases.length]);
  }
  useEffect(() => {
    if (page === 0 && !file && rail.current) {
      const el = rail.current.children[position] as HTMLElement;
      if (el)
        rail.current.scrollLeft =
          el.offsetLeft - (rail.current.clientWidth - el.offsetWidth) / 2;
    }
  }, [position, page, file]);
  function outcome(c: Case) {
    const y = d.labels[c.index],
      p = Number(d.models[0].scores[c.index] >= d.threshold);
    return y === p ? "Correct" : y ? "False negative" : "False positive";
  }
  const matched = cases.filter(
    (c) =>
      (filter === "All cases" || outcome(c) === filter) &&
      [c.id, d.dx[c.index], d.names[d.dx[c.index]]]
        .join(" ")
        .toLowerCase()
        .includes(search.trim().toLowerCase()),
  );
  const q = d.cases[(question * 5 + 3) % d.cases.length];
  return (
    <>
      <header>
        <div className="shell">
          <button className="brand" onClick={() => visit(0)}>
            <svg className="mark" viewBox="0 0 42 42" aria-hidden="true">
              <g fill="currentColor">
                {Array.from({ length: 7 }, (_, i) => (
                  <path
                    key={i}
                    transform={"rotate(" + (360 / 7) * i + " 21 21)"}
                    d="M18 2Q24 1 30 4L19 12Q15 15 13 21L11 12Q11 6 18 2Z"
                  />
                ))}
              </g>
            </svg>
            <span className="word">
              Derma<b>Lens</b>
            </span>
          </button>
          <button
            className="theme"
            aria-label="Dark mode"
            aria-pressed={dark}
            onClick={() => toggle(!dark)}
          >
            {dark ? <Sun /> : <Moon />}
          </button>
          <nav>
            {pages.map((v, i) => {
              const Icon = [ScanLine, Images, ChartNoAxesCombined, BookOpen][i];
              return (
                <button
                  key={v}
                  onClick={() => visit(i)}
                  aria-pressed={page === i}
                >
                  <Icon />
                  {v}
                </button>
              );
            })}
          </nav>
          <span className="badge">
            <ShieldCheck />
            Educational use only
          </span>
        </div>
      </header>
      <main className="shell" data-page={page}>
        {page === 0 && (
          <>
            <div className="intro row">
              <div>
                <h1>Image analysis</h1>
                <p>
                  Compare the original image with the model’s activation map.
                </p>
              </div>
              {file ? (
                <button onClick={() => upload(null)}>
                  <X />
                  Clear upload
                </button>
              ) : available ? (
                <button
                  className="primary"
                  onClick={() => dialog.current?.showModal()}
                >
                  <Upload />
                  Upload image
                </button>
              ) : (
                <button className="primary" onClick={() => visit(1)}>
                  <Images />
                  Browse examples
                </button>
              )}
            </div>
            <dialog ref={dialog}>
              <form
                onSubmit={(e) => {
                  e.preventDefault();
                  const f = new FormData(e.currentTarget).get("image") as File;
                  if (f.size) {
                    upload(f);
                    dialog.current?.close();
                    e.currentTarget.reset();
                  }
                }}
              >
                <div className="row">
                  <h2>Upload dermoscopy</h2>
                  <button
                    type="button"
                    aria-label="Close"
                    onClick={() => dialog.current?.close()}
                  >
                    <X />
                  </button>
                </div>
                <p>
                  Only use de-identified dermoscopic images you have permission
                  to process. Do not upload phone photos or identifiable patient
                  data.
                </p>
                <p>
                  The server processes images in memory and does not save them.
                  Basic checks cannot confirm image type. Reports include the
                  image.
                </p>
                <input
                  required
                  type="file"
                  accept="image/jpeg,image/png"
                  name="image"
                />
                <p>
                  JPEG or PNG · 8 MiB maximum · 224 px minimum on each side · up
                  to 12 MP
                </p>
                <label>
                  <input type="checkbox" required /> I confirm this is a
                  de-identified dermoscopic image for education.
                </label>
                <button className="wide">
                  Analyze image <ArrowRight />
                </button>
              </form>
            </dialog>
            <Viewer
              navigator={
                !file && (
                  <div className="navigator">
                    <button aria-label="Previous case" onClick={() => step(-1)}>
                      <ChevronLeft />
                    </button>
                    <span>
                      {String(position + 1).padStart(2, "0")} / {cases.length}
                    </span>
                    <button aria-label="Next case" onClick={() => step(1)}>
                      <ChevronRight />
                    </button>
                  </div>
                )
              }
              key={file ? "upload" : item.id}
              d={d}
              item={item}
              file={file}
              openLab={() => visit(2)}
            />
            <div className="row shelf">
              <h2>Sample cases</h2>
              <button className="link" onClick={() => visit(1)}>
                View all {d.cases.length} <ArrowRight />
              </button>
            </div>
            <div className="strip" ref={rail}>
              {cases.map((c, i) => (
                <button
                  key={c.id}
                  aria-pressed={!file && item === c}
                  onClick={() => {
                    pick(c);
                    upload(null);
                  }}
                >
                  <img src={photo(c.id)} alt={c.id} />
                  <span>Case {String(i + 1).padStart(2, "0")}</span>
                  {!file && item === c && <Check />}
                </button>
              ))}
            </div>
          </>
        )}
        {page === 1 && (
          <>
            <h1>Case library</h1>
            <p>
              Fourteen curated validation examples. This deliberately balanced
              collection of successes and mistakes does not represent their
              frequency.
            </p>
            <div className="librarytools">
              <div className="tabs filters">
                {[
                  "All cases",
                  "Correct",
                  "False positive",
                  "False negative",
                ].map((v) => (
                  <button
                    key={v}
                    aria-pressed={filter === v}
                    onClick={() => select(v)}
                  >
                    {v}
                  </button>
                ))}
              </div>
              <label className="search">
                <Search />
                <input
                  type="search"
                  placeholder="Search label or image ID"
                  aria-label="Search cases"
                  value={search}
                  onChange={(e) => query(e.target.value)}
                />
              </label>
            </div>
            <div className="gallery">
              {matched.map((c) => (
                <button key={c.id} onClick={() => open(c)}>
                  <img src={photo(c.id)} alt={c.id} />
                  <span
                    className={
                      "outcome " + (outcome(c) === "Correct" ? "match" : "miss")
                    }
                  >
                    {outcome(c)}
                  </span>
                  <strong>{d.names[d.dx[c.index]]}</strong>
                  <small>
                    {c.id}
                    <ArrowRight />
                  </small>
                </button>
              ))}
            </div>
          </>
        )}
        {page === 1 && !matched.length && (
          <section className="empty" role="status">
            <h2>No matching cases</h2>
            <p>Try a different label, ID or result.</p>
            <button
              onClick={() => {
                query("");
                select("All cases");
              }}
            >
              Clear filters
            </button>
          </section>
        )}
        {page === 2 && <Lab d={d} />}
        {page === 3 && (
          <>
            <h1>Learn with examples</h1>
            <p>
              Predict the dataset group, then compare your choice with the
              fine-tuned model. These are selected examples, not a diagnostic
              skills assessment.
            </p>
            <div className="grid lesson">
              <section>
                <img className="quiz" src={photo(q.id)} alt="Quiz example" />
              </section>
              <section>
                <div className="eyebrow">
                  CASE {question + 1} OF {d.cases.length} · {score} CORRECT
                </div>
                <progress
                  aria-label="Quiz progress"
                  value={question + Number(answer !== undefined)}
                  max={d.cases.length}
                />
                <h2>Which group was assigned?</h2>
                <p>
                  The positive group includes melanoma, basal cell carcinoma and
                  AKIEC. All other dataset categories are grouped as negative.
                </p>
                <div className="tabs">
                  {["Negative", "Positive"].map((v, i) => (
                    <button
                      key={v}
                      disabled={answer !== undefined}
                      aria-pressed={answer === i}
                      onClick={() => {
                        guess(i);
                        if (i === d.labels[q.index]) points(score + 1);
                      }}
                    >
                      {v}
                    </button>
                  ))}
                </div>
                {answer !== undefined && (
                  <>
                    <h3>
                      {answer === d.labels[q.index]
                        ? "Correct"
                        : "Different group"}{" "}
                      · {d.names[d.dx[q.index]]}
                    </h3>
                    <p>
                      Dataset group:{" "}
                      {d.labels[q.index] ? "positive" : "negative"}. Model
                      score: {d.models[0].scores[q.index].toFixed(3)}.{" "}
                      {outcome(q)}.
                    </p>
                    <button
                      className="primary"
                      onClick={() => {
                        guess(undefined);
                        next((question + 1) % d.cases.length);
                        if (question + 1 === d.cases.length) points(0);
                      }}
                    >
                      {question + 1 === d.cases.length
                        ? "Start again"
                        : "Next case"}
                      <ArrowRight />
                    </button>
                    <button className="link" onClick={() => open(q)}>
                      Inspect example
                    </button>
                  </>
                )}
              </section>
            </div>
            <section className="spaced">
              <h2>Reading the experiment</h2>
              <p>
                MobileNetV2 was trained on HAM10000 dermoscopy. Training,
                validation and test sets are separated by lesion. One lesion can
                have several images. A score at or above {d.threshold} selects
                the positive group. The fixed cutoff was chosen on validation
                data for the fine-tuned checkpoint. The baseline uses it for
                comparison only.
              </p>
              <p>
                AKIEC includes actinic keratoses and intraepithelial carcinoma.
                The two experimental groups do not identify a specific
                diagnosis. Uncalibrated scores, including very high or low ones,
                cannot determine personal risk.
              </p>
              <p>
                Grad-CAM uses gradients at the final convolution to estimate
                which regions influenced one class. Warm areas can reflect
                unrelated features. Selecting the other class changes the
                explanation, never the score.
              </p>
              <h3>Original held-out test</h3>
              <p>
                1,505 images · ROC-AUC 0.896 · sensitivity 82.6% · specificity
                76.0% · precision 44.9%. The model missed 50 of 288 positives.
                These are experiment results, not clinical estimates.
              </p>
              <h3>Sources and reuse</h3>
              <p>
                <a href="https://doi.org/10.1038/sdata.2018.161">HAM10000</a> ·{" "}
                <a href="https://challenge.isic-archive.com/data/">
                  ISIC 2019 Challenge
                </a>
                . Gallery images are credited to the MILK study team via ISIC,
                for noncommercial use under{" "}
                <a href="https://creativecommons.org/licenses/by-nc/4.0/">
                  CC BY-NC
                </a>
                . Heatmaps are generated overlays.
              </p>
              {d.cases.map((c) => (
                <a
                  className="credit"
                  key={c.id}
                  href={
                    "https://api.isic-archive.com/api/v2/images/" + c.id + "/"
                  }
                >
                  {c.id}
                </a>
              ))}
            </section>
          </>
        )}
      </main>
      <footer className="shell">
        Educational use only. Do not use predictions for diagnosis or care
        decisions. For medical concerns, consult a qualified clinician.
        <br />
        Sample images © MILK study team via ISIC · CC BY-NC · Grad-CAM overlays
        added.{" "}
        {available
          ? ""
          : "Gallery mode · Uploads require the local model server."}
      </footer>
    </>
  );
}
const root = createRoot(document.getElementById("root")!);
dataFile("lab.json")
  .then((d) => root.render(<App d={d} />))
  .catch(() =>
    root.render(
      <p>Could not load the validation dataset. Refresh to retry.</p>,
    ),
  );
