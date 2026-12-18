import { dataFile } from "./assets";
import { useState, useEffect } from "react";
import { RotateCcw } from "lucide-react";
export type Case = { id: string; index: number };
type Metrics = {
  auc: number;
  ap: number;
  brier: number;
  ms: number;
  sha: string;
  size: number;
  scores: number[];
};
export type Data = {
  threshold: number;
  names: Record<string, string>;
  labels: number[];
  sex: string[];
  dx: string[];
  models: Metrics[];
  cases: Case[];
};
export const names = ["Fine-tuned", "Frozen baseline"];
export const percent = (v: number) =>
  isFinite(v) ? (100 * v).toFixed(1) + "%" : "—";
export function counts(
  d: Data,
  m: number,
  t: number,
  filter = (i: number) => true,
) {
  let tp = 0,
    fp = 0,
    tn = 0,
    fn = 0;
  d.labels.forEach((y, i) => {
    if (filter(i)) {
      if (d.models[m].scores[i] >= t) y ? tp++ : fp++;
      else y ? fn++ : tn++;
    }
  });
  return {
    tp,
    fp,
    tn,
    fn,
    sensitivity: tp / (tp + fn),
    specificity: tn / (tn + fp),
    precision: tp / (tp + fp),
  };
}
function Plot({ d, pr }: { d: Data; pr: boolean }) {
  return (
    <section>
      <h3>{pr ? "Precision vs. recall" : "ROC curve"}</h3>
      <svg
        viewBox="0 0 340 200"
        role="img"
        aria-label={
          pr
            ? "Precision and recall by model"
            : "True and false positive rates by model"
        }
      >
        {[0, 0.25, 0.5, 0.75, 1].map((n) => (
          <g key={n} stroke="#dde5e3">
            <path d={`M32 ${170 - 158 * n}h290M${32 + 290 * n} 12v158`} />
            <text stroke="none" fontSize="10" x="4" y={174 - 158 * n}>
              {n}
            </text>
            <text stroke="none" fontSize="10" x={29 + 290 * n} y="186">
              {n}
            </text>
          </g>
        ))}
        {d.models.map((m, j) => {
          const order = m.scores
            .map((s, i) => ({ s, y: d.labels[i] }))
            .sort((a, b) => b.s - a.s);
          let tp = 0,
            fp = 0,
            p = d.labels.reduce((a, b) => a + b),
            path = pr ? "M32 12" : "M32 170";
          order.forEach(({ s, y }, i) => {
            y ? tp++ : fp++;
            if (order[i + 1]?.s !== s)
              path +=
                "L" +
                (32 + 290 * (pr ? tp / p : fp / (order.length - p))).toFixed(
                  2,
                ) +
                " " +
                (170 - 158 * (pr ? tp / (tp + fp) : tp / p)).toFixed(2);
          });
          return (
            <path
              key={j}
              fill="none"
              stroke={j ? "#c37837" : "#057767"}
              strokeWidth="1.8"
              d={path}
            />
          );
        })}
      </svg>
      <small>
        {pr
          ? "Recall (x) · Precision (y)"
          : "False positive rate (x) · True positive rate (y)"}
      </small>
    </section>
  );
}
export function Lab({ d }: { d: Data }) {
  const [t, set] = useState(d.threshold),
    [m, model] = useState(0),
    [group, select] = useState("All");
  const filter = (i: number) =>
    group === "All" || d.sex[i] === group || d.dx[i] === group;
  const c = counts(d, m, t, filter);
  const [extra, update] = useState<{
    external?: {
      n: number;
      auc: number;
      tp: number;
      tn: number;
      fp: number;
      fn: number;
    };
    gate?: {
      n: number;
      accepted: number;
      unstable: number;
      positive_similarity_rejections: number;
    };
    probes: { n: number; name: string; auc: number; macro: number }[];
  }>({ probes: [] });
  const [warning, warn] = useState(false);
  useEffect(() => {
    for (const k of ["external", "probes", "gate"] as const)
      dataFile(k + ".json")
        .then((v) => update((prev) => ({ ...prev, [k]: v })))
        .catch(() => warn(true));
  }, []);
  const groups = [
    { label: "True positives", value: c.tp, color: "#078878" },
    { label: "True negatives", value: c.tn, color: "#599bc7" },
    { label: "False positives", value: c.fp, color: "#df9647" },
    { label: "False negatives", value: c.fn, color: "#ad6384" },
  ];
  const total = groups.reduce((v, item) => v + item.value, 0);
  const e = extra.external,
    g = extra.gate;
  return (
    <>
      <h1>Model lab</h1>
      <p>
        Explore 1,500 validation images. These controls never change the
        deployed rule.
      </p>
      <div className="grid">
        <section>
          <h2>Decision threshold</h2>
          <div className="tabs">
            {names.map((n, i) => (
              <button key={n} aria-pressed={m === i} onClick={() => model(i)}>
                {n}
              </button>
            ))}
          </div>
          <div className="row">
            <strong className="big">{t.toFixed(2)}</strong>
            <button onClick={() => set(d.threshold)}>
              <RotateCcw />
              Reset
            </button>
          </div>
          <input
            aria-label="Experimental threshold"
            type="range"
            min="0"
            max="1"
            step=".01"
            value={t}
            onChange={(a) => set(+a.target.value)}
          />
          <p>
            Lower cutoffs flag more images. A higher cutoff can miss more
            positives.
          </p>
          <label>
            Subset{" "}
            <select value={group} onChange={(a) => select(a.target.value)}>
              {["All", ...new Set(d.sex), ...Object.keys(d.names)].map((v) => (
                <option key={v} value={v}>
                  {d.names[v] || v}
                </option>
              ))}
            </select>
          </label>
          <p>
            Small groups can produce unstable results. A dash means the metric
            is undefined.
          </p>
        </section>
        <section>
          <h2>Results at this cutoff</h2>
          <div className="numbers">
            {["Sensitivity", "Specificity", "Precision"].map((v, i) => (
              <div key={v}>
                <strong>
                  {percent([c.sensitivity, c.specificity, c.precision][i])}
                </strong>
                {v}
              </div>
            ))}
          </div>
          <div className="row">
            <strong>Prediction breakdown</strong>
            <small>{total.toLocaleString()} images</small>
          </div>
          <div className="spectrum" aria-hidden="true">
            {groups.map((g) => (
              <span
                key={g.label}
                style={{
                  background: g.color,
                  width: (g.value / total) * 100 + "%",
                }}
              />
            ))}
          </div>
          <div className="distribution" aria-live="polite">
            {groups.map((g) => (
              <div key={g.label}>
                <i style={{ background: g.color }} />
                <b>{g.value}</b>
                {g.label}
              </div>
            ))}
          </div>
          <details>
            <summary>View confusion matrix</summary>
            <table>
              <thead>
                <tr>
                  <th>Dataset label</th>
                  <th>Above or at</th>
                  <th>Below</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>Positive</td>
                  <td className="good">{c.tp} correct</td>
                  <td>{c.fn} missed</td>
                </tr>
                <tr>
                  <td>Negative</td>
                  <td>{c.fp} false alarms</td>
                  <td className="good">{c.tn} correct</td>
                </tr>
              </tbody>
            </table>
          </details>
          <p>
            The positive group combines melanoma, basal cell carcinoma and the
            mixed AKIEC category.
          </p>
        </section>
      </div>
      <section className="spaced">
        <h2>MobileNetV2 comparison</h2>
        <p>
          Full validation set · Lower Brier scores indicate less squared error.
          CPU time is per image in batches of 16, excluding file loading.
        </p>
        <div className="scroll">
          <table>
            <thead>
              <tr>
                {[
                  "Checkpoint",
                  "ROC-AUC",
                  "Avg precision",
                  "Brier",
                  "CPU time",
                  "Size",
                ].map((x) => (
                  <th key={x}>{x}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {d.models.map((r, i) => (
                <tr key={i}>
                  <td style={{ color: i ? "#9c501a" : "#057767" }}>
                    ● {names[i]}
                  </td>
                  {[r.auc, r.ap, r.brier].map((x, k) => (
                    <td key={k}>{x.toFixed(3)}</td>
                  ))}
                  <td>{r.ms.toFixed(1)} ms</td>
                  <td>{(r.size / 1e6).toFixed(1)} MB</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
      <div className="grid">
        <Plot d={d} pr={false} />
        <Plot d={d} pr />
      </div>
      <section className="spaced">
        <h2>Score calibration · {names[m]}</h2>
        <p>
          Compare average model scores with the fraction of positive dataset
          labels in each bin. These are uncalibrated scores.
        </p>
        <table>
          <thead>
            <tr>
              <th>Bin</th>
              <th>Images</th>
              <th>Mean score</th>
              <th>Observed</th>
            </tr>
          </thead>
          <tbody>
            {[0, 1, 2, 3, 4].map((k) => {
              const ids = d.labels
                .map((_, i) => i)
                .filter(
                  (i) =>
                    Math.min(4, Math.floor(d.models[m].scores[i] * 5)) === k,
                );
              return (
                <tr key={k}>
                  <td>
                    {k * 20}–{20 * k + 20}%
                  </td>
                  <td>{ids.length}</td>
                  <td>
                    {percent(
                      ids.reduce((v, i) => v + d.models[m].scores[i], 0) /
                        ids.length,
                    )}
                  </td>
                  <td>
                    {percent(
                      ids.reduce((v, i) => v + d.labels[i], 0) / ids.length,
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </section>
      {warning && (
        <p role="alert">
          Some experiment summaries failed to load. Refresh to retry.
        </p>
      )}
      {g && (
        <section className="spaced">
          <h2>Upload checks and stability</h2>
          <p>
            The similarity check would withhold {g.n - g.accepted} of {g.n}{" "}
            validation images, including {g.positive_similarity_rejections}{" "}
            positive example. Among the {g.accepted} accepted images,{" "}
            {g.unstable} changed class after a horizontal flip. The app flags
            those decisions on uploads. Gallery cases and charts use the
            original ungated model.
          </p>
          <p>
            The check compares image features with a training reference. It can
            miss unrelated photos and reject valid dermoscopy. It cannot
            establish that an image is suitable or that a score is reliable.
          </p>
        </section>
      )}
      {e && (
        <section className="spaced">
          <h2>External check · Barcelona</h2>
          <p>
            Fine-tuned model at {d.threshold} on {e.n} distinct BCN lesions from
            ISIC 2019. Only melanoma and basal cell carcinoma count as positive
            here. AK, SCC and unknown cases were excluded. This sample has a
            different case mix and cannot establish clinical performance.
          </p>
          <div className="numbers">
            <div>
              <strong>{e.auc.toFixed(3)}</strong>ROC-AUC
            </div>
            <div>
              <strong>{percent(e.tp / (e.tp + e.fn))}</strong>Sensitivity
            </div>
            <div>
              <strong>{percent(e.tn / (e.tn + e.fp))}</strong>Specificity
            </div>
          </div>
          <p>
            {e.tp} true positives · {e.tn} true negatives · {e.fn} missed ·{" "}
            {e.fp} false alarms
          </p>
        </section>
      )}
      {extra.probes.length > 0 && (
        <section className="spaced">
          <h2>Architecture experiments</h2>
          <p>
            Frozen ImageNet features with logistic regression trained on{" "}
            {extra.probes[0].n} training lesions. These smaller experiments use
            a different training budget from MobileNetV2. Seven-class recall
            averages each category equally.
          </p>
          <table>
            <thead>
              <tr>
                <th>Encoder</th>
                <th>Binary AUC</th>
                <th>Seven-class recall</th>
              </tr>
            </thead>
            <tbody>
              {extra.probes.map((r) => (
                <tr key={r.name}>
                  <td>{r.name}</td>
                  <td>{r.auc.toFixed(3)}</td>
                  <td>{percent(r.macro)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      )}
    </>
  );
}
