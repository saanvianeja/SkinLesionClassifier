# DermaLens · Skin Lesion Classifier

Explore a dermoscopy model through 14 worked examples, including errors from every original HAM10000 category. Search by label or image ID, then use the arrows to move between cases. Expand the viewer to inspect the original and Grad-CAM overlay together. Press Escape to return. In Model Lab, move the threshold to see how many false alarms and misses the model produces. The Learn tab includes a quiz.

**Educational use only.** The model cannot diagnose a condition or estimate an individual's cancer risk. Keep identifiable images and phone photos out of this application.

![DermaLens image viewer with the original and attribution overlay for a gallery case](docs/images/dermalens.png)

*Image ISIC_0030623 © MILK study team via ISIC, CC BY-NC. Grad-CAM overlay added.*

## Start locally

With Python 3.13 and Node 24 or newer installed, run these commands from the repository root.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
(cd web && npm ci && npm run build)
python -m uvicorn skinlesion.api:app --port 8765 --no-access-log
```

Open [DermaLens locally](http://127.0.0.1:8765/). Both MobileNetV2 checkpoints, the upload reference and the gallery are included. No dataset download is needed. On Windows activate the environment with `.venv\Scripts\activate` and run the npm commands inside the web directory.

**Offline gallery.** Run `cd web && npm ci && npm run offline` to build a single file at `web/offline/index.html`. Open it directly in a browser. It includes both precomputed explanations per case, the quiz, dashboard and PDF export. Local image analysis requires the Python server.

**Docker.** Run `docker build -t dermalens .` then `docker run --rm -p 127.0.0.1:8765:8501 dermalens`. The lightweight Streamlit viewer is also available via `streamlit run streamlit_app.py`.

## What the lab measures

| Evaluation | Images | ROC-AUC | Interpretation |
|---|---:|---:|---|
| Frozen MobileNetV2 | 1,500 | 0.879 | New validation run |
| Fine-tuned MobileNetV2 | 1,500 | 0.919 | New validation run |
| Fine-tuned MobileNetV2 | 1,505 | 0.896 | Original held-out test report |
| Fine-tuned MobileNetV2 | 300 | 0.786 | Exploratory Barcelona subset, different label mix |

The new run uses ISIC Archive JPEGs downloaded by validation ID. Its AUC differs slightly from the historical best validation AUC of 0.922. The exact cause is unverified. The original test images were not fetched or rescored for this update. The interactive threshold and subgroup selectors apply to validation data only.

Read [experiment details and reproduction steps](docs/experiments.md) for the additional binary and seven-class probes, similarity check, stability warnings, data credits and limitations.

## Privacy and operation

Uploads are decoded in memory on the server. The app writes no upload files, uses no external inference service and logs model index and timing only for successful analysis. Browser memory holds the selected file until it is cleared, replaced or the tab closes. Downloaded reports contain the image. Use only de-identified, permitted dermoscopic images. The server is designed for local use. It does not include user authentication, HTTPS termination or an internet-facing rate limiter.

## Verification

```sh
python -m pip install -r requirements-dev.txt
python -m pytest -q
(cd web && npm ci && npm run build && npm run offline)
python -m playwright install chromium
python tests/browser.py
```

## Original model study

This project investigates binary classification of HAM10000 dermoscopic lesion images with transfer learning. A pretrained MobileNetV2 is adapted to a project-defined benign vs positive class, an operating threshold is chosen on **validation only**, and a single locked held-out **test** evaluation is reported. Grad-CAM provides a spatial visualization of regions that influenced the displayed class output.

The goal is an educational ML / computer-vision project, not medical diagnosis.

## Results

Locked fine-tuned MobileNetV2 on the held-out **test** set (threshold **0.29**):

| Metric | Value |
|---|---|
| Test ROC-AUC | 0.896 |
| Sensitivity | 82.6% |
| Specificity | 76.0% |
| Balanced accuracy | 79.3% |
| Accuracy | 0.773 |
| Precision (positive) | 0.449 |
| F1 (positive) | 0.582 |

Test set: **1,505** images (**288** malignant / positive, **1,217** benign).

Confusion matrix: TN 925, FP 292, FN 50, TP 238.

Historical image-level 95% bootstrap CIs (1,000 resamples, seed 42): ROC-AUC **0.877–0.913**; sensitivity **0.782–0.867**; specificity **0.736–0.784**.

These are experiment metrics on HAM10000, not clinical performance.

![Test ROC](docs/images/test_roc_curve.png)

![Test confusion matrix](docs/images/test_confusion_matrix.png)

## ML Pipeline

HAM10000  
→ lesion-level split (seed 42)  
→ MobileNetV2 / ImageNet  
→ frozen-backbone classifier baseline  
→ full-network fine-tuning  
→ validation threshold selection (locked **0.29**)  
→ one-shot held-out test evaluation  
→ Grad-CAM  
→ Streamlit demo

Frozen baseline best **validation** ROC-AUC ≈ **0.876**. Fine-tuning best **validation** ROC-AUC **0.921946**. Fine-tuning improved validation discrimination relative to the frozen baseline (no formal significance test).

```bash
python -m skinlesion.train --experiment frozen

python -m skinlesion.train \
  --experiment finetune \
  --init-checkpoint artifacts/mobilenetv2_frozen_baseline.pth

python -m skinlesion.threshold --checkpoint artifacts/mobilenetv2_finetuned.pth

python -m skinlesion.final_test
```

`python -m skinlesion.evaluate` reports **argmax** metrics on a chosen split (default: validation). Do not use it for the locked test numbers above; those come from `final_test` at threshold 0.29.

## Dataset

[HAM10000](https://doi.org/10.1038/sdata.2018.161): **10,015** images, **7,470** unique lesions, **seven** original `dx` categories.

| dx | count | name |
|---|---|---|
| nv | 6705 | melanocytic nevus |
| mel | 1113 | melanoma |
| bkl | 1099 | benign keratosis-like |
| bcc | 514 | basal cell carcinoma |
| akiec | 327 | actinic keratosis / intraepithelial carcinoma |
| vasc | 142 | vascular lesion |
| df | 115 | dermatofibroma |

HAM10000 **does not** provide an official binary benign/malignant label. The grouping below is an **experimental modeling choice for this project**:

- **0 Benign:** `nv`, `bkl`, `df`, `vasc`
- **1 Positive / “malignant” class:** `mel`, `bcc`, `akiec`

`akiec` combines actinic keratoses and intraepithelial carcinoma (Bowen's disease). Grouping it with the positive class is a simplification. It does **not** mean every actinic keratosis is equivalent to invasive malignancy.

Images live locally in `data/ham10000/` (gitignored).

Splits are **lesion-level** so images of the same lesion cannot leak across train / validation / test:

| split | images | lesions | benign | positive |
|---|---|---|---|---|
| train | 7,010 | 5,229 | 5,641 | 1,369 |
| validation | 1,500 | 1,120 | 1,203 | 297 |
| test | 1,505 | 1,121 | 1,217 | 288 |

Train imbalance ≈ **4.12:1**. Weighted cross-entropy (train-only balanced weights: benign **0.6213**, positive **2.5603**).

## Evaluation

Threshold **0.50 was not** used as the deployed rule. Candidates were compared on **validation** before the test set was opened. Locked rule: malignant if \(P(\text{malignant}) \ge 0.29\) (Youden J / ≥85% sensitivity with max specificity on validation).

The test set was evaluated **once** for reporting. It was not used to select the architecture, checkpoint, or threshold.

![Validation sensitivity and specificity vs threshold](docs/images/val_sensitivity_specificity_vs_threshold.png)

## Grad-CAM

Grad-CAM highlights spatial regions that influenced a **selected class output** (the displayed predicted class). It does **not** identify cancerous tissue or establish clinically meaningful reasoning.

![Grad-CAM example](docs/images/gradcam_example.png)

## Limitations

- Binary reduction of a seven-class dataset; experimental class mapping (including `akiec`).
- Class imbalance and moderate positive-class precision on test (many false positives at the locked threshold).
- Trained only on HAM10000 dermoscopy; no external dataset or clinical validation.
- Ordinary phone photographs are out of the training distribution.
- Grad-CAM is an attribution visualization, not medical localization.
- False positives and false negatives both occur.
- Educational / research use only. Not a medical device. Not for diagnosis, treatment, or clinical decision-making.

## Disclaimer

This application is a machine-learning portfolio project and is **not a medical device**. Predictions should not be used for diagnosis, treatment, or clinical decision-making. Consult a qualified healthcare professional for medical concerns.

See the [ISIC Challenge data terms](https://challenge.isic-archive.com/data/).
