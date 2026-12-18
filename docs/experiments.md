# DermaLens experiment notes

## Data and limits

The gallery uses 14 unmodified validation JPEGs from the [ISIC Archive](https://www.isic-archive.com/). Each image is credited to the MILK study team under [CC BY-NC](https://creativecommons.org/licenses/by-nc/4.0/). The [image credit manifest](../web/public/cases/credits.json) lists IDs and attribution. The Learn view links to individual records. Overlays, thumbnails, screenshots and exported comparisons are adaptations. Respect the source terms before reusing or distributing images or derived materials.

The underlying [HAM10000 study](https://doi.org/10.1038/sdata.2018.161) provides the original seven categories. The project groups mel, bcc and akiec as positive. An AKIEC label can represent different conditions. The app cannot identify the diagnosis of an uploaded image.

The gallery picks one correct and one incorrect fine-tuned example per category. It selects a middle-ranked score within each group and avoids repeating lesions. Error frequency in this gallery is intentionally artificial. The quiz evaluates agreement with the grouping only.

## Validation

Both checkpoints use the original resize to 224 × 224 and ImageNet normalization. The validation set has 1,500 images from 1,120 lesions. The simulator uses raw class-1 softmax scores and a greater-than-or-equal rule. Changing the simulated cutoff does not change inference. The frozen baseline uses 0.29 only for comparison. The calibration table compares scores with observed proportions. It does not fit a correction. Subsets by diagnosis and recorded sex are descriptive and do not establish fairness across skin tones. CPU timings are single-run averages with four threads, batch size 16 and no file decoding. They depend on the machine.

The original test metrics and image-level intervals are historical results. Updated evaluation code resamples lesions with replacement, preserving all images within each sampled lesion. No new test intervals were computed. Do not reuse the original test split for selection or claim the old intervals are lesion-level.

## Image checks

The API rejects malformed or animated images, transparency, extreme exposure, very low contrast or detail, large files and unsupported dimensions. It compares a normalized feature vector from the frozen MobileNetV2 checkpoint with a normalized average of 1,000 training examples. The lower first percentile of similarity among 413 other training lesions sets an experimental cutoff. The reference stores the frozen checkpoint hash. This is a heuristic, without a measured rejection rate for unrelated images. A non-dermoscopic image can pass.

Across 1,500 validation JPEGs, basic checks rejected zero and the similarity gate rejected 23, including one positive. Of the 1,477 accepted images, 78 changed the fine-tuned class after a horizontal flip. Uploads show a warning on disagreement. Flip agreement is not evidence that a decision is correct. Gallery and benchmark results are ungated. The viewer uses gradients of the requested class logit at the final convolution, normalized separately for each class. Colors cannot be compared quantitatively across maps.

## Additional experiments

Frozen ImageNet encoders fed class-balanced logistic regressions trained on 1,413 distinct training lesions. The sample uses seed 42 and up to 300 training lesions per category. Binary AUC and seven-class macro recall were calculated on the full validation set. These are exploratory probes, not fully fine-tuned challengers. Their fitted classifiers are not deployed.

| Encoder | Binary ROC-AUC | Seven-class macro recall |
|---|---:|---:|
| EfficientNet-B0 | 0.819 | 60.0% |
| ResNet-50 | 0.820 | 55.5% |
| ConvNeXt Tiny | 0.815 | 64.7% |

The [ISIC 2019 challenge](https://challenge.isic-archive.com/data/) training metadata and labels supply the external check. Credit to the BCN20000 contributors including Marc Combalia and colleagues, Hospital Clínic de Barcelona. The script excludes image IDs from every local split, retains one row per BCN lesion, excludes AK, SCC and unknown labels, then samples 300 lesions with seed 42. MEL and BCC form the positive group. The fine-tuned model at 0.29 produced 107 true positives, 105 true negatives, 58 false positives and 30 false negatives. AUC was 0.786, sensitivity 78.1% and specificity 64.4%. The case mix, labels and source differ from HAM10000. ID checks do not rule out every near duplicate or patient overlap. This is a small external experiment, not clinical validation.

## Reproduce the dashboards

Use the Python environment from the README with curl available. Review the linked data terms first. The optional fetch downloads 3,213 archive images plus two metadata files into a local ignored directory. It does not retrieve the original held-out test images. The probe command additionally downloads three ImageNet checkpoints. No network access is needed for normal local inference after installation.

```sh
python -m skinlesion.fetch_research data/research
python -m skinlesion.build_lab data/research/val
python -m skinlesion.reference data/research/train
python -m skinlesion.check_gate data/research/val
python -m skinlesion.external data/research
python -m skinlesion.probes data/research
python -m skinlesion.examples
(cd web && npm run build && npm run offline)
```

Check the selected gallery IDs after rebuilding. If archive files or ranking change, verify the new image permissions and attribution before replacing the bundled files. The examples command expects the credited JPEGs to be present. The dashboard and API validate checkpoint identities against the bundled manifest. Regenerate all dependent data when changing a checkpoint or cutoff.
