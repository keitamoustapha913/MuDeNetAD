# Component relationships in MVTec LOCO AD juice bottles

This CPU experiment is separate from the V76 neural network. It assumes the
frontal camera geometry, two printed labels and three liquid types of this
category. It fits on normal photographs only. It has no demonstrated
performance on other categories or production cameras.

## How it works

A banana picture and orange juice can each look normal on their own.
The detector checks whether they belong together. It also checks for
physical damage, such as a torn label, even when the pairing is correct.

1. Align each bottle using the glass walls so small camera shifts do not
   move the inspection regions.
2. Group normal bottles by liquid colour using K-Means. For each of the
   three groups, learn a typical fruit picture and the range of variation
   in the glass and printed areas.
3. Compare a new picture with those examples. When the fruit is familiar
   but paired with the wrong liquid, highlight both. When the fruit itself
   is unfamiliar, keep the warning local to the artwork.
4. Check the opening, fill level, label placement and printing separately.
   Combine the strongest warnings at each pixel into one heat map.

Dice measures overlap between the predicted and annotated defect regions.
A perfect match scores 100%. Both missed pixels and extra highlighted
pixels lower the score. The combined result adds up pixel counts across
the dataset before computing Dice, so larger regions carry more weight.

## Why test relationships first?

In the saved V72 mean-only inference report, the 22 wrong-juice examples
accounted for about 2.07 million of the 3.25 million missed logical pixels.
Their pooled Dice was about 3%. A plausible icon and a plausible liquid
can form an invalid pair. A purely local residual gives little reason to
mark a normal-looking liquid. This diagnosis motivated a controlled
intervention before retraining a larger encoder.

The detector registers the glass walls and clusters normal liquid colours.
For each cluster it estimates the typical artwork, label positions,
appearance ranges and liquid shape. A disagreement between a confidently
identified icon and the liquid marks both constituents. Low-confidence
artwork is localized without implicating the whole bottle. Local residuals,
fill level, print location and orientation supply complementary evidence.
The component geometry, search windows, several decision cutoffs and score
weights are hand-designed. The score is not a calibrated probability.

## Protocol and limitations

The original juice_bottle directory contains 335 normal training images,
54 normal validation images and 330 test images (94 good, 142 logical, 94
structural). The earlier juice_bottle_dataset_AD split reused 80 official
test normals as training data, leaving 14 separate test normals. Never
combine that training directory with the original test set. Original and
custom evaluations each fit their own model.

Development used every fourth sorted test image in each folder, starting
at zero. The check subset contains the other 246 images. Before that split,
aggregate historical reports and representative masks were inspected. The
first check used a frozen model with closed-set icon classification. The
identity confidence correction followed inspection of structural failures.
Consequently these are retrospective research results, not a blind benchmark.
No test labels, image IDs, filenames or masks enter model fitting or prediction.
The evaluator loads masks after predicting each image. All methods use the
same image order and seed 42. Check results exclude development examples.

## Structural diagnosis

Foreign objects accounted for 71,459 missed pixels in the initial component
model. Its glass inspection window omitted the rim, and a single value for
colour disagreement incorrectly assigned whole regions to partial changes.
The surface model estimates class-specific median brightness, chromaticity
and median absolute deviation across the opening and neck. Connected support
suppresses small reflections. The liquid comparison follows the observed
colour boundary and continues along the sides where a label blocks the view.
Foreign-object misses fell to 27,831 pixels.

Printed areas needed tighter tolerances. The maximum upper and lower label
residuals on 54 normal validation images were 0.1794 and 0.1299. The detector
uses 0.20 and 0.15, respectively, and compares local ink density for missing
letters. Rotation requires a confident template match. The model assumes
a half-turn changes the artwork alone and other rotations affect the label.
These design choices and the error analysis used observations of this
dataset, including structural check images. The check subset is a diagnostic
slice and cannot establish generalization to unseen defects.

## Results

Pooled pixel Dice in percent. All 94 normal images contribute false positives
to each task. The combined task counts each normal image once.

| Evaluation | Logical | Combined | Structural |
|---|---:|---:|---:|
| Target | >80 | >80 | >85 |
| Full test, 330 images | 89.99 | 89.57 | 86.66 |
| Full test, original-resolution masks | 89.96 | 89.54 | 86.59 |
| Check subset, 246 images | 89.86 | 89.30 | 84.93 |
| Full test without surface corrections | 89.68 | 87.81 | 75.01 |
| Full test without icon–liquid check | 72.20 | 74.34 | 86.58 |

The full test clears all three targets. Structural Dice on the check subset
fell short by 0.07 percentage points. At least one pixel was flagged in
9 of 94 good images, up from 1 of 94 without the surface corrections.
Total false-positive pixels on good images increased from 996 to 1,290.
Pooled Dice weights large defects heavily. The lower macro score below
shows how small structural defects remain difficult.

| Task | Image AUROC | Pixel AUROC | Pixel AP | AUPRO @ 30% | Precision | Recall | IoU | Macro anomaly Dice |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logical | 99.25 | 96.98 | 87.85 | 94.03 | 92.01 | 88.06 | 81.80 | 85.94 |
| Structural | 97.61 | 98.58 | 82.07 | 93.38 | 89.08 | 84.37 | 76.46 | 72.29 |
| Combined | 98.59 | 97.16 | 87.31 | 93.66 | 91.66 | 87.58 | 81.12 | 80.50 |

On the full test, the icon–liquid check improved logical Dice by 17.80
percentage points (95% paired bootstrap interval +11.32 to +24.77).
The surface corrections improved structural Dice by 11.65 points
(+7.12 to +18.37). Each comparison resampled images within class
10,000 times. These intervals describe image sampling variability only.
They do not account for design iteration or establish out-of-sample results.
Two independent fits produced byte-identical JSON. A separate recount
verified all 330 predictions and repeated the calculation by scaling the
predictions to the original 800 by 1600 grid using nearest neighbor.

On the normal validation split, transplanting the upper label from a
different colour cluster triggered 44/54 mismatch flags. Transplants
within a cluster triggered 0/54. These are synthetic interventions using
estimated groups. The earlier fixed-region custom 250-image run gave 88.39% logical Dice,
compared with 55.53% in the historical V72 report. Preprocessing, map
resolution and training differ from V72. The matched ablation above is
the evidence for the contribution of the relationship check.

## Reproduction

Run from the repository root with Python 3.10. The isolated environment
avoids installing GPU dependencies. Set DATA to the original category path.

```bash
uv venv --python 3.10 .artifacts/vision
PY=.artifacts/vision/bin/python
uv pip install --no-cache --python "$PY" numpy==2.2.6 scipy==1.15.3 pillow==12.3.0 opencv-python-headless==5.1.0.95
DATA="$HOME/Downloads/juice_bottle"
"$PY" -m unittest tests.test_bottle_parts
"$PY" evaluate_bottle.py "$DATA" --split all --no-relations --output .artifacts/without.json
"$PY" evaluate_bottle.py "$DATA" --split all --no-surface --output .artifacts/previous.json
"$PY" evaluate_bottle.py "$DATA" --split all --maps .artifacts/surface_maps --output .artifacts/surface.json
"$PY" evaluate_bottle.py "$DATA" --split all --output .artifacts/rerun.json
cmp .artifacts/surface.json .artifacts/rerun.json
"$PY" audit_bottle.py "$DATA" .artifacts/surface_maps .artifacts/surface.json
"$PY" compare_bottle.py .artifacts/surface.json .artifacts/without.json --all-images
"$PY" compare_bottle.py .artifacts/surface.json .artifacts/previous.json --all-images --surface
"$PY" probe_bottle_swaps.py "$DATA"
```

The `--maps` option saves grayscale scores. Each map is
320 pixels wide by 640 high, with unsigned 8-bit scores. Foreground starts
at 160 (0.625 on the normalized scale). Masks are the union of nonzero
source pixels resized by nearest neighbor. The evaluator computes pooled
Dice from summed counts. Macro Dice averages anomaly images equally.
AUROC and average precision use all 256 bins. AUPRO integrates mean
8-connected region recall up to 30% background FPR and divides by 0.30.
Image scores average the top 0.1% of pixels.

Dataset attribution follows Bergmann et al., *Beyond Dents and Scratches:
Logical Constraints in Unsupervised Anomaly Detection and Localization*,
IJCV 2022. No dataset images are distributed here.

## Single-image inference

```bash
"$PY" infer_bottle.py "$DATA/train/good" "$DATA/test/logical_anomalies/120.png" .artifacts/example --validation "$DATA/validation/good"
```

This command writes the raw score map and a colour overlay. With the optional
normal validation directory it also writes a per-location percentile display
and overlay. Its intensity is 255 times the number of strictly lower normal
scores divided by the number of validation images plus one. This diagnostic
is sensitive to registration and ties. It is not a defect probability. All
reported metrics use the raw 8-bit scores, independent of this display.
