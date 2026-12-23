# Normal-only transfer across three product categories

The experiment asks whether normal images alone can reveal the parts to inspect, even when they move too far for optical flow. The same command fits each category separately. Only the image arrays and seed reach the model selector. A fitted model has no access to the category name, file order in the test set, other test images or masks.

## What failed and why

The original motion pipeline stopped on breakfast boxes because its border-based foreground mask had no reliable support. On screw bags it found a narrow strip of printed symbols and missed the loose contents. Both context gains were below 0.02. On 341 screw-bag test images it scored 0.29% logical, 0.52% combined and 6.95% structural Dice. This made part discovery the first priority. Recalibrating a score on the printed strip could not recover the missing inventory.

## How the experiment works

1. Look for compact, recurrent, high-contrast shapes. Estimate scale from the most common diameter of isolated shapes and look for recurrent elongated shapes at the same scale. Learn the enclosing area from persistent edges around the observed centers. Gradient voting tolerates partially broken outlines. A large drop between successive peak strengths estimates the typical count. Clustering radial profiles gives provisional types. The system keeps the finest grouping whose counts recur in at least 90% of the training images. A neural classifier learns the types with an additional penalty for predicting inconsistent counts in normal images. Rotated templates and residual texture measure how much elongated material remains. A shortage is localized to unoccupied space within the enclosure. Local evidence of damage can suppress a shortage alarm.
2. If the inventory assumptions fail, look for distinct regions with persistent saturation. Partition them where average texture changes strongly. Train a small neural network on patches from the interior of each region, with the region of origin as its label. Learn coverage, texture and brightness ranges from clean validation images. Evaluate displaced boundaries, mixtures, gaps and local changes in each region.
3. Otherwise run the original motion and context pipeline described in [Normal parts](NORMAL_PARTS.md).

These are hand-designed alternatives selected by measurements on normal images. The approach assumes bright repeated parts, colored compartments or coherent motion. The inventory model learns how many compact types recur, their dimensions, counts and appearances. The material model allows at most one split per compartment. Several tests for damage and missing material still use fixed thresholds. No product coordinates or category flags are supplied. This is a retrospective experiment on three known categories. Development included reviewing test failures and ground-truth overlays. Unseen-category generalization remains open.

## What the networks learned

The three fits selected different models. MotionSlots and ContextNet learned moving labels and their appearance relationships on juice bottles. The breakfast-box classifier learned which material typically occupies each discovered region. The screw-bag classifier learned the appearance of repeated parts from provisional cluster labels. The count penalty encourages the sum of its predictions to match the normal inventory. Two compact types gave the same counts in 358 of the 360 normal training images. The fitted enclosure bounds came from the images.

The method still relies on manually designed features and decisions. For instance, the inventory branch looks for circular boundaries and periodic textures. It checks up to four initial elongated matches and refines up to two, which limits transfer to assemblies with more parts. It assumes that an absent part could occupy any free space in the enclosure. The large predicted area for a missing part reflects that assumption. It does not identify a unique missing position. The model returns the first applicable damage map in several branches and can miss simultaneous defects. It is a hybrid experiment separate from the original T–A–R2 architecture.

## Reproduction

Use the Python environment described in [Normal parts](NORMAL_PARTS.md). Run from the repository root. Replace the first two paths if the archives are elsewhere. The preparation step streams each archive and retains PNGs at the 640-pixel evaluation scale, with area interpolation for photographs and nearest-neighbor sampling for masks. The two compressed archives stay outside the workspace. Do not unpack both full archives under the 10 GB workspace budget.

```bash
export OPENBLAS_NUM_THREADS=1
PY=.artifacts/vision/bin/python
WORK=.artifacts/cross
"$PY" -m normal_parts.prepare ../breakfast_box.tar.xz "$WORK"
"$PY" -m normal_parts.prepare ../screw_bag.tar.xz "$WORK"
for root in "$HOME/Downloads/juice_bottle" "$WORK/breakfast_box" "$WORK/screw_bag"; do
    out="$WORK/run_$(basename "$root")"
    "$PY" -m normal_parts "$root" "$out" --transfer --seed 42
    "$PY" -m normal_parts.audit "$root" "$out"
done
```

Each output includes a region overview, 8-bit maps and a report. The audit rereads the maps, checks file coverage, recounts true positives, predicted positives and foreground pixels, and checks the reported Dice. The foreground is the union of all positive mask pixels for an image. The threshold is 160 out of 255. Each split includes all good images once. Combined Dice pools logical, structural and good images before computing overlap. The three strict gates apply separately to each category. A large defect contributes more pixels than a small one. The report also includes the mean of individual defective-image Dice scores, so a good pooled result cannot hide a low typical overlap.

| Category | Train good | Validation good | Test good | Test logical | Test structural |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 335 | 54 | 94 | 142 | 94 |
| Breakfast box | 351 | 62 | 102 | 83 | 90 |
| Screw bag | 360 | 60 | 122 | 137 | 82 |

The verification environment used Python 3.10.12, CPU PyTorch 2.6.0, NumPy 2.2.6, OpenCV 5.1.0, SciPy 1.15.3 and Pillow 12.3.0. To check determinism, repeat the loop with a fresh output prefix and compare each pair of output directories with `diff -qr`.

## Results at seed 42

All scores are percentages. Mean Dice is the average over anomalous images. Image AUROC compares the highest-scoring 0.1% of pixels per image. AUPRO integrates per-region overlap up to 30% false positive rate. These are ordinary binary-mask metrics at working resolution. They do not implement LOCO's official saturation rules for ambiguous logical masks.

| Product | Split | Pooled Dice | Mean Dice | Precision | Recall | IoU | Image AUROC | Pixel AUROC | AUPRO |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Juice bottle | logical | 87.11 | 82.47 | 90.89 | 83.64 | 77.17 | 99.95 | 96.15 | 91.04 |
| Juice bottle | combined | 86.98 | 78.55 | 90.42 | 83.80 | 76.96 | 99.68 | 96.42 | 91.06 |
| Juice bottle | structural | 86.10 | 72.63 | 87.38 | 84.86 | 75.60 | 99.26 | 98.39 | 91.66 |
| Breakfast box | logical | 81.82 | 73.52 | 85.32 | 78.59 | 69.23 | 95.30 | 92.61 | 86.35 |
| Breakfast box | combined | 82.90 | 45.37 | 86.04 | 79.99 | 70.80 | 79.41 | 92.73 | 59.41 |
| Breakfast box | structural | 86.28 | 19.42 | 88.24 | 84.40 | 75.87 | 64.74 | 93.27 | 34.14 |
| Screw bag | logical | 93.44 | 43.16 | 93.07 | 93.81 | 87.69 | 78.68 | 96.59 | 47.98 |
| Screw bag | combined | 93.27 | 54.92 | 92.93 | 93.62 | 87.39 | 85.33 | 96.59 | 57.18 |
| Screw bag | structural | 85.34 | 74.57 | 86.22 | 84.48 | 74.43 | 96.45 | 92.41 | 79.85 |

## Error analysis

Large missing-item annotations explain much of the gain on screw bags. The first count-based version reached 81.98% logical Dice but six damaged bags triggered alarms over the entire enclosure. Structural Dice fell to 0.86%. Inspecting the largest pixel errors showed that broken outlines confused the part counter. That led to the first correction below. Later experiments focused on missed areas and false positives from reflections.

| Cumulative changes to the screw-bag detector | Structural Dice |
|---|---:|
| Gradient voting, count consistency, normal color envelope and background intrusions | 53.97% |
| Residual texture after matching elongated parts | 61.54% |
| Independent enclosure edges and inner and outer circular boundaries | 66.38% |
| Refinements to missing arcs and appearance comparisons | 73.57% |
| Low-contrast ends and weak residual texture | 78.19% |
| Number of reflective ends compared with normal validation images | 79.62% |
| Boundary estimates and local surface changes along matched parts | 82.13% |
| Periodic extensions, flat gaps, small rings and faint objects | 83.90% |
| Connected torn edges, terminal color checks and refined shape boundaries | 84.78% |
| Distinguishing extra parts from obstructions inside normal parts | 85.34% |

In the last change a textured center on an extra part now contributes the whole outline. A smooth center leaves an opening. These development runs include changes to several settings. They cannot establish an isolated causal effect for each feature.

## Completely missed defects

The following counts use the same fixed threshold as Dice. A miss means zero intersection with the annotation, even when the detector marked pixels elsewhere.

| Product | Logical misses | Structural misses |
|---|---:|---:|
| Juice bottle | 6 / 142 | 1 / 94 |
| Breakfast box | 9 / 83 | 69 / 90 |
| Screw bag | 67 / 137 | 7 / 82 |

Large areas of mixed material dominate breakfast-box structural Dice. Its mean per-image Dice is only 19.42%. Large missing-item regions have a similar effect on screw-bag logical Dice, where mean per-image Dice is 43.16%. These are the most important limitations for individual inspections. The next experiments should prioritize smaller defects and incorrect counts with a separate development split.

## Verification

Two seed-42 fits per category produced byte-identical reports, region images and saved maps across 946 test images. The separate pixel audit reproduced all nine pooled Dice values. A third screw-bag fit with `--seed 7` gave exactly the same aggregate pixel counts as seed 42 on all three splits. All nine strict gates passed. On screw-bag structural images plus the good controls, the predictions covered 145,088 pixels, the annotations covered 148,078 and the overlap was 125,092. This gives 2 × 125,092 / (145,088 + 148,078) = 85.3387%. The [machine-readable results](normal_parts_transfer_results.json) include the pixel counts and the number of images with no overlap for each category.

These results demonstrate repeatability on the development benchmark. A stronger test would freeze the selection rules, learned-model settings and thresholds before evaluating a new product category. A blind evaluation should report both pooled and per-image Dice and the number of completely missed defects.
