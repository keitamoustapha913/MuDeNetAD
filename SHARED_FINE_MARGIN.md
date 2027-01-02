# Do harder healthy examples improve defect outlines?

The [fine decoder](SHARED_FINE_DECODE.md) can draw inside a coarse patch, but the predicted outlines still miss many defects. We tested whether showing it more difficult healthy pixels improves its ability to stop at the edge of a defect. We also measured how much damage the decoder never gets a chance to inspect.

## Controlled comparison

The [sampling experiment](normal_parts/shared_fine_margin.py) retrains the joint decoder using the same 128 artificially edited photos per product, frozen context, network initialization and training schedule. It preserves every positive sample and half the negative samples. Each photo supplies 256 edited and 768 unedited pixel draws with replacement.

* **Uniform** is the previous joint decoder. All 768 healthy examples are drawn from outside the artificial defect.
* **Boundary** redirects 384 healthy draws into the five-pixel band outside the edit, using a square neighborhood on the 192 by 192 grid.
* **Mined** redirects the same draws into the highest scoring 5% of healthy pixels on that edited training image according to the uniform decoder. The new network starts from the original initialization. The first model only helps select pixels.

Every method uses the same coarse photo alarm. Once a photo passes, the default rule highlights pixels with a positive logit. We also test each network with its own 99.9th percentile cutoff across pixels on unedited healthy validation photos. A pixel percentile does not set a photo false-alarm rate. No test annotation is used for training or setting a threshold.

## How to read the error counts

Precision measures the fraction of highlighted pixels that really are defective. Recall measures the fraction of defective pixels highlighted. Precision includes false highlights on healthy photos. For a given defect type we split the missed pixels into two groups.

1. The photo raised an alarm but the outline missed these pixels.
2. The photo raised no alarm so the decoder could never highlight these pixels.

For a total of A defective pixels with S on silent photos, an ideal decoder after this alarm could recover at most A − S pixels. Giving it no false highlights and perfect pixel-level access on every alerted photo yields an upper bound of 2(A − S) / (2A − S) on pooled Dice. The bound is optimistic because it ignores grid limitations. It applies only to this experimental photo alarm.

## Results across five products

Pairs show seeds 42 and 7 on the same 1,568 evaluation photos. Each number in this first table is a theoretical upper bound conditional on the frozen alarm.

| Product | Logical Dice ceiling | Structural Dice ceiling | Combined Dice ceiling |
|---|---:|---:|---:|
| Juice bottle | 79.53 / 81.51% | 88.60 / 93.81% | 80.79 / 83.27% |
| Breakfast box | 73.18 / 73.18% | 41.28 / 41.28% | 66.73 / 66.73% |
| Screw bag | 25.38 / 24.84% | 66.63 / 62.53% | 26.50 / 25.83% |
| Pushpins | 10.87 / 13.04% | 97.06 / 97.14% | 13.31 / 15.38% |
| Splicing connectors | 83.57 / 75.13% | 54.73 / 61.08% | 82.30 / 74.44% |

The experimental alarm alone makes 10 of the 15 targets unreachable in seed 42 and 11 in seed 7. It excludes 85.47 / 85.82% of logical defect pixels on screw bags and 94.25 / 93.03% on pushpins. A perfect outline on every remaining photo would still fall far short.

The next table shows measured structural Dice. The first three methods have the same default pixel cutoff. The fourth adds healthy pixel calibration to boundary sampling.

| Product | Uniform | Boundary | Mined | Boundary calibrated |
|---|---:|---:|---:|---:|
| Juice bottle | 54.85 / 53.48% | 42.06 / 43.15% | 37.02 / 39.31% | 13.85 / 17.97% |
| Breakfast box | 10.83 / 13.46% | 6.67 / 7.80% | 6.79 / 8.70% | 2.12 / 3.34% |
| Screw bag | 13.96 / 13.61% | 13.86 / 15.45% | 18.66 / 18.94% | 9.97 / 11.18% |
| Pushpins | 0.84 / 1.01% | 2.37 / 2.72% | 1.93 / 2.74% | 6.49 / 8.38% |
| Splicing connectors | 13.40 / 19.20% | 18.73 / 22.98% | 18.44 / 20.75% | 16.27 / 14.11% |

Harder examples helped structural Dice for some products while costing logical coverage. On connectors, boundary sampling reduced logical Dice from 32.67 / 31.20% to 20.45 / 17.79%. No variant is a consistent improvement.

### Two different failure modes

On breakfast boxes, 1,071,119 of 1,447,627 physical defect pixels were on silent photos in both runs. In seed 42, mining increased structural precision from 54.52% to 68.45% but recall fell from 6.01% to 3.57%.

On pushpins, only 1,878 / 1,828 of 32,867 physical defect pixels were on silent photos. The uniform decoder produced 4,591,211 / 3,556,579 false positive pixels, including healthy photos. Calibrated boundary sampling reduced this to 229,103 / 139,402. It also reduced correct pixels from 19,401 / 18,182 to 8,787 / 7,536. The gain in Dice hides lower recall.

The next priority is a logical detector that can inspect every photo independently of the coarse alarm. The physical branch also needs a way to reject ordinary material at moving sites. The shared inspector remains unchanged.

## Reproduction

The [experiment report](shared_fine_margin_results.txt) uses the [earlier metric order](SHARED_FINE_DECODE.md#reproduction) for score rows. The suffix cal denotes a validation pixel cutoff. For each anomaly type the additional rows give true pixel count, correct highlights, incorrect highlights on defective photos, incorrect highlights on healthy photos, true pixels on silent photos, precision and recall.

The [recount](normal_parts/shared_fine_margin_audit.py) recomputes all pooled Dice scores from these counts, including healthy false positives once for combined Dice. The [error breakdown](shared_fine_margin_audit_results.txt) lists uniform decoder false positives, missed pixels on alerted photos, missed pixels on silent photos, percentage of true pixels on silent photos and maximum possible Dice with the fixed alarm. This analysis uses test annotations only for retrospective evaluation.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B -m normal_parts.shared_fine_margin_report \
  ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_fine_margin_results.txt -
.artifacts/vision/bin/python -B -m normal_parts.shared_fine_margin_audit | diff -u shared_fine_margin_audit_results.txt -
```
