# Finding a broken component when the part finder fails

A part with a large piece missing may look too different from a normal part to be found. A detector that only inspects recognized parts can then overlook the damage entirely. Several of the same damaged screw bags had no correct overlap in either [earlier run](REGION_REPAIR.md).

## Training from normal images

We use the existing repeated-pattern search to estimate component positions and scale on good training images. We crop around these positions, change the orientation and remove a random fragment. Pixels near the center of the normal pattern provide a fill color. We give more weight to removed pixels whose appearance changed substantially. A small convolutional network learns to locate the changes. It also sees intact crops and random areas of the photograph.

At inspection time the network scans the image directly at four orientations. It needs no list of detected parts. A connected region qualifies if its strongest prediction exceeds the highest peak seen on the normal training photographs. This check fills empty predictions after the [silhouette comparison](BACKGROUND_INTRUSION.md#follow-up-with-actual-pixel-overlap). The training corruption, four views and fallback rule are engineered choices.

## Measured effects on screw bags

Each row reuses the same 341 test images per run. Values show seeds 42 and 7 respectively. The stage comparison refits the new models and uses saved counts for the earlier predictions. The model was developed with feedback from these test cases.

| Stage | Structural Dice | Mean per damaged image | Complete misses out of 82 | Alarms on good bags |
|---|---:|---:|---:|---:|
| Region repair | 65.29 / 66.84% | 49.33 / 50.15% | 27 / 27 | 6 / 6 |
| [Refine enlarged components](PROPOSAL_DIFFUSION.md) | 68.22 / 68.08% | 49.57 / 50.54% | 27 / 27 | 5 / 6 |
| Require spatial agreement for tears | 68.32 / 70.73% | 49.62 / 51.49% | 27 / 26 | 5 / 6 |
| Add fragment search | 68.99 / 71.53% | 55.01 / 58.51% | 21 / 18 | 5 / 6 |

The final logical Dice scores were 96.58% and 96.30%. Combined Dice reached 96.06% and 95.80%. The improvement in mean Dice is larger than the improvement in pooled Dice because many recovered fragments are small. The structural target of 85% remains unmet. The fallback cannot rescue a misplaced warning once another stage has highlighted any pixels.

We compared calibration using maximum connected mass and maximum pixel confidence. The validation peak with no dilation recovered one additional defect in each run, but added an alarm on a good bag at seed 42. We retained the training peak. Expanding the masks with a five- or nine-pixel kernel reduced pooled Dice in both runs.

## Reproduction

Set ROOT to the dataset directory and OUT to an empty output directory. The stage archive maps each seed string to the corresponding fragment output. The live archive uses the same structure with integrated outputs.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for seed in 42 7; do
    python -m normal_parts.fragment_search_check "$ROOT" "$seed" "$OUT/fragment-$seed.json.xz"
    python -m normal_parts.repeated_inspector_check "$seed" "$ROOT" "$OUT" --fragments
done
python -m normal_parts.fragment_search_results
python -m unittest tests.test_fragment_search tests.test_spatial_intrusion tests.test_proposal_diffusion
```

## Sensitivity to training and image selection

We fixed the fallback rule, retrained only the fragment network at two extra seeds and replayed each against both pre-fragment baselines. This checks the fragment network independently of the earlier stages. All four combinations improved mean structural Dice. Seed 13 added one false alarm in each comparison.

| Earlier stages | Fragment seed | Structural Dice | Mean per damaged image | Misses | Clean alarms |
|---|---:|---:|---:|---:|---:|
| 42 | 13 | 68.95% | 55.77% | 20 | 6 |
| 42 | 99 | 69.06% | 56.04% | 20 | 5 |
| 7 | 13 | 71.44% | 58.49% | 18 | 7 |
| 7 | 99 | 71.50% | 58.66% | 18 | 6 |

We drew 5,000 paired bootstrap samples of complete photographs, separately resampling good and structurally damaged images. The middle 95% of pooled Dice changes from region repair through the final fallback ranged from +0.76 to +7.82 points at seed 42 and +1.21 to +10.54 at seed 7. Both runs still missed the same 16 damaged photographs. These ranges describe sensitivity to the existing benchmark mix. Development used feedback from this benchmark, so the ranges cannot establish generalization to fresh products.

Repeat the fragment-only command with seeds 13 and 99 to reproduce the additional fits. Run `python -m normal_parts.fragment_audit` to check the archived comparisons.

## Full detector verification

Both full refits matched all 682 screw-bag records for route, annotated area, predicted area and overlap. Run `python -m normal_parts.fragment_search_results --live normal_parts_fragment_search_live.json.xz` to compare them. The [five-product report](FIVE_PRODUCT_PROGRESS.md) uses these results and the unchanged predictions for the four other products.
