# Which pixels support a coarse neural warning?

After the [material review](SITE_MATERIAL_RANGE.md), the first run still predicted 383,919 extra pixels across healthy and physically damaged breakfast boxes. Several broad warnings came straight from the coarse segmentation network. The same issue occurred on other products.

## One check across five collections

Learn the normal color and contrast at each location from healthy training photos. Each four-by-four tile contributes its mean and standard deviation in three color channels. Divide deviations from the training mean by the normal variation, with a floor of two intensity units. Smooth the length of this six-dimensional deviation over three by three tiles. Calibrate the cutoff on healthy validation scores.

Only trim a prediction if it is identical to both the original neural mask and the intermediate patch prediction. A component or relationship warning may correctly include ordinary-looking pixels. The check never adds pixels. It assumes repeatable camera positioning. No pushpin masks qualified in this replay.

## Standalone results from replay

Pairs give seeds 42 and 7. Pooled Dice includes healthy alarms.

| Product | Logical Dice (%) | Combined Dice (%) | Structural Dice (%) | Mean structural per damaged photo (%) |
|---|---:|---:|---:|---:|
| Juice bottle | 83.34 / 83.46 | 82.28 / 82.36 | 74.97 / 75.33 | 54.87 / 55.48 |
| Breakfast box | 85.10 / 83.71 | 85.44 / 84.28 | 86.20 / 85.82 | 48.46 / 45.61 |
| Screw bag | 93.32 / 93.09 | 91.44 / 91.03 | 13.82 / 13.34 | 16.55 / 17.95 |
| Pushpins | 91.97 / 91.98 | 91.27 / 91.28 | 43.56 / 43.63 | 26.62 / 28.16 |
| Splicing connectors | 93.12 / 93.12 | 90.31 / 90.20 | 42.83 / 42.27 | 18.61 / 18.31 |
| All | 89.90 / 89.57 | 88.27 / 87.86 | 72.42 / 71.29 | 33.83 / 33.87 |

| Cutoff | Box structural Dice (%) | All structural Dice (%) | All mean structural per photo (%) |
|---|---:|---:|---:|
| Previous | 82.78 / 84.00 | 69.47 / 68.70 | 33.25 / 33.38 |
| 85th percentile | 85.80 / 85.60 | 72.14 / 71.04 | 33.76 / 33.84 |
| 90th percentile | 86.20 / 85.82 | 72.42 / 71.29 | 33.83 / 33.87 |
| 95th percentile | 86.48 / 85.99 | 72.65 / 71.51 | 33.62 / 33.63 |

We retained the 90th percentile because it gave the best per-photo average in both runs. These are retrospective comparisons. A blind test is still needed.

The check improved Dice on 18 defective photos in each run and reduced it on three and seven. Connector 048 lost much of its true overlap, from 2,890 to 425 pixels and from 2,819 to 414. Complete physical misses stayed at 196 and 198. Healthy alarms stayed at 33 and 35.

On boxes the first run removed 129,698 false positive pixels at the cost of 4,513 correct pixels. The second removed 68,668 false positives at the cost of 4,074 correct pixels. The lowest structural Dice after dropping any one healthy or damaged box was 85.46% and 85.03%. The second result is close to the target. Both runs still missed more than a quarter of damaged boxes.

## Verification scope

We screened archived counts for unchanged area and overlap at all three stages. We reloaded the intermediate masks and checked their counts against the annotations for all 95 candidates across both runs. The implementation reproduced the three experimental masks' counts in all 285 comparisons. Equal counts cannot establish identical upstream pixels. The full pipeline checks pixel equality directly before applying the refinement.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --fine-support
python -m unittest tests.test_site_fine_support
```

## Full rerun of the baseline

We ran the five-product command above from revision `0e6d8d3` and compared the complete `fine90` per-photo count dictionaries against the original replay. Each seed matched across 1,568 images. These SHA-256 digests cover image keys and the three counts (marked pixels, overlap, predicted pixels), serialized with Python's `json.dumps(records[seed, "fine90"], sort_keys=True).encode()`.

| Seed | SHA-256 of both the fresh run and replay |
|---|---|
| 42 | `22131a81ad1a3de1f57ae2d2d4346448de671de34681a90ae721196fb9859c2d` |
| 7 | `e53e9798dcab90353987b8bd2a5ba8ac5ef188762d974a00ff16cd19d27049bb` |

This establishes count reproducibility through the fine support stage. Equal counts cannot prove pixel identity. Later connector and inventory refinements were outside this run.
