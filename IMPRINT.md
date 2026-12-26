# Checking whether a supposedly missing component is visible

On four good juice bottles one run highlighted exactly 10,672 pixels each time. That repeated area came from an expected component outline. The initial detector sometimes lost track of a label and treated it as missing. On a damaged bottle the same mechanism could highlight an entire label for a small tear.

## Looking again at the image

The neural landmark detector supplies component locations in normal photographs. The system estimates each region's size from normal crops and groups images by appearance. It discovered three groups on bottles. It learns a separate reference for each component in each group.

Imagine sliding several transparent copies of a label over one another until the printed details line up. We repeat that alignment three times, using the median detail as the next reference. A small rotation can improve alignment too. The system then estimates the usual range of color at each position. It allows for small changes in neighboring pixels and learns the normal range of movement. Normal validation photographs calibrate match quality, displacement and the strongest local differences.

When the earlier prediction has the same area as the component warning, the detector checks again. It keeps existing relationship and fill-level warnings and preserves unusual displacements. If all parts match normal examples closely and show no local damage, it falls back to the existing neural surface detector. If the parts are recognizable but some pixels look unusual, it can replace the outline with a smaller mask. When there was no warning, a new one requires a peak exceeding twice the validation maximum.

The rules and multipliers are engineering choices. The check uses prediction area as a proxy for the source of a warning, so two different masks of equal size could be confused. It uses no manual label coordinates. Only the bottle collection qualified through the existing context model with a single reliable link and a learned appearance model. The other four products reuse earlier verified results.

## What changed on juice bottles?

Values show seeds 42 and 7 in that order. Dice is in percent. Misses count damaged photographs with zero correct pixels out of 94.

| Method | Structural Dice | Mean per damaged image | Misses | Good images flagged |
|---|---:|---:|---:|---:|
| Previous | 63.17 / 65.62 | 53.02 / 47.83 | 20 / 28 | 6 / 2 |
| Recheck existing warnings only | 74.79 / 73.95 | 57.69 / 50.90 | 20 / 28 | 3 / 2 |
| Fill empty predictions only | 63.68 / 67.16 | 62.38 / 60.99 | 8 / 11 | 8 / 2 |
| Both with translation alone | 75.25 / 75.59 | 66.80 / 63.85 | 8 / 11 | 6 / 5 |
| Both with lower threshold for new warnings | 75.33 / 75.57 | 68.49 / 65.70 | 6 / 9 | 9 / 6 |
| Both with rotation and stricter threshold | **75.32 / 75.59** | **67.05 / 64.06** | **8 / 11** | **5 / 2** |

Narrowing broad warnings explains most of the pooled improvement. Finding small defects explains most of the reduction in misses. Lowering the threshold recovered two extra cases in each run but added four false alarms in each. We retained the stricter threshold. Performance on good images still varies with training, and individual false alarms changed. Benchmark results informed the selection.

On structural image 051 a component warning covered 19,368 pixels at seed 42, with only 350 inside the defect. After finding both labels, the detector used the surface prediction and correctly highlighted 5,108 of the 5,486 damaged pixels. Some corrections lose coverage. On 087 a broad warning previously covered almost the entire defect. The smaller warning misses more than half of it.

## Reproducing the results

Use the juice bottle directory as ROOT. Use a fresh output directory for each comparison.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$OUT/rotate" "$OUT/translate"
for seed in 42 7; do
    python -m normal_parts.imprint_check "$ROOT" "$seed" "$OUT/translate"
    python -m normal_parts.imprint_check "$ROOT" "$seed" "$OUT/rotate" --rotate
    python -m normal_parts.repeated_inspector_check "$seed" "$ROOT" "$OUT" --imprint
done
python -m normal_parts.imprint_results --live normal_parts_imprint_live.json.xz
```

Fresh full fits reproduced all 660 bottle evaluations across the two seeds. Logical Dice reached 86.19% and 87.08%. Combined Dice reached 84.91% and 85.70%.

The last command checks the committed evidence. The stage archive groups outputs by seed, dataset directory name and alignment method. The integrated archive groups complete predictions by seed and dataset directory name. The two alignment experiments reuse landmark coordinates from the same normal training fit at each seed. The full inspector learns those coordinates again. The verifier checks the chosen route and the truth, overlap and prediction areas for each photograph. Equality of those three counts cannot establish identical pixel locations.
