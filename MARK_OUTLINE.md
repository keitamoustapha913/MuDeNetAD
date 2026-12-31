# Learning a mark's outline after it is detected

A surface mark detector already chose two correct centers in breakfast-box structural image 034. Its color threshold included 60 healthy pixels among 219 predicted. We investigated whether learning the boundary could preserve more of the mark while removing the surrounding surface.

## Why condition on an existing warning?

The [patch ranking experiment](MARK_SEARCH.md) found better candidates but also produced healthy alarms. In exploratory training, resampling the hardest healthy candidates reduced validation-calibrated false alarms on healthy test photos from three to one at seed 42 and increased them from zero to four at seed 7. A separate dense network trained to search the patches for simulated curves also made six healthy errors at seed 42. Neither experiment supplied a reliable new alarm.

The new network answers a narrower question after the existing detector decides to flag a mark. Which pixels belong to the region around the selected center? The original masks still determine which proposals overlap, the count of distinct marks and which scores exceed healthy limits. The new network runs only on accepted patches. If the learned mask misses the center or has no support within the material, we keep that mark's earlier outline. An earlier detector's nonempty mask still takes priority.

## Training and calibration

We generate 4,096 edits of healthy patches from an automatically selected material region. Edits alternate between darkening the original surface and painting a noisy gray stroke. Width, length, curvature, displacement and edge blur vary. The network predicts a score per pixel with a weighted binary loss. It sees reflected versions during training. We select a threshold by mean patch Dice on 512 new artificial marks from healthy validation photos. The thresholds were 0.5 and 1.5 at seeds 42 and 7.

The patch dimensions, stroke generator, loss weighting and requirement to keep the connected region containing the center are engineered. Both seeds share the same simulated examples.

## Results

| Breakfast structural 034 | Previous | Learned at 42 | Learned at 7 |
|---|---:|---:|---:|
| Correct pixels out of 195 | 159 | 146 | 149 |
| Extra healthy pixels | 60 | 19 | 24 |
| Dice (%) | 76.81 | 81.11 | 80.98 |

The new outlines include less healthy surface and lose some true pixels. They would be a poor replacement for every existing warning. On structural 021 at seed 7, for example, the isolated proposal shrank from 431 correct pixels to 49 out of 499. An earlier stage already handled that photo and its final prediction stays unchanged.

We also drew a quarter-circle stroke in each of 102 healthy test photos. The table includes misses as zero. Each before and after comparison uses the same simulated edits.

| Seed | Previous hits | Learned hits | Previous mean Dice (%) | Learned mean Dice (%) |
|---|---:|---:|---:|---:|
| 42 | 86 | 86 | 63.91 | 73.70 |
| 7 | 81 | 81 | 63.22 | 69.85 |

An independent rerun of the isolated stage matched every archived proposal at both seeds. The following controls use randomly oriented straight strokes on the same 102 healthy test photos per condition. A triple counts as fully covered only if every stroke has at least one correct pixel.

| Measure at seeds 42 / 7 | Previous | Learned |
|---|---:|---:|
| Single mean Dice (%) | 59.29 / 54.06 | 74.71 / 67.38 |
| Pair mean Dice (%) | 59.22 / 59.14 | 78.83 / 77.37 |
| Triple mean Dice (%) | 62.21 / 62.82 | 74.18 / 75.27 |
| Pairs with both marks touched | 74 / 64 | 74 / 64 |
| Triples with all marks touched | 39 / 41 | 32 / 33 |

The smaller outlines improve average precision on 034, but a group can lose overlap with one of its members. The decline in fully covered triples warrants separate evaluation of closely spaced marks.

In the incremental five-product replay, only breakfast structural 034 changed. The marks stage was refitted and evaluated on all 275 breakfast test images. Earlier stages used archived measurements. The other four products did not qualify for the marks stage.

| Measure at seeds 42 / 7 | Previous | Learned |
|---|---:|---:|
| Breakfast structural mean Dice (%) | 65.49 / 64.83 | 65.54 / 64.88 |
| Five-product structural mean Dice (%) | 74.56 / 74.44 | 74.57 / 74.45 |
| Photos with overlap out of 993 | 973 / 972 | 973 / 972 |
| Healthy alarms out of 575 | 0 / 0 | 0 / 0 |

All 15 pooled thresholds held at both seeds. The improvement across the benchmark is small. This experiment recovers no missed photographs. We used the benchmark during development, so evidence of transfer to unfamiliar products is still needed.

## Reproduction

Use the environment and roots from [the five-product notes](LIVE_INVENTORY.md). The first two commands audit the isolated stage before and after changing the outline. The final commands rerun the full image pipeline and check it against archived counts.

```bash
python -m normal_parts.material_marks_check --arcs "${roots[@]}"
python -m normal_parts.material_marks_check --arcs --refine "${roots[@]}"
for seed in 42 7
do
    python -m normal_parts.live_composition_check "$seed" "${roots[@]}"
done
```

The live pipeline enables the learned outline with the default wide search. Use `--without-mark-outlines` for the previous behavior. The archived `normal_parts_mark_outline_results.json` retains only the proposals needed for replay. Each triple gives annotated pixels, correctly predicted pixels and total predicted pixels.
