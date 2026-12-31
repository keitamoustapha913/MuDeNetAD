# Finding nearby marks after a warning

The [learned outline](MARK_OUTLINE.md) improved mean Dice but touched fewer complete sets of three simulated marks. Two decisions could hide a mark. First, the original color outlines used to count distinct marks can overlap even when the learned outlines would be separate. Second, the primary classifier can stop the search before the wider classifier sees all 24 views. The calibrated rank thresholds can also limit how many views reach the outline network.

## What changed

Once the original detector raises a warning, the wider neural classifier reviews all its candidate patches. We retain views with positive logits. The segmentation network must also identify a connected mark at the center of each patch. We add those pixels inside the discovered material to the existing mask. The alarm decision and the initial mask remain intact. This check can add false pixels to an existing warning. It cannot issue a new warning on a previously clear photo.

Running the outline network directly on a larger unaligned neighborhood produced considerable background clutter. On breakfast structural 034 at seed 42 it expanded the prediction from 165 to 510 pixels, only 173 of which overlapped the actual damage. The network was trained on small patches aligned with a mark. The new method keeps the aligned views.

## Repeating the original check

In the [earlier simulation](MARK_OUTLINE.md), three marks had centers on one line, 20 pixels apart. Each column gives the results for seeds 42 and 7 over the same 102 healthy test photos. The count requires touching all three separate connected components.

| Measure | Before | After |
|---|---:|---:|
| Triples with all three marks touched | 32 / 33 | 64 / 65 |
| Triple mean Dice (%) | 74.18 / 75.27 | 81.79 / 82.30 |
| Pair mean Dice (%) | 78.83 / 77.37 | 79.27 / 79.56 |
| Single mean Dice (%) | 74.71 / 67.38 | 74.42 / 66.81 |
| Curved mean Dice (%) | 73.70 / 69.85 | 75.41 / 73.02 |

The small decline on isolated straight strokes shows the cost of allowing additional pixels. We therefore also varied the spacing and measured how much of each stroke was recovered.

## Measuring individual marks

In a separate simulation we added one to three strokes to each of 102 healthy breakfast test photographs. We varied their lengths, widths, directions, positions, color and blur. Later strokes have independent directions and distances from the first. Each stroke has its own mask, including where strokes touch. We measure how often at least half the pixels of **each** stroke are covered. Shared pixels count toward both strokes. Mean Dice uses the union and includes missed photos as zero.

| Strokes | Seed | Warnings before and after | Half of each before | Half of each after | Mean Dice before | Mean Dice after |
|---|---:|---:|---:|---:|---:|---:|
| One | 42 | 79 | 79 | 79 | 68.57% | 69.26% |
| One | 7 | 77 | 77 | 77 | 68.60% | 69.61% |
| Two | 42 | 96 | 56 | 72 | 73.18% | 79.18% |
| Two | 7 | 95 | 58 | 69 | 74.64% | 79.03% |
| Three | 42 | 101 | 27 | 64 | 71.56% | 82.64% |
| Three | 7 | 100 | 24 | 61 | 71.18% | 82.23% |

The following comparison splits the wider classifier's views using the original color outlines. Each row starts with the same confirmed mask. We then allow the network to add pixels from a different group of candidates.

| Candidates revisited | Triples with half of each covered at 42 / 7 | Mean Dice at 42 / 7 |
|---|---:|---:|
| None | 27 / 24 | 71.56% / 71.18% |
| Distinct views only | 53 / 49 | 78.24% / 78.02% |
| Remaining views only | 52 / 49 | 79.47% / 79.61% |
| All views | 64 / 61 | 82.64% / 82.23% |

Both groups contribute. The remaining views include proposals with overlapping or empty original outlines. The distinct group can include proposals absent from the primary classifier or excluded by rank calibration. This comparison does not isolate those individual causes.

## Real photographs

Only breakfast boxes qualified for the mark detector. We evaluated all 275 real breakfast test photos at both seeds. The isolated proposal on 031 gained correct pixels at both seeds, but an earlier stage already handled that photo. The incremental five-product replay changed only breakfast structural 034 at seed 42. It gained 22 correct and seven extra healthy pixels. Dice improved from 81.11% to 86.38%. At seed 7 it remained 80.98%. No previously missed photos were recovered.

The replay reused earlier measurements for other stages. All 15 pooled thresholds held with 973 / 972 of 993 defective photos overlapping and no warnings on 575 healthy photos. The development benchmark informed this change. The larger gains on simulated groups need verification on unseen real damage.

## Reproduction

Use the setup from [the five-product notes](LIVE_INVENTORY.md).

```bash
python -m normal_parts.mark_revisit_check --split "${roots[1]}"
python -m normal_parts.material_marks_check --revisit --arcs "${roots[@]}"
```

The first command reports the four candidate groups in table order. Each array gives photo count, warnings, all strokes touched, at least half of each stroke covered and mean Dice in percent. The second command refits the isolated stage and audits the original simulations and all real proposals. The live composition audit accepts `--without-mark-revisit` for the previous behavior.
