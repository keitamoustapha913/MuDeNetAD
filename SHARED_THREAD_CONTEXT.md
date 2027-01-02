# Checking the opposite side of a damaged part

On screw bag 034, damage interrupted the repeating thread near the tip. The [previous check](SHARED_THREAD_DAMAGE.md) expected the thread to continue beyond a warning. A shorter template fit the damaged part better than the full one. The outline network had found some of the damaged area, but the inspector discarded it.

The new check looks across the part at the same position. If the opposite side still has the repeating pattern, the inspector has evidence that the damaged area belongs to the part. Both runs recovered 034. This was the only test photo whose prediction changed.

## How it works

The same two networks learn from healthy aligned parts with simulated damage. One estimates the strength of a warning along each side. The other draws candidate outlines. Instead of selecting only the strongest warning on a part, the inspector examines each connected outline that reaches the sampling line near the edge.

For each candidate, it measures the strongest warning inside the outline and how far the outline spans across the part. It also checks for repeating texture opposite the candidate. On healthy training and validation photos it records the largest warning score and the largest span among supported candidates. A new candidate must exceed **both** limits. The limits can come from different healthy examples.

The procedure uses the original alignment and normalized dimensions. The context window, frequency band, texture cutoff and requirement to exceed both limits are hand-designed. The longest learned part length sets the search range even when a shorter template fits better. A wider search can include nearby parts. If calibration finds no supported candidates, the previous detector handles the image.

A separate pilot trained a classifier on outline features and synthetic edits. It accepted too many healthy regions. We retained the two calibrated measurements. Test failures and the additional healthy photos influenced these decisions. The comparisons are retrospective.

## Real test results

Values are shown in the order [seed 42](shared_thread_context_42.txt) and [seed 7](shared_thread_context_7.txt). Each run includes 82 damaged bags and 122 healthy bags.

| Check | Damaged bags found | Healthy alarms | Structural Dice | Mean Dice per damaged photo |
|---|---:|---:|---:|---:|
| Previous | 77 / 77 | 1 / 1 | 85.526 / 85.628% | 76.350 / 75.868% |
| Warning score alone with opposite support | 78 / 78 | 4 / 4 | 85.307 / 85.445% | 76.813 / 76.504% |
| Outline span alone with opposite support | 78 / 78 | 1 / 2 | 85.589 / 85.595% | 76.813 / 76.504% |
| Both measurements without opposite support | 76 / 76 | 1 / 1 | 85.345 / 85.430% | 75.289 / 74.752% |
| Both with opposite support | **78 / 78** | **1 / 1** | **85.589 / 85.739%** | **76.813 / 76.504%** |

Without the opposite-side check, unrelated healthy outlines raised both alarm limits. The detector lost the earlier recovery of bag 021 and missed 034. The final check kept 021 and all logical and healthy predictions unchanged.

Bag 034 contained 1,018 damaged pixels. Run 42 highlighted 428 pixels, of which 275 were correct. Run 7 highlighted 630, of which 430 were correct. Dice reached **38.04% and 52.18%**. Both outlines still missed more than half of the damage.

## Additional healthy bags and simulated damage

The [stress tests](shared_thread_context_challenge.txt) used the remaining 264 healthy training bags after the first 96 used for fitting. The 60 healthy validation photos contributed to calibration. The new check alone flagged none of the 264 bags, matching the previous check. Warning score alone flagged 16 / 10. Outline span alone flagged 2 / 2.

We tested one edit per eligible aligned view. A bag can provide multiple views. The first exercise uses the same family of artificial chips used for training. The second cuts a rounded region from either side and fills it with reflected pixels from the outer edge of that photograph's aligned view. Neither exercise tests whether alignment would succeed after physical damage.

| Simulation | Previous hits | New hits | Previous mean Dice | New mean Dice |
|---|---:|---:|---:|---:|
| Training-style chips, 42 | 30 of 523 | 115 of 523 | 5.234% | 20.238% |
| Training-style chips, 7 | 47 of 508 | 131 of 508 | 8.679% | 23.918% |
| Reflected texture, 42 | 22 of 523 | 117 of 523 | 3.688% | 19.376% |
| Reflected texture, 7 | 43 of 508 | 129 of 508 | 7.609% | 22.270% |

Misses count as zero. The inspector still misses most simulated chips, particularly when the proposed outline is shallow or there is too little intact texture. The additional bags were used during development and cannot establish blind generalization.

## Reproduction

The evaluation used saved upstream models and masks and refitted the two networks. Both refits, a separate replay from saved candidate measurements and the live prediction path agreed on all 682 screw bag masks. The other four products retained their previous results. The report starts from the stage before either thread check. Its previous row reproduces the earlier thread detector. Each row gives the seed, product, comparison, pooled logical Dice, logical hits, pooled physical Dice, physical hits, pooled combined Dice and healthy alarms. Recomputed rows also give mean physical Dice, physical warnings with no correct pixels and mean logical Dice.

To regenerate upstream predictions as well, run from the project root.

```bash
set -eo pipefail
tmp=$(mktemp -d)
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_thread_context_report "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors} 2>"$tmp/$seed.log" \
    | diff -u "shared_thread_context_${seed}.txt" -
done
grep -hE '^[0-9]+ (old_reflected|new_reflected|score|depth|unverified|joint) ' "$tmp/"{42,7}.log \
  | diff -u shared_thread_context_challenge.txt -
```
