# Learning how many items of each kind belong in a region

The [material detector](SHARED_GRAIN.md) could recognize a compartment full of fruit even when all the fruit was of the same kind. Its average appearance could look normal. It also painted nearly a whole compartment for some single missing items. We tested whether the system could find separate pieces inside regions it had already discovered, learn their usual mix and use the space they occupy to narrow a warning.

## From regions to separate items

The starting point is the same normal-only material discovery on the first 96 healthy training photos and all healthy validation photos in each collection. The new check receives each candidate region without its product name or coordinates supplied by a person.

We split saturation into two groups using Otsu's threshold, close small holes and measure how far each foreground point lies from the boundary. Peaks of that distance give possible centers and sizes. Suppressing nearby peaks helps prevent one object being counted twice. A region qualifies only if every healthy training and validation photo has the same number of centers and at least two are present. No expected count is provided.

One breakfast-box region qualified with three centers in all 158 photos. Its estimated median radius was 17.21 cells on the 160 by 128 grid. We estimate the space available to the pieces by drawing disks at training centers and enclosing them in a convex hull. The fraction covered by the saturation mask ranged from 55.07% to 73.21% on healthy training and validation examples.

## Learning a consistent mix

For each item we measure color, channel differences, hue, saturation and fine texture around the center. Five statistics on each of eight channels give 40 measurements. We reuse the [neural partition objective](normal_parts/shared_roles.py) to encourage distinguishable item types and consistent totals across healthy examples. It has two output classes. We accept the split only if both classes are present in the typical inventory and the counts recur in at least 98% of the healthy training and validation examples combined.

We compare four alternatives.

* **Single** checks the type counts using one crop per item. If one type disappears, highlight the learned footprint. Otherwise highlight the examples of the overrepresented type.
* **Paired** requires matching assignments from a crop and its central 80% by side length. This tests whether the decision depended on including the edges.
* **Gaps** also looks for unusually low foreground coverage. It subtracts disks around remaining items from the footprint and removes narrow gaps with a morphological opening scaled to the learned radius.
* **Checked** also reconsiders a broad regional warning when coverage stays within the healthy range and no type violation is confirmed. It falls back to the inspector before material learning if the warning covers more than half of the footprint and fewer than a tenth of its area in pixels outside it.

The last rule can suppress real damage when touching items merge. An unconfirmed count is weak evidence of normality. The saturation transform, two-class objective, crop scales, thresholds and outline rules are engineered. Test failures influenced development. These results are retrospective.

## Does the grouping matter?

We repeated the fit after shuffling the 288 training items across sets of three. Individual descriptors stayed the same. We then measured predicted counts on the original intact groups.

| Training arrangement | Seed | Typical split | Training sets with that split | Validation sets with that split |
|---|---:|---|---:|---:|
| Intact | 42 | Two and one | 96/96 | 61/62 |
| Intact | 7 | One and two | 96/96 | 62/62 |
| Shuffled | 42 | All in one class | 96/96 | 62/62 |
| Shuffled | 7 | All in one class | 96/96 | 62/62 |

The class indices can switch between runs. Both intact fits found two types, whereas both shuffled fits collapsed to one class and would fail the acceptance rule. This supports a contribution from the grouping of pieces in normal photographs. It does not establish semantic fruit recognition.

## Breakfast-box results

Each pair shows seeds 42 and 7 on the same 275 test photos.

| Method | Logical Dice | Structural Dice | Combined Dice | Healthy alarms out of 102 |
|---|---:|---:|---:|---:|
| Previous | 80.803 / 77.666% | 79.299 / 78.714% | 80.442 / 77.975% | 1 / 3 |
| Single | 83.385 / 82.189% | 74.130 / 74.997% | 81.655 / 81.041% | 4 / 6 |
| Paired | 84.271 / 83.058% | 78.554 / 78.714% | 82.872 / 82.036% | 1 / 3 |
| Gaps | 85.329 / 83.991% | 78.554 / 78.714% | 83.661 / 82.738% | 1 / 3 |
| Checked | 85.329 / 83.991% | 80.786 / 80.572% | 84.251 / 83.220% | 1 / 3 |

Both runs cleared the 80% logical and combined goals. Logical overlap rose from 71 / 70 to 75 / 74 of 83 defective photos. Mean logical Dice per photo rose from 69.199 / 65.725% to 74.772 / 72.633%. Damage overlap stayed at 31 / 28 of 90. The 85% structural goal is still open, and mean structural Dice per damaged photo was only 24.366 / 22.408%. Reducing the area of incorrect warnings did little for missed damage.

## Reproduction

Run from the repository root in the project environment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m normal_parts.shared_portions_control "$BREAKFAST_BOX"
for seed in 42 7
do
  python -B -m normal_parts.shared_portions_report verify "$seed" \
    "$JUICE_BOTTLE" "$BREAKFAST_BOX" "$SCREW_BAG" "$PUSHPINS" "$SPLICING_CONNECTORS"
done
```

The control prints the seed, training arrangement and two histograms of class-one counts from zero through three, first training and then validation. The [seed 42](shared_portions_42.txt) and [seed 7](shared_portions_7.txt) reports record the number of items, count in class one, minimum and maximum coverage and median radius in the split row. The metric rows follow the previous report format with the number of qualifying inventories in field four. The evaluation refits eligibility on all five collections. Only breakfast boxes qualified, so the four other collections carry forward their previous scores. It checks the prior breakfast-box scores before reporting the alternatives. Test annotations enter after prediction. Verification compares the printed results at three decimal places for Dice.
