# Can two regions independently predict the same product variant?

Bottles had the weakest standalone logical Dice at both starts. Several mismatches were invisible to the previous inspector. A banana icon and cherry-colored liquid can each look normal separately.

## Finding two sources of information

We group normal images by their color histograms. A silhouette score selects the number of groups. We compare variation between groups with variation inside each group. When there is enough separation, we align normal images and look for a large region whose appearance changes across groups. We then search for smaller regions surrounded by that larger one.

Selecting the strongest pixel near a boundary picked the lower text label in the first run. Its edges exposed the surrounding liquid. That run missed every conflict in bottle photos 120 through 141. The second start did not pass the normal validation check. Ranking by the 95th percentile of variation inside the central two thirds of each candidate selected the fruit icon in both runs.

A convolutional classifier predicts the group from the inner patch. A separate classifier compares the mean color of informative surrounding pixels with the learned group centers. Those pixels exclude the patch. We require both classifiers to agree on all normal validation images before enabling the stage. Only juice bottles qualified among the five collections.

## When to issue a warning

We compared disagreement alone, unusual surrounding color alone, and combinations of the two. The selected rule triggers if the classifiers disagree or if the surrounding color is more than twice as far from its closest group as the worst normal validation example. Both highlight pixels with between-group variation above one tenth of the maximum within the selected outer region. The previous prediction is retained otherwise.

An alternative required familiar patch appearance and familiar surrounding color before accepting a disagreement. This discarded useful evidence of changed contents. A separate brightness cutoff at half the lowest normal training mean did not trigger on any test image.

## Results

| Bottle logical Dice | Seed 42 | Seed 7 |
|---|---:|---:|
| [Previous standalone inspector](MOTIF_SPACE.md) | 31.46% | 30.98% |
| Unusual surrounding color alone | 37.03% | 38.54% |
| Disagreement with both appearances familiar | 47.16% | 48.41% |
| Disagreement alone | 51.45% | 51.02% |
| Disagreement or unusual surrounding color | 53.59% | 54.84% |

Both runs selected a 73 by 69 pixel patch. We exchanged these patches after alignment, holding the pose fixed. Both runs reported zero conflicts in 54 same-group swaps and 54 conflicts in 54 different-group swaps. The groups came from the surrounding classifier and the stage already required validation agreement. This is a consistency check. Both runs also flagged all 22 real mismatches in test photos 120 through 141 through disagreement alone.

Bottle logical misses fell from 95 to 52 and from 84 to 46. Mean logical Dice per bottle rose from 12.78% to 34.87% and from 16.25% to 34.95%. Bottle structural Dice reached 31.52% and 34.56%, with mean structural Dice per damaged bottle below 10% in both runs. The shared outline is too broad for many small icon defects.

| Five products | Logical Dice | Structural Dice | Combined Dice | Logical misses | Good-photo alarms |
|---|---:|---:|---:|---:|---:|
| 42 before | 65.62% | 8.64% | 61.67% | 268 | 1 |
| 42 combined rule | 68.74% | 16.91% | 64.19% | 225 | 1 |
| 7 before | 66.67% | 7.69% | 61.09% | 270 | 3 |
| 7 combined rule | 69.70% | 13.38% | 63.93% | 232 | 3 |

The search criteria, mask construction and thresholds are manually chosen. This is a retrospective development experiment. The new stage ran on all five normal collections. Earlier predictions were replayed. The older hybrid system is separate.

## Reproduction

The first command reads saved counts. The loop fits the new stage for both seeds and the final command regenerates the archive.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.mode_islands_results
python -m unittest tests.test_mode_islands
out=$(mktemp -d)
for root in .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{splicing_connectors,pushpins} ~/Downloads/juice_bottle
do
  python -m normal_parts.mode_islands_check "$root" "$out"
done
python -m normal_parts.mode_islands_results "$out"
```
