# Finding objects that cover a repeating background

The [wire inspection](SHARED_STRAND.md) missed four damaged connector photos. In two, the problem was away from the wires. A foreign object covered the mesh behind the connector. Imagine laying a coin on patterned paper. You can guess what the coin hides by looking at the pattern one repeat away.

## Learning the pattern

We measured how closely fine details matched after shifting each healthy image. Of the five collections, only connectors had strong repeats in two independent directions. The three strongest shifts in pixels were (1, −27), (27, −12) and (26, 15). The search uses shifts of 5 to 32 pixels and requires correlation above 0.5. We sampled every sixth image from the first 96 healthy training photos.

For each pixel we used the median brightness one repeat away in each direction as a prediction. A small convolutional network saw the brightness, prediction, absolute error and color range, along with typical error and color range at that location. We trained it on four crops per healthy photo, one untouched and three with artificial textured rectangles or ellipses. We knew which pixels we had covered.

Two safeguards helped. We ignored positions that triggered a warning on any unedited training image. We also ignored entire regions reaching within 22 half-resolution pixels of the edge, where the network could see wrapped pixels. A region had to exceed the largest remaining healthy region across training and 60 validation photos, including edges during calibration. Those limits were 291 and 276 half-resolution pixels. The check runs only when earlier checks returned an empty mask.

## What changed

Pairs show seeds 42 and 7. A hit requires at least one correct pixel. Healthy alarms count photos out of 119.

| Check | Structural hits out of 85 | Healthy alarms | Pooled structural Dice | Mean Dice per damaged photo |
|---|---:|---:|---:|---:|
| Previous inspector | 81 / 81 | 0 / 0 | 87.407 / 87.537% | 71.310 / 71.138% |
| Allow familiar locations, calibrate size again | 82 / 81 | 8 / 0 | 83.175 / 87.537% | 72.376 / 71.138% |
| Allow edge regions | 83 / 83 | 2 / 3 | 87.604 / 87.399% | 73.268 / 73.169% |
| Both safeguards, no repeat features | 83 / 83 | 7 / 1 | 87.166 / 88.191% | 73.012 / 72.945% |
| Both safeguards and repeat features | 83 / 83 | 0 / 0 | 88.341 / 88.528% | 73.268 / 73.169% |

The control network saw brightness, color range and average color range with the same eligibility and border rules. It also found both objects. The repeat features improved the outlines and reduced false alarms.

Only structural photos 047 and 048 changed in either run. Their Dice scores were 75.81 / 80.08% and 90.59 / 92.52%. Both runs still missed housing damage in 019 and 021. An object near the edge or over a frequently flagged position can escape this check. Earlier warnings can also hide a second defect. We used benchmark failures to choose this experiment and designed the search criteria by hand. A blind test on other backgrounds remains necessary.

## Verification

We refitted both variants from healthy photos, reused saved wire-stage predictions for all 312 connector photos and checked the earlier scores. The other four collections retained their archived results after checking eligibility. A separate recount using SciPy connected components on independently saved network outputs reproduced all connector rows. We compared the final masks against the earlier masks on all 312 photos per seed.

To repeat with earlier predictions recomputed, run from the repository root with the five datasets extracted.

```bash
set -eo pipefail
for seed in 42 7; do
  for mode in full plain; do
    flags=()
    prefix=shared_lattice_
    if [[ $mode == plain ]]; then
      flags=(--plain)
      prefix=shared_lattice_plain_
    fi
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
      -m normal_parts.shared_lattice_report "${flags[@]}" "$seed" ~/Downloads/juice_bottle \
      .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors} \
      | diff -u "${prefix}${seed}.txt" -
  done
done
```

See the [report format](SHARED_CONTACT_PATH.md), full runs [42](shared_lattice_42.txt) and [7](shared_lattice_7.txt), and controls [42](shared_lattice_plain_42.txt) and [7](shared_lattice_plain_7.txt).
