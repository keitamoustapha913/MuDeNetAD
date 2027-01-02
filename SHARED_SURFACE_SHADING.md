# Distinguishing a gouge from a natural crease

The earlier inspector left breakfast box 059 blank. A small cut on a piece of fruit had a bright side and a dark side. A network trained on changes in shading could find it. The same network also highlighted natural creases and shadows on healthy fruit.

## What the inspector learns

The [inventory model](SHARED_PORTIONS.md) finds groups of separate items that occur in consistent quantities. Only breakfast boxes qualified in these runs. The procedure takes the first 96 healthy training images and discovers 288 items in two groups. It uses no fruit names or manually supplied locations.

We make a rough, elongated patch on a healthy item. One side gets brighter and the other darker. We also vary the patch's direction, size, texture, color and edge softness. The generated area tells the network which pixels to predict. Earlier exploratory runs also tried dark depressions and mixtures of the two edits. Benchmark misses guided the choice of training recipe.

The network receives color and the difference from nearby averages at two scales. It trains for 500 batches of ten edits. At inspection time it looks at each item in four orientations. The inspector turns the four score maps back to their original orientation and averages them.

For a connected warning in the interior, we measure two quantities.

* **Shading strength** is the mean neural score inside the warning.
* **Fine detail** is the mean color difference from a slightly blurred copy of the image, measured inside the warning and a narrow rim around it.

Multiplying these two quantities favors strong warnings that also contain fine surface detail. A broad, smooth crease can score highly on shading alone. The maximum healthy product of the two scores sets a separate limit for each discovered item group.

The initial limits use the 96 training photos and 62 healthy validation photos. A second calibration checks the remaining 255 healthy training photos, which supplied 763 more item crops per run. It raises a limit only when a healthy crop exceeds it. This happened for one group in the second run. The added photos are calibration data and cannot serve as an independent test.

## Real breakfast boxes

The following pairs give seeds 42 and 7 on the same test split. Every variant leaves earlier nonempty warnings untouched. The texture control uses the neural network to propose regions but only fine detail to accept them.

| Method | Physical hits out of 90 | Healthy alarms out of 102 | Structural Dice | Mean structural Dice per photo |
|---|---:|---:|---:|---:|
| Previous | 81 / 79 | 1 / 1 | 89.076 / 88.951% | 69.488 / 66.593% |
| Shading strength | 82 / 80 | 5 / 3 | 89.065 / 88.896% | 70.305 / 67.367% |
| Fine detail | 81 / 79 | 1 / 3 | 89.076 / 88.945% | 69.488 / 66.593% |
| Combined | 82 / 80 | 1 / 3 | 89.093 / 88.948% | 70.305 / 67.367% |
| Combined with extra calibration | 82 / 80 | 1 / 1 | 89.093 / 88.966% | 70.305 / 67.367% |

Only box 059 changed with the calibrated method. The annotation covers 823 pixels. The two runs highlighted 649 and 601 pixels, of which 541 and 496 were correct. Dice on this photo rose from zero to **73.51% and 69.66%**. The mechanism still misses other cuts and cavities. It also cannot help if the component detector misses the item entirely.

## What the stricter check costs

We simulated one cut and one depression on each of 186 healthy validation crops. The validation images previously contributed to calibration. The [exercise results](shared_surface_shading_challenge.txt) measure performance on new edits of these images. A miss scores zero.

| Exercise | Shading hits | Calibrated hits | Shading mean Dice | Calibrated mean Dice |
|---|---:|---:|---:|---:|
| Cut | 140 / 159 | 98 / 105 | 53.559 / 57.172% | 37.301 / 37.933% |
| Depression | 125 / 157 | 115 / 118 | 51.458 / 59.169% | 46.515 / 44.792% |

The calibration sacrifices sensitivity to reduce false alarms. The rule for combining evidence, the synthetic shading model and the restriction to item interiors are engineered. Both runs recovered the same real defect. This provides limited evidence for a new product or a blind evaluation.

## Verification and reproduction

[Seed 42](shared_surface_shading_42.txt) and [seed 7](shared_surface_shading_7.txt) give the seed, product, comparison, pooled logical Dice, logical hits, pooled structural Dice, physical hits, combined Dice, healthy alarms and mean structural Dice where available. Exercise rows give the seed, product, edit type, check, crop count, hits and mean Dice.

The inventory eligibility test ran again on all five products. Only breakfast boxes produced eligible components. We retained the other four scores, used saved upstream masks for the 275 boxes and refitted the shading network. Both refits reproduced the pilot weights and exercise scores. We checked all 550 box masks against the previous stage and independently counted pixel overlap. The live check used all healthy training photos after the first 96 for calibration.

To regenerate upstream predictions as well, run from the project root.

```bash
set -eo pipefail
tmp=$(mktemp -d)
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_surface_shading_report "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors} 2>"$tmp/$seed.log" \
    | diff -u "shared_surface_shading_${seed}.txt" -
done
grep -hE '^[0-9]+ [^ ]+ (tear|pit) ' "$tmp/"{42,7}.log \
  | diff -u shared_surface_shading_challenge.txt -
```
