# Which healthy pixels should explain a fragment?

The [earlier outline selector](SHARED_FRAGMENT_EXTENT.md) compared a warning to the average of three healthy photos at the same location. That worked poorly where a boundary moved. On bottle 024 the detector followed the liquid surface beyond the floating object. Of 1,194 highlighted pixels, 574 were healthy.

If a boundary shifts slightly, a pixel that normally shows liquid can instead show air. Averaging the two creates a color that might never occur in a real photo. A large difference from that average can therefore be a poor reason to extend a defect outline.

## Letting the network choose a comparison

We use the same search for similar surroundings as before. On a half-resolution crop, compare the area outside a central disk to the corresponding area in 96 healthy training photos. Then make three estimates of how unusual each pixel looks.

| Comparison | What can explain the observed color? |
|---|---|
| Original | The mean of the three closest photos at the same location |
| Appearance | Any one of the five closest photos at the same location |
| Spatial | A pixel within one step horizontally or vertically, including diagonals, in the three-photo mean |

The color channels must come from the same pixel. The spatial search repeats edge pixels at the crop border. It cannot reach across to the opposite edge.

Each comparison suggests six possible extensions. Including the original warning gives the network 19 options. The network measures each candidate against all three comparisons using 36 inputs. These describe the region's shape, size and color differences inside and across the outline. It predicts Dice for each option and keeps the highest-scoring one.

For each target product we train the selector on 500 artificial fragments from each of the four other products. Source-only controls use the same edits and starting seeds and see the 12 inputs for just one comparison. No real defect labels are used for fitting. The search, candidate generation and input measurements are still engineered. The network learns which comparison and growth level to use. It can only extend an existing [color warning](SHARED_CHROMA_CONTEXT.md).

## Real results

Both runs chose the spatial comparison on 024. The new outline covered 605 of 691 damaged pixels and 225 healthy pixels. It removed 349 false positive pixels at the cost of 15 correct ones. Dice rose from **65.78% to 79.55%**. The first run kept the original comparison on 014, and the second had no warning to extend there.

| Juice bottle result, seeds 42 / 7 | Previous | Appearance | Spatial | Joint |
|---|---:|---:|---:|---:|
| Pooled structural Dice | 86.657 / 86.467% | 86.676 / 86.477% | 86.699 / 86.496% | 86.685 / 86.496% |
| Mean structural Dice | 76.337 / 75.013% | 76.426 / 75.066% | 76.534 / 75.159% | 76.484 / 75.159% |
| Combined Dice | 86.864 / 86.317% | 86.866 / 86.318% | 86.869 / 86.321% | 86.868 / 86.321% |

The spatial control did better on 014, reaching 77.84% versus 73.11% for the joint model. Only 024 changed compared with the previous inspector. The joint model improved pooled structural Dice in both runs and left detection counts and healthy alarms unchanged.

## How well did the choice transfer?

We kept the two earlier exercises and added two stricter versions. Each uses 305 healthy validation photos across five products. Tinted patches blend a different texture and color into a healthy photo. Shifted patches use irregular outlines and translated texture. The earlier exercises draw donor texture from the same reference set used in matching. In the separate-donor exercises, the next validation photo in sorted order supplies the texture, wrapping around at the end. Neither that donor nor the recipient is in the training reference bank. All methods use the same edit and the same partial hint.

| Exercise and seed | Previous | Appearance | Spatial | Joint |
|---|---:|---:|---:|---:|
| Tinted, 42 | 70.18% | 82.98% | 77.70% | 85.33% |
| Tinted, 7 | 68.68% | 83.74% | 75.47% | 84.53% |
| Shifted, 42 | 47.77% | 49.28% | 48.97% | 51.29% |
| Shifted, 7 | 46.67% | 49.52% | 46.91% | 50.75% |
| Separate tinted, 42 | 69.47% | 83.60% | 78.19% | 85.42% |
| Separate tinted, 7 | 68.12% | 84.18% | 75.64% | 84.67% |
| Separate shifted, 42 | 48.41% | 48.87% | 49.23% | 51.59% |
| Separate shifted, 7 | 45.33% | 47.86% | 46.25% | 49.47% |

Each number is mean Dice, weighted by photo count across products. The joint model beat the earlier selector in all 40 product, exercise and seed combinations. It had the highest average in each row, although individual controls sometimes did better on a particular product. We kept the joint model for this consistency and its ability to choose the reference from the image.

These exercises reuse validation photos and provide a correct starting hint. They measure how well the selector extends that hint. They cannot measure missed warnings or the full inspector's ability to generalize. The real benchmark guided development. Only two real fragments qualified across both runs, and a blind evaluation remains necessary.

## Verification and reproduction

[Seed 42](shared_fragment_match_42.txt) and [seed 7](shared_fragment_match_7.txt) give seed, product, comparison, pooled logical Dice, logical hits, pooled structural Dice, physical hits, combined Dice, healthy alarms and mean structural Dice for recomputed rows. The [simulation report](shared_fragment_match_challenge.txt) gives seed, product, exercise, photo count, the four Dice columns above and an upper bound obtained by picking the best available candidate with the known edit.

The real evaluation reused saved masks before and after the color check and verified the earlier selector's scores on four products. Pushpins had no added color warnings, so their real scores carried forward. The simulated evaluation included all five products. Separate training runs for the controls reproduced the original two exercises. A replay using the live inspector verified the selected bottle masks.

To regenerate upstream predictions as well, run from the project root.

```bash
set -eo pipefail
tmp=$(mktemp -d)
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_fragment_match_report "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors} 2>"$tmp/$seed.log" \
    | diff -u "shared_fragment_match_${seed}.txt" -
done
grep -hE '^[0-9]+ [^ ]+ (separate_)?(tinted|shifted) ' "$tmp/"{42,7}.log \
  | diff -u shared_fragment_match_challenge.txt -
```
