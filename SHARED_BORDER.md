# Learning how much of a product edge is missing

The [earlier footprint check](SHARED_RIMLOSS.md) looked for background where every healthy example showed the product. A shallow tear can sit entirely inside the band where the normal edge moves. The inspector then has no reason to flag it. On bag photos 012, 013 and 015 the previous system missed every marked pixel.

## Reconstructing the edge

We use the existing background estimate from healthy image corners. On each photo the largest foreground contour gives four profiles. Each measures how far the first product pixel lies from one side of the frame. The method needs a visible margin and a roughly rectangular outline. At least three quarters of training photos must show four usable profiles, a margin on every side and a contour filling over 90% of its bounding rectangle. Only screw bags qualified among the five collections.

For each profile we keep an intact example and simulate three cuts of different widths, depths and slopes. We sample a 200-position window from each example. The network sees how much each point dips below the average of its neighbors at five distances. A one-dimensional convolutional network learns to predict the amount removed at each position. The training targets come entirely from the simulation.

We compare the deepest predicted loss with the maximum seen on healthy training and validation photos. A second check measures the bend directly at several scales, using the rounded-up healthy maximum as its threshold. Both checks must flag the same side. The network selects the connected stretch around its strongest prediction. We interpolate between the median heights of the ten positions on either side of that stretch and allow three pixels for the transition.

If the previous inspector already raised a warning, the new patch must overlap it by at least one quarter of the patch area. This avoids adding unrelated edge predictions to an existing interior warning. It can also hide a second, separate defect.

## Results

Each pair lists seeds 42 and 7. A single correct pixel qualifies as a hit. The bend control interpolates between the two neighbors at the strongest scale. The neural control uses the learned extent without checking agreement.

| Method | Structural Dice | Mean per damaged photo | Damage hits out of 82 | Healthy alarms out of 122 |
|---|---:|---:|---:|---:|
| Previous | 76.479 / 76.036% | 54.737 / 53.771% | 58 / 58 | 1 / 1 |
| Bend alone | 77.966 / 77.540% | 57.566 / 56.600% | 61 / 61 | 1 / 1 |
| Neural extent alone | 78.281 / 78.188% | 57.851 / 56.994% | 61 / 61 | 3 / 2 |
| Agreement | 78.513 / 78.249% | 57.851 / 56.994% | 61 / 61 | 1 / 1 |

Logical Dice stayed at 92.195 / 91.337%. Combined Dice rose to 91.952 / 91.102%. Bend alone recovered the same three complete misses. The learned extent helped fill in partial outlines. Agreement removed the extra healthy alarms seen with the network alone.

The three newly recovered photos were 012, 013 and 015. On photo 009, the first run covered 4,294 of 5,008 damaged pixels, up from 2,983. The enlarged mask also included 790 pixels outside the annotation. On photo 001 the extension added only false positives. A small change in pooled Dice can conceal much larger differences on individual photos.

The simulated cuts, sampling scales, near-rectangular outline requirement, decision rules and final interpolation are engineered. Test errors informed development, so this is a retrospective comparison. The check cannot directly recover an interior puncture.

## Reproduction

The [report](normal_parts/shared_border_report.py) evaluates eligibility on healthy examples from all five collections. It refits the previous inspector for eligible products and checks its pooled metrics and counts against the [extra material study](SHARED_RESIDUE.md). All 341 bag photos are evaluated. The four ineligible products keep their archived results. Column four of active rows counts training profiles before augmentation.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_border_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_border_42.txt) · [Seed 7 report](shared_border_7.txt)
