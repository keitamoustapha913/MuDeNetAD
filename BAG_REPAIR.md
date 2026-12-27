# Which replacement would repair a mismatched inventory?

The [matching experiment](BAG_FLOW.md) exposed a problem. Requiring every
patch to have its own match made inventory errors easier to detect, yet
the largest individual cost often pointed to the wrong patch. A change to
one component can affect several assignments.

Consider four normal measurements 0, 1, 2 and 3. Replace 0 with 4. With
squared differences, a minimum-cost assignment can move every match by
one step. Each patch now costs one. Replacing the first measurement with
its original value removes all four units of cost. Replacing any other
measurement with its original value changes nothing.

## Computing the effect of a replacement

For each patch we ask what would happen if its measurements were replaced
by those at the same position in the selected normal photo. We hold the
reference photo fixed and allow all matches to change. The score is the
original minimum total cost minus the new minimum. A positive value means
the replacement improved the match.

[The implementation](normal_parts/bag_repair.py) starts with one optimal
assignment. The cost of letting patch j take patch k's assigned partner
is the difference between that new cost and j's original cost. If the
changed patch takes another patch's partner, a chain of reassignments
must return to the changed patch. The least expensive chain is a shortest
path. Other cycles cannot reduce cost because the original assignment
was optimal. Computing all shortest paths once gives the result for all
256 replacements. Explicit zero-cost links preserve ties. The solver
handles roundoff around equal-cost cycles by reweighting the links.

[Tests](tests/test_bag_repair.py) compare the gains with solving the
assignment again after every individual edit, including repeated parts,
tied costs and a full 256-patch example.

## What happens when the original photo is available?

We took each normal validation photo and copied one grid cell to a
different position. In a second trial we also permuted 26 unrelated
cells without changing their inventory. The target stayed the same.
We compared the result with the original photo and with the most similar
other validation photo as measured by the sorted patch projections. Both
use the same transformation fitted to the validation collection. This
is a controlled diagnostic. The original photo would rarely be available
in an inspection.

| Reference and movement | Fixed difference | Assigned cost | Replacement gain |
|---|---:|---:|---:|
| Original, stationary | 305 | 28 | 305 |
| Original, 26 cells moved | 19 | 28 | 305 |
| Other normal, stationary | 13 | 2 | 7 |
| Other normal, 26 cells moved | 1 | 3 | 7 |

Entries count trials where the edited location had the highest score out
of 305 trials. Ties share one point and a zero map scores zero. The choice
of reference dominates this controlled result. A different normal photo
introduces many genuine appearance differences unrelated to the edit.

## Real logical defects across five products

We held the [centered inventory alarm](BAG_SHIFT.md) and normal sample
splits fixed. Each neural network learned the locations of synthetic
rectangular replacements in good training grids. The same trained network
then produced proposals on all five products. We compared the original
fixed-position input with the positive replacement gain as the only input.
Both were normalized against 64 good training photos at each location.
The network never sees the original undamaged version of a test photo.

| Product | Fixed Dice, 42 / 7 | Gain Dice, 42 / 7 |
|---|---:|---:|
| Breakfast box | 33.09% / 34.22% | 34.45% / 40.99% |
| Juice bottle | 14.64% / 19.10% | 20.81% / 25.03% |
| Pushpins | 3.03% / 3.63% | 5.49% / 6.59% |
| Screw bag | 0.27% / 0.31% | 0.30% / 0.40% |
| Splicing connectors | 9.49% / 10.17% | 11.79% / 14.21% |
| Mean | 12.10% / 13.49% | 14.57% / 17.44% |

These are mean logical Dice scores over defective photos within each
product. The last row gives equal weight to all five products. The alarm
keeps the outline above half the network's peak if the whole-photo cost
exceeds every validation cost. Otherwise the mask is empty. The network
using gain placed its peak inside 242 and 251 of 561 logical defects
before the alarm, up from 217 and 219. All methods flagged the same 25
of 575 healthy products.

Using positive gain directly without a neural decoder reached 15.73%
mean logical Dice. The neural version beat that control in only one run.
Combining fixed differences with positive gain gave 15.87% and 16.24%.
The four-channel network using both costs and both signs of gain gave
15.23% and 14.30%. Excluding each evaluated product from four-channel
network training gave 15.23% at seed 42. The target still supplied normal
training photos for matching and validation photos for calibration.

These results support a more useful localization signal in the experimental
matcher. They do not establish reliable part discovery or a replacement for
the main five-product inspector. Benchmark feedback informed this comparison.

## Reproduce

Pass the five product directories as shell arguments. The first two commands
write summaries and the third verifies that the fixed control matches the
earlier results. Regenerating individual outlines requires the input images.

```bash
python -m normal_parts.bag_repair_probe "$@"
python -m normal_parts.bag_repair_check "$@"
python -m normal_parts.bag_repair_results
python -m unittest tests.test_bag_repair
```

## Building the reference from local evidence

For each cell, we selected the five other validation photos that looked
most similar in its surrounding eight cells, using fewer neighbors on the
boundary. We averaged the center measurements of those photos. Each
location could therefore use different references. The search excluded
the query cell and the query photo. An additional control used the mean
of all other photos.

| Reference and score | One substituted cell | Plus 26 unrelated cells moved |
|---|---:|---:|
| Mean, fixed difference | 11 | 6 |
| Local, fixed difference | 49 | 8 |
| Mean, replacement gain | 4 | 4 |
| Local, replacement gain | 16 | 9 |
| Mean, scaled difference | 81 | 19 |
| Local, scaled difference | 108 | 17 |
| Mean, scaled gain | 51 | 21 |
| Local, scaled gain | 64 | 28 |

Scaling divides by the average normal score at the same location, leaving
out the query's score. These diagnostics share the normal validation bank
for preprocessing and estimating variation. They measure responses to
artificial edits. Run `python -m normal_parts.bag_mosaic` with the five
directories to regenerate the counts.

## Local references on real test photos

We also trained the shared decoder on fixed-position differences from
either the mean reference or the locally predicted reference. This uses
the normal training library. The test photo provides the neighboring
measurements used for retrieval. The alarm and training edits stay the
same as in the main comparison.

| Decoder input | Point hits, 42 / 7 | Mean logical Dice, 42 / 7 |
|---|---:|---:|
| Product mean | 182 / 194 | 13.09% / 14.26% |
| Local reference | 244 / 250 | 14.39% / 15.10% |
| Both | 247 / 250 | 14.09% / 15.07% |

Bottles accounted for 51 of the 62 additional point hits at seed 42 and
50 of 56 at seed 7. Breakfast boxes lost six and eight hits. Feeding both
maps to a decoder trained on the other four products achieved 241 point
hits and 14.84% mean logical Dice. The results favor local context for
bottles but do not support using this method across all products in the
main inspector.

Run `python -m normal_parts.bag_mosaic_check` with the same five roots
to regenerate the real-photo comparison. The results command above
reports both experiments.
