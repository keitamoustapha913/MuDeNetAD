# Does one-to-one matching help detect a wrong inventory?

Imagine a bag with two nuts and two washers. A bag with three nuts and one
washer contains only familiar parts. If every observed nut can match the
same normal nut, the inspection may miss the substitution. Requiring a
separate match for each part exposes the discrepancy.

We tested this idea on image patches. A patch can contain part of an object,
several objects or background. This experiment does not assume that the
network has identified a nut or counted individual washers.

## From a photo to a matching cost

Each photo supplies the same 16 by 16 color and texture grid used in the
[relationship experiment](LINK_GRAPH.md). We estimate a color and texture
transformation from normal training photos to reduce correlations. Twelve
fixed random projections of the patches are sorted and subsampled to
describe the photo independently of patch order. We select the closest
normal training photo by this description. All matching rules use that same
reference.

We compare three rules. Fixed matches keep the same coordinates. Reusable
matches let each observed patch take the closest normal patch. One-to-one
matching minimizes the sum of costs while using each normal patch once.
The latter two methods can move freely or pay an additional cost for moving
farther. We measure the mean cost across the photo and separately map costs
back to the observed or reference locations.

## Logical detection and localization

The table uses free movement and the observed locations. AUROC measures how
often the average cost ranks a photo with a logical problem above a normal
photo. A point hit means that the center of the most suspicious cell falls
inside the marked problem after normalization on good validation photos.

| Product | Reuse AUROC | One-to-one AUROC | Reuse hits | One-to-one hits |
|---|---:|---:|---:|---:|
| Breakfast box | 57.22% | 85.74% | 24 | 25 |
| Juice bottle | 70.31% | 90.04% | 64 | 50 |
| Pushpins | 48.49% | 61.04% | 11 | 10 |
| Screw bag | 55.03% | 66.12% | 40 | 31 |
| Splicing connectors | 56.14% | 81.30% | 48 | 38 |
| Mean AUROC and total hits | 57.44% | 76.85% | 187 | 154 |

The stricter assignment improved detection in every category. The cost of
resolving a conflict can fall on a different patch than the one that caused
it. This helps explain why a stronger whole-photo signal can be difficult
to localize. The reverse reusable comparison, starting from expected
patches, already reached 70.17% mean AUROC. The fixed comparison reached
61.68%.

## Can a neural network localize the replacement?

Each product contributes 96 normal training photos for artificial edits.
We copy a rectangle of two to six cells on each side to a disjoint location
in the same photo. Only the destination is marked. Every individual cell
comes from the original photo. Another 64 good training photos provide a
baseline for each cost map. The remaining training photos form the reference
library. Training uses no real defect masks. The neural network sees neither
the product name nor the underlying photo.

We trained three convolutional networks using the same artificial edits.
The first receives fixed costs. The second also receives reusable costs in
both directions with and without a movement penalty. The third receives
all five maps plus the corresponding four one-to-one maps. A transfer test
excludes the evaluated product from training this third network. It still
uses that product's normal photos for matching and calibration.

| Network inputs | Point hits | Proposal Dice | Calibrated Dice | False alarms |
|---|---:|---:|---:|---:|
| Fixed | 217 / 219 | 21.80% / 23.52% | 2.30% / 4.10% | 11 / 9 |
| Fixed and reusable | 200 / 198 | 19.83% / 18.79% | 2.47% / 3.16% | 1 / 12 |
| All nine | 196 / 194 | 16.96% / 15.57% | 4.02% / 3.62% | 5 / 10 |
| All nine, other four products | 198 | 17.15% | 3.81% | 7 |

Pairs show seeds 42 and 7. Transfer uses seed 42. A proposal covers pixels
above half the maximum response on that image. The calibrated mask uses a
single cutoff equal to the highest response on normal validation images
of that product. We average per-photo logical Dice within each product and
then average across products. False alarms count normal test photos out of
575. Point hits count logical test photos out of 561.

The shared network drew its strongest proposals using only fixed costs.
For example, the fixed model's strongest point landed in 90 marked bottles
in both runs. With all nine maps this fell to 48 and 41. On screw bags the
same change raised hits from 32 and 33 to 39 and 37. These opposite effects
make a shared model challenging.

## Separating the alarm from the outline

For this comparison we keep the neural proposal whenever a photo's mean
matching cost exceeds every normal validation photo's mean cost. Otherwise
the mask is empty. The network still supplies the location. The matcher
uses the reduced reference set from neural training, so its AUROC can
differ from the original full-library comparison. The rule was proposed
after seeing the first experiment's results. It requires a blind test
before any claim about unseen products.

| Alarm for fixed-input network | Image AUROC | Mean logical Dice, 42 / 7 | False alarms |
|---|---:|---:|---:|
| Fixed matching cost | 62.10% | 5.29% / 5.85% | 11 |
| Reusable matching cost | 57.48% | 3.18% / 3.92% | 38 |
| One-to-one matching cost | 76.18% | 11.91% / 13.35% | 58 |

One-to-one matching improved mean logical Dice in both runs. It also
flagged 54 of 138 good pushpin photos, accounting for 54 of 58 false
alarms. The screw-bag mean logical Dice was only 0.08% at seed 42. A
higher image ranking alone did little to identify the relevant parts.
We retained the existing five-product inspector. The next comparison
should check whether good validation and test images have similar matching
costs under changes in brightness or tray placement before trusting a
single threshold for pushpins.

## Reproduce

Run each command with the five product directories as shell arguments.
The first two commands regenerate aggregate results. The third reads them.

```bash
python -m normal_parts.bag_flow_check "$@"
python -m normal_parts.bag_decoder_check "$@"
python -m normal_parts.bag_flow_results
```

The two neural evaluations reproduced the same aggregate results for all
seven original network configurations. Suffixes in the report identify
the later image-level alarm. Point hits measure the proposed location
before that alarm. The archived summaries also include structural and
combined scores. Recomputing individual masks requires the original images.
