# Choosing between two locations for a defect

On damaged bag 037, three fresh fits drew a long outline across packaging
and nearby parts. Two others marked the actual damaged end. The final vote
highlighted 3,124 pixels with no overlap. We inspected all twelve masks
and found other photos with two disjoint pairs of predictions.

Our first experiment trained a network on entire bright components and
random translations. It favored intact, bright parts and gave low scores
to both choices on 037. We discarded it. We instead ask whether a long
outline follows continuous material.

## Learning and decision

We extract bright regions from good training photos and split their log
aspect ratios with Otsu's method. The split was 2.746 on screw bags.
For long regions, we measure center contrast, brightness variation and
fine detail along the long axis. The network distinguishes the original
axis from copies shifted sideways by one component width. On 81 validation
regions, starts 42 and 1042 identified 75 and 73 original axes and rejected
158 and 157 of the 162 shifted axes. The regions are automatic estimates.

The experimental inspector reviews a mobile warning only if it still
equals the original six-model vote. Two long predictions must agree with
each other and the warning, and the network must consider both misplaced.
Two other models must agree on a smaller compact region disjoint from
those predictions and the warning. Agreement means intersection over union
above one half. At least one alternative must also agree with its own
prediction after shifting the image one pixel right and one up. We take
the union of the most closely agreeing eligible pair. These decision
rules are engineered and the experiment was informed by benchmark errors.
The implementation recomputes the six masks and can require shifted views.

## What changed

Both starts recovered 965 of 1,376 marked pixels on 037 in the fresh group,
with 1,435 predicted pixels. The first group retained its previous result.
Across the 924 overlapping six-fit combinations, 100 changed on 037 and
24 on 026. One combination changed on both. All 123 improved structural
Dice. No logical or good image changed. Training the placement classifier
twice gave the same decisions. The two sets of earlier corrections differ.

| Correction start | Median structural Dice before | After | Groups above 85% before | After |
|---|---:|---:|---:|---:|
| 42 | 84.12% | 84.38% | 187 | 218 |
| 1042 | 84.22% | 84.52% | 198 | 228 |

Removing the neural score also recovered the main miss and improved
structural Dice in 151 combinations, including changes to 020. It changed
logical predictions on 094 and 110 without gaining a single correct pixel
and increased the total predicted area across those repeated comparisons.
We prioritized preserving logical results. The main gain cannot be
attributed to the neural network alone.

Without the shift check, 84 groups lost correct logical pixels on 097.
Requiring both alternatives to remain stable gave only 73 structural
improvements. Requiring at least one retained the logical predictions
and recovered more physical damage. These comparisons share models and
photos, so the results do not establish independent generalization.

## Reproduction

Run `python -m normal_parts.placement_results 42` and repeat with 1042.
To refit in a checkout without the corresponding archive, append the
screw-bag root and the three packed mask folders from runs 915, 916
and 917. The evaluator checks the joint pixel counts of candidate photos
and compares the two main group decisions against direct mask operations.
It reuses the saved one-pixel comparisons and earlier model outputs.
The synthetic replay test compares all 924 subsets with direct voting.
Run `python -m unittest tests.test_placed_mask`. The integrated model
is `normal_parts.placed_mask.PlacementInspector`.
