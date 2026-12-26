# When does a warning extend onto the packaging?

After outline completion, photo 067 had the largest average count of
incorrect pixels across the 924 groups. Both main votes found most of
the dark screw but extended onto a smooth strip above it.

We extracted bright regions from normal training photos, varied their
contrast, and simulated correct, expanded and shrunken outlines. A small
neural network estimates how much of a smooth region crossing the outline
lies outside the original component. Training uses no defective photos.
These synthetic boundaries are approximate.

The first version removed many genuine defects. On the first six-fit
group, 13,084 of 19,022 removed structural pixels were correct predictions.
Adding shrunken examples and measuring edges on both sides still removed
10,761 correct pixels out of 15,390 in an exploratory replay before
outline completion. Exposed background can itself be the defect in
torn packaging.

We therefore test the correction only for warnings showing strong repeated
texture. The threshold is the 90th percentile of normalized spectral
peak strength over 1,633 automatically extracted normal regions. Inspecting
test errors informed the choice of statistic and percentile. This is a
retrospective experiment with engineered gates.

Direct replay with unrestricted removal above this texture threshold
changed only photo 067 in the two main groups. It removed 1,771 and
2,333 false pixels but also erased 655 and 560 genuine pixels respectively.
Both training starts agreed. Smaller smooth areas included the screw head.
The revised experiment keeps only the largest connected removal and
protects a two-pixel strip on the side touching retained material, matching
the radius of the initial smoothing kernel.

Run the experimental inspector through
`normal_parts.spill.SpillInspector.learn(train, val, seed)`. The other
routes reuse the preceding inspector unchanged. To regenerate the
comparison from saved upstream masks, supply an unused output path.

```sh
python -m normal_parts.spill_results OUTPUT.json.xz SEED SCREW_BAG_ROOT RUN915/screw_bag RUN916/screw_bag RUN917/screw_bag RUN923
python -m unittest tests.test_spill tests.test_consensus_band tests.test_branch_vote
```

## Test across overlapping groups

Use `--unprotected` for the ablation that removes all accepted smooth pixels.
We trained each variant at 42 and 1042 using the same good photographs.
The input to each correction is the [completed vote](AGREEMENT.md#completing-an-existing-warning-after-voting).
All 924 groups reuse the same twelve underlying fits and 341 test images.
They measure sensitivity to the selection of fits. They are dependent
observations and give no independent evidence of generalization.

The unprotected variant improved pooled structural Dice for every group
at both starts, with 68 groups above target. Warnings changed on 067 in
all groups, on 062 in 90 and on 076 in 54. An increase in the pooled
score can hide a worse boundary on an individual example.

| Structural Dice | Before | Unprotected | Protected |
|---|---:|---:|---:|
| First group | 85.25% | 85.50% | 85.65% |
| Fresh group | 81.26% | 81.66% | 81.79% |
| Median over 924 groups | 82.84% | 83.18% | 83.31% |
| Groups above 85% | 36 | 68 | 90 |

With the margin, all 924 groups improved at both training starts. The
same three photos changed. Repeated direct pixel evaluation of the two
main groups changed only 067, retaining all 4,749 and 4,546 correct pixels
while reducing the predicted areas from 6,795 to 5,383 and from 7,247 to
5,248. The two starts produced the same main scores but different changes
in some other combinations. In aggregate over the overlapping groups,
the protected rule still erased 18 correct pixels on 067 and 112 on 076
at each start. On 076 only 38 false pixels were removed. The gain relies
heavily on one photo. Logical warnings and good photos were unchanged.

For each start use either saved report with the following command.
The stored records include earlier outline completions, indexed in
lexicographic order over six-element subsets of the twelve fits.

```sh
python -m normal_parts.spill_results normal_parts_spill_42.json.xz
python -m normal_parts.spill_results normal_parts_spill_unprotected_42.json.xz
```
