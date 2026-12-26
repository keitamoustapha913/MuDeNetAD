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
