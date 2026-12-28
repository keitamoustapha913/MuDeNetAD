# Can the detector recognize a damaged part before reporting it missing?

In the [mobile inventory experiment](SITE_CORRESPOND.md), a weak circular edge could cause a warning covering most of a bag. Eight damaged bags had only three strong centers despite evidence of a fourth part. Simply lowering the threshold also admitted printed marks and screw shafts in incomplete sets.

## Training and prediction

For a learned inventory of K parts, use the K strongest centers in each healthy training photo as provisional positives and the next three as lookalikes. Two small networks predict both presence and the identity features learned by the inventory network. One sees intact examples. The other also sees parts partly covered by a lookalike. The two fits use the same sampling sequence, including the same draws for covering examples.

Only when the original inventory check marks its whole support do we search again. Rank the strongest 8K candidate locations by the lower of the two predicted presence scores. Require all K selected logits to exceed one. Average the two identity predictions and match them one-to-one to healthy sets. The largest matching cost on healthy validation images gives the acceptance limit. Each single-network control gets its own limit.

If the set passes, restore the grid prediction. The local variant also marks a disk at each selected center whose original edge strength was below or equal to the discovery cutoff. This keeps a warning near a suspected broken part. In a retrospective check of the eight photos, these disks overlapped the defect in six. A weak edge alone gives little evidence about the exact boundary of the damage.

## Reproduction

Run from the repository root with the five unpacked product directories in the order below.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m normal_parts.site_correspond_gate_check \
  "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --review
```

The runner learns the inventory gate for every category and scores every test image. Only bags passed the gate. The search width, presence margin and decision to investigate partial parts were informed by development images. No real defect labels enter fitting or prediction. This remains a retrospective experiment separate from the hybrid detector.

## What changed across 1,568 photos?

Each pair shows seeds 42 and 7. Pooled Dice includes healthy false positives. A complete miss means zero intersection with the marked defect.

| Review | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Logical misses | Structural misses |
|---|---:|---:|---:|---:|---:|
| Original matching | 51.82 / 52.13 | 25.70 / 24.29 | 48.67 / 48.66 | 323 / 324 | 332 / 334 |
| Intact views | 52.36 / 52.50 | 32.49 / 29.54 | 50.26 / 49.97 | 323 / 324 | 340 / 341 |
| Partial views | 51.48 / 49.32 | 33.33 / 31.92 | 49.62 / 47.56 | 325 / 330 | 341 / 344 |
| Joint review | 52.36 / 52.04 | 32.49 / 29.54 | 50.26 / 49.56 | 323 / 325 | 340 / 341 |
| Joint with local disks | 52.36 / 52.04 | 32.46 / 29.50 | 50.25 / 49.55 | 323 / 325 | 334 / 336 |
| Local disks for short counts only | 52.17 / 52.50 | 31.66 / 29.50 | 50.09 / 49.96 | 323 / 324 | 334 / 336 |

The partial-view network alone removed genuine logical warnings. Even joint review lost one in seed 7 when the original count was already correct. Restricting the change to short counts preserved logical miss counts and the original 32 and 30 healthy alarms. Average structural Dice per damaged bag rose from 2.08% and 2.81% to 3.51% and 3.65%. Much of the pooled improvement came from shrinking oversized warnings. The two additional complete misses were stains on screw heads away from the recovered parts.

## Can independent color evidence recover these stains?

Add `--color` to the command above. For each category, sample 1,024 pixels per healthy training photo after local smoothing. Train a small neural network to distinguish observed colors from randomly perturbed copies. Evaluate it once on a six-bit grid per channel. This lets the detector look up scores at full resolution. Average over a five-pixel square and flag scores above the highest healthy validation response. Combine the resulting pixels with either the original grid or the short-count correction.

On bag 043 the color mask alone recovered 485 and 458 of 554 marked pixels. On bag 048 it recovered 294 and 396 of 1,153. The second stain is only partly covered. Both photos motivated this check.

| Method | Logical Dice (%) | Structural Dice (%) | Combined Dice (%) | Logical misses | Structural misses | Healthy alarms |
|---|---:|---:|---:|---:|---:|---:|
| Grid plus color | 33.80 / 33.02 | 36.13 / 33.94 | 34.33 / 33.35 | 367 / 369 | 302 / 300 | 59 / 49 |
| Short counts plus color | 52.17 / 52.50 | 32.26 / 30.21 | 50.16 / 50.04 | 316 / 320 | 294 / 292 | 62 / 51 |

Adding color to the short-count approach recovered overlap on 40 and 44 additional damaged photos. Mean Dice per damaged photo rose from 9.26% and 9.07% to 13.74% and 14.17%. On bags, 57 and 52 of 82 damaged images still had no overlap. False alarms across all categories increased by 30 and 21. Pushpins alone accounted for 34 and 27 total healthy alarms after adding color. A useful next test is to learn whether the unusual colors form a coherent region or occur only in isolated pixels.

The run with color reproduced all 114 printed control metric rows from the run without color. These are aggregate comparisons on the same images. No variant meets the five-product targets.
