# Learning how far a defect extends

The [patch context experiment](PATCH_CONTEXT.md) replaced three existing outlines with larger ones. One improved and two regressed. We tested whether a neural network could estimate the damaged area using synthetic examples.

## Training and evaluation

For each product we make 400 attempts to alter a normal training photograph, blending either a shifted patch or a new color inside a random ellipse. The ellipse before blurring serves as the target. We keep examples where the strongest normalized local signal falls inside that ellipse. We disable the usual alarm cutoff for these training examples. This makes the experiment conditional on finding the right area.

The network learns from 512 randomly sampled pixels per retained example. Inputs describe color relative to the interior and surroundings, signed distance to the proposed boundary, local appearance deviations and neighborhood measurements at three scales. The output is a binary mask within the proposal's bounding rectangle plus a 12-pixel margin. Both fits use identical code with different random seeds. No product coordinates enter the method.

We repeated the simulation on 100 normal validation photographs sampled with replacement from each collection. These photographs also calibrate the local detector. Mean Dice below counts only the simulations that passed the peak check. This tests delineation after finding the right neighborhood. It cannot establish sensitivity to real defects.

| Product | Retained simulations | Original proposal | Neural 42 | Neural 7 |
|---|---:|---:|---:|---:|
| Juice bottle | 69 | 76.19% | 86.35% | 86.54% |
| Breakfast box | 80 | 74.27% | 80.13% | 81.42% |
| Screw bag | 67 | 78.42% | 87.94% | 87.83% |
| Pushpins | 56 | 71.56% | 78.21% | 78.40% |
| Splicing connectors | 51 | 73.68% | 78.34% | 77.32% |

## What happened on real products?

The earlier patch check verifies candidates at the 95th percentile with two contextual fits. We ran both extent networks on all such candidates. The optional [review](extent_review.py) only considers replacing an existing nonempty baseline mask with a larger verified proposal. Both learned area estimates must be closer on a log scale to the proposal than to the original area. Each must also differ from the proposal by at most the original disagreement in pixels. When both agree, the review returns the seed 42 neural outline. We tested the seed 7 output separately with the same decision.

| Physical defect | Base area | Proposal area | Neural areas 42 / 7 | Decision |
|---|---:|---:|---:|---|
| Bottle 049 | 561 | 1,040 | 1,152 / 1,072 | Replace |
| Box 002 | 1,083 | 1,233 | 2,481 / 2,486 | Keep base because estimates exceed the disagreement |
| Pushpins 040 | 237 | 316 | 209 / 240 | Keep base because estimates favor the original size |

The base bottle prediction missed all 1,533 damaged pixels. All 1,152 pixels of the new outline were inside the annotation, giving 85.81% Dice. The other fit covered 1,072 pixels with no misplaced pixels. We added the disagreement limit after observing overgrowth on box 002. This makes the comparison retrospective. For the bottle we also reproduced the 1,152 correct pixels with the review function using a placeholder with the recorded base area. That function only uses the original mask's area to decide whether to replace it.

## Five-product replay

| Policy | Changed images | Logical overlap | Pooled structural Dice | Mean structural Dice | Targets passed |
|---|---:|---:|---:|---:|---:|
| Base | 0 | 561/561 | 88.58% | 74.92% | 15/15 |
| Allow smaller proposals when both area estimates favor them too | 51 | 553/561 | 88.75% | 74.09% | 14/15 |
| Use every larger verified proposal | 3 | 561/561 | 88.61% | 75.08% | 15/15 |
| Use neural 42 directly for those three | 3 | 561/561 | 88.59% | 75.00% | 15/15 |
| Require both estimates to favor enlargement, use neural 42 | 2 | 561/561 | 88.59% | 75.05% | 15/15 |
| Also limit disagreement, use neural 42 | 1 | 561/561 | 88.62% | 75.12% | 15/15 |
| Also limit disagreement, use neural 7 | 1 | 561/561 | 88.61% | 75.11% | 15/15 |

The optional review increases physical overlap from 414 to 415 of 432. It preserves empty predictions by design, including all 575 healthy photos and the 17 remaining physical misses. The default inspector is unchanged. The next limitation is finding credible proposals on those empty predictions. This study replays counts from the seed 42 baseline. It does not rerun the entire baseline or establish generalization.

## Reproduction

Pass the five roots described in [inventory setup](LIVE_INVENTORY.md). The [measurements](extent_results.txt) include conditional synthetic averages and real prediction counts for each verified candidate. The audit checks candidate coverage, areas and count consistency and replays all selection policies.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m extent_check "$@" > /tmp/extent-rerun.txt
python -B -m extent_audit five_fresh_42.txt local_outline_results.txt patch_context_results.txt /tmp/extent-rerun.txt
python -B -m unittest tests.test_extent_review tests.test_patch_context tests.test_local_outline tests.test_profile_vote
```
