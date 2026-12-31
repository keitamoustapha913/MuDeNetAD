# Can nearby patches help verify a suspected defect?

The [fine outline study](LOCAL_OUTLINE.md) found two physical defects the main detector missed. It also flagged 28 healthy products. We trained a small network to check whether the color at the strongest suspected point fits its surroundings.

Each fit sees only healthy training photographs. It distinguishes intact patches from patches with a color shift or a region copied from another location. The network sees the center color, its difference from the usual color there, local variation across training images and color differences to 24 neighbors at three distances. The control receives zeros for those 24 differences. Both use the same synthetic examples, model size and training schedule. The same procedure runs separately on each product without product coordinates or names.

Each healthy validation image supplies its strongest candidate even if below the alarm threshold. We exclude that image from its own local reference maximum. We compare the neural score with either the 95th percentile or the maximum of these validation scores. Both independently initialized networks (42 and 7) must exceed their respective cutoffs.

## Proposal verification across all five products

Counts below measure accepted proposals before changing any baseline mask. Overlap means at least one correct pixel. Recoveries are a subset of overlaps where the seed 42 baseline had none.

| Inputs | Cutoff | Healthy alarms | Logical overlaps | Physical overlaps | Recoveries |
|---|---|---:|---:|---:|---:|
| Site only | 95th percentile | 2 | 25 | 25 | 0 |
| With neighbors | 95th percentile | 5 | 22 | 31 | 1 |
| Site only | Maximum | 0 | 23 | 16 | 0 |
| With neighbors | Maximum | 0 | 2 | 22 | 0 |

All five healthy alarms with neighbors at the lower cutoff were screw bags. The network recovered bottle 049 but failed to confirm connector 044 across both seeds. Seed 7 alone accepted both. This sensitivity and the low coverage limit standalone use.

## Optional review of existing alarms

After inspecting the bottle results we tried replacing a nonempty prediction only when the verified proposal covered more pixels. The [review](patch_context.py) uses the contextual networks and 95th percentile. This rule cannot introduce an alarm on an empty prediction, so it also cannot recover any of the 17 empty physical misses. It replaces the whole mask without checking spatial agreement.

Replaying the rule on all 1,568 [seed 42 baseline records](five_fresh_42.txt) changed three outlines.

| Physical defect | Base Dice | Reviewed Dice |
|---|---:|---:|
| Bottle 049 | 0.00% | 78.82% |
| Breakfast box 002 | 92.26% | 86.78% |
| Pushpins 040 | 92.73% | 86.05% |

Physical overlap rose from 414 to 415 of 432 images. Mean structural Dice increased from 74.92% to 75.08% and pooled structural Dice from 88.58% to 88.61%. All 575 healthy predictions stayed clear by construction. Logical results were unchanged. All 15 pooled targets still passed, with pushpin structural Dice at 85.11%.

This is a retrospective count replay using the [fine predictions](local_outline_results.txt) and [fresh neural scores](patch_context_results.txt). It checks every recomputed proposal area against the recorded area. Equal areas cannot establish identical masks. The evidence supports testing local context further. A larger area alone proved unreliable for choosing between two outlines. The main inspector is unchanged.

## Reproduction

Pass the five product directories in [inventory setup](LIVE_INVENTORY.md) as positional arguments. The audit reports individual fits and both-seed agreement. Suffix 0 means site only and 1 includes neighbors.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m patch_context_check "$@" > /tmp/patch-context-rerun.txt
python -B -m patch_context_audit five_fresh_42.txt local_outline_results.txt /tmp/patch-context-rerun.txt
python -B -m unittest tests.test_patch_context tests.test_local_outline tests.test_profile_vote
```
