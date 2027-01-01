# Which pixels can we safely remove from a warning?

The [simulated gain model](SPILL_GAIN.md) preserved an oversized warning on breakfast box 024. That warning covered 78,472 pixels. A valid logical warning on 068 covered 78,429 pixels. Counting pixels gave little insight into why the warnings were different.

## Checking the proposed edit

The [checker](spill_spatial_check.py) reconstructs the nonempty warnings from archived predictions and refitted inventory, boundary and conflict reviews. It verifies the original counts against the [direct evaluation](SURFACE_JOINT.md). For each group of four saved outline models there are nine voted proposals among 275 breakfast photos. Their sizes and agreement are checked against the earlier [appearance records](SPILL_IDENTITY.md).

We reuse two PatchContext networks trained on healthy photos and artificial local changes. Each network scores every location on a quarter-resolution grid. The [review](spill_spatial.py) compares the average score over a region against the same region in 62 healthy validation photos. A score above at least 95% of those examples is unusual. The comparison weights partially covered grid cells by their area.

- To shrink a warning, both networks must find the removed material familiar.
- To enlarge a warning, both must find the added material unusual.
- The masks must also share at least 75% of the smaller mask. This is a manually chosen overlap requirement. No absolute object size enters this decision.

The networks protected three broad logical warnings on 000 through 002. Both rated the material that would disappear as more unusual than in all 62 healthy examples. They failed on 068, where the material appeared ordinary. The smaller mask shared only 48% or 58% of its pixels with the original on 068, compared with 81% or 80% on 024. Checking overlap prevented that error and an excessive expansion on 056.

## Results

| Review | Breakfast logical Dice | Breakfast structural Dice | Five-product structural Dice |
|---|---:|---:|---:|
| Original | 92.81% | 89.51% | 88.70% |
| Context with any positive overlap | 92.06–92.09% | 90.87–90.95% | 89.53–89.57% |
| 75% overlap alone | 86.99–87.02% | 91.22–91.25% | 89.74–89.76% |
| Context and 75% overlap | 92.81% | 91.22–91.25% | 89.74–89.76% |

The combined check changed only structural cases 010, 016 and 024 in both groups. Mean structural Dice per damaged breakfast photo rose from 69.26% to 70.15–70.37%. Five-product combined Dice reached 93.62% in both groups. All 15 pooled targets still passed. No previously empty warning changed.

The same three cases changed at 60%, 70%, 75% and 80% overlap. At 50% the second group lost the logical warning on 068 in part. At 90% both groups lost the useful shrink on 024. This sweep followed inspection of benchmark failures. The two groups share the same test photos and context models. This is a retrospective replay, with the other four products held fixed. The previous circle method remains stronger on pooled structural Dice.

## Reproduction

Use the vision environment and the same archived masks as the direct evaluation. The report lists outline group, minimum containment, context enabled, changed photos, breakfast and five-product metrics, then pooled targets passed. Each metric list gives pooled logical, structural and combined Dice and mean structural Dice per damaged photo.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -B -m spill_spatial_check "${roots[@]}" | cmp - spill_spatial_context.txt
python -B -m spill_spatial_report
python -B -m unittest tests.test_spill_spatial
```
