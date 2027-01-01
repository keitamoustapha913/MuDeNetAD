# Does material agreement justify replacing a defect outline?

**Keep the existing five-product predictions.** The [material review](CONTEXT_WEAVE.md) improved a developing screw-bag inspector. Applying it unchanged to the stronger [five-product detector](SURFACE_JOINT.md) lowered structural Dice in every category. The earlier improvement depended on which outlines were already available.

## Same settings on five products

We fitted the two pairs of denoising networks separately on each product's normal training photos and calibrated on its healthy validation photos. The [runner](context_weave_transfer.py) uses the same feature windows, thresholds and seeds on each collection. We reused the two existing direct runs for bags. Both pairs must propose a review on the same photograph. The first pair supplies the outline. The second pair can propose a different location. On reversing these roles the main finding persisted.

The [report](context_weave_transfer_report.py) verifies the archived source counts against the earlier five-product evaluation and replays the replacements. The network receives no annotations. The comparisons use development photographs and their annotations for scoring. No earlier training stage was rerun.

| Product | Predictions changed | Better Dice | Worse Dice | Structural Dice before | After |
|---|---:|---:|---:|---:|---:|
| Juice bottles | 5 | 2 | 3 | 87.13% | 87.03% |
| Breakfast boxes | 2 | 0 | 2 | 89.51% | 89.48% |
| Screw bags | 12 | 5 | 7 | 85.23% | 85.02% |
| Pushpins | 30 | 0 | 30 | 85.19% | 63.43% |
| Splicing connectors | 17 | 3 | 14 | 89.42% | 72.42% |
| All products | 66 | 10 | 56 | 88.70% | 86.69% |

The table includes one changed logical connector prediction. Overall, 42 of 66 replacements retained fewer correct pixels. On connector 060 the original prediction covered 10,659 of 11,044 defective pixels. The replacement covered 358 of them with just 10 false pixels. High precision on one small region can hide most of a defect.

## Controls on 1,568 photographs

| Policy | Physical overlaps / 432 | Pooled structural Dice | Mean structural Dice | Combined Dice |
|---|---:|---:|---:|---:|
| Original | 417 | 88.70% | 75.55% | 93.51% |
| Only fill empty predictions | 417 | 88.70% | 75.55% | 93.51% |
| Replace on confirmation | 412 | 86.69% | 70.74% | 93.31% |
| Reverse the seed pairs | 412 | 86.70% | 70.69% | 93.31% |
| Require half to twice the previous area | 413 | 88.40% | 73.79% | 93.48% |

On its own the review overlapped 60 physical defects and one logical defect. All 575 healthy predictions stayed clear. Every confirmed proposal had an existing prediction. The empty-only control left the results unchanged.

The area control still lost four pushpin cases. On pushpin 047 the two predictions covered 700 and 768 pixels respectively, but their overlap with the actual defect fell from 691 pixels to zero. The two masks could share at most the nine false pixels from the first mask. A useful next test would compare spatial agreement directly before replacing a component. These archives store counts, so the exact intersection cannot be recovered from them.

## Reproduction

Run in the vision environment at the repository root. See the [bag runs](CONTEXT_WEAVE.md) for reproducing the live and alternate archives. The report prints logical and physical overlap counts, healthy alarms, pooled logical and physical Dice, mean physical Dice and pooled combined Dice. Change rows give altered, improved, worsened, fewer correct pixels and lost overlaps.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for i in 0 1 3 4
do
    python -B -m context_weave_transfer "${roots[i]}" | cmp - "context_weave_transfer_$i.txt" || exit 1
done
python -B -m context_weave_transfer_report
python -B -m unittest tests.test_context_weave_transfer tests.test_context_weave tests.test_surface_joint
```
