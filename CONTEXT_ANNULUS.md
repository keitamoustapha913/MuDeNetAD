# Can nearby pixels explain connector damage?

The [earlier proposal networks](CONTEXT_PEER.md) flagged normal wire printing more strongly than housing damage on connector 019. We tested whether predicting a patch from eight surrounding locations could distinguish these cases.

For each product with proposals, we trained two networks per radius (3 and 7 grid cells, seeds 42 and 7) on healthy images. They predict five appearance features and their expected absolute errors. Neighborhoods omit the center vector, though preprocessing can share source pixels. The runner checks proposal counts against the earlier archive. Bottles and breakfast boxes had no candidates and pass through unchanged.

For each region we compare mean or peak evidence with the maximum corresponding healthy validation statistic at those locations. Evidence is mean absolute error, mean or largest error relative to predicted scale, or mean scale. All selected networks must exceed the reference. We test each radius and both together.

Three of 24 variants recovered 019. They added four, seven and one healthy alarms respectively. The most selective used the peak standardized error across features at radius three. It raised physical overlaps from 417 to 418 of 432 while reducing structural Dice from 88.703% to 88.682% and passing 14 of 15 targets. No variant recovered 019 while keeping all 575 healthy images clear. The experiment remains separate from the [optional combined replay](CONTEXT_RESCUE.md), which recovers 044 and reaches 418 overlaps. Development used benchmark feedback.

## Reproduce in the vision environment

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for i in 0 1 2 3 4
do
    python -B -m context_annulus_check "$i" "${roots[i]}" | cmp - "context_annulus_$i.txt" || exit 1
done
python -B -m context_annulus_report
python -B -m unittest tests.test_context_annulus
```
