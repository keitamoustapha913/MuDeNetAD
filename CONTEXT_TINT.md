# Can learned color relationships find damage outside the existing warnings?

The [boundary model](CONTEXT_FRINGE.md) reached only 37 to 39 of 82 damaged bags. Several remaining defects, including 042 and 045, have subtle green casts. A new review examines the entire photo for unexpected color and can fill an empty prediction. It receives no product names, component coordinates or real damage labels during training.

## What the networks learn

At quarter resolution we measure mean brightness and contrast in two neighborhoods. The [first network](context_tint.py) predicts the usual blue minus green and red minus green differences from those four measurements. It also predicts how much variation to expect. The loss is the absolute error divided by the predicted scale plus the logarithm of the scale. This discourages declaring every location uncertain.

The [paired network](context_tint_pair.py) also predicts a slope describing how the second difference changes with the first. The second error is measured after accounting for that relationship. This model has five outputs instead of four and a slightly different minimum scale of 0.35 instead of 0.4. The comparison does not isolate the slope alone.

We sample every 31st pixel of healthy training images and average standardized errors from two starts, 42 and 7. We average signed errors over neighborhoods three and seven pixels wide before measuring their length. Consistent local shifts reinforce one another. We also evaluate the absolute second error alone. Each field must exceed its own healthy validation maximum. The outline includes connected pixels above its validation 99.5th percentile.

## Five-product screen

The [runner](context_tint_check.py) separately refits the same procedure for each collection. The table gives standalone physical overlaps and healthy alarms across 1,568 development photos. The first model uses its fine outline only if both scales intersect. The paired column uses the three-pixel vector length alone.

| Product | First overlaps | First alarms | Paired overlaps | Paired alarms |
|---|---:|---:|---:|---:|
| Juice bottles | 0/94 | 0 | 0/94 | 0 |
| Breakfast boxes | 1/90 | 1 | 2/90 | 5 |
| Screw bags | 6/82 | 0 | 19/82 | 1 |
| Pushpins | 19/81 | 0 | 23/81 | 0 |
| Splicing connectors | 0/85 | 0 | 2/85 | 0 |

All 19 pushpin hits from the first check were already covered by the [chip inspector](CONTEXT_CHIP_LIVE.md). The paired fine check also left its physical coverage unchanged across the four starts. On bags the first rule found no new overlap and added incorrect warnings. The paired fine check recovered five previously missed damaged bags but flagged healthy bag 081.

## Which proposals should be kept?

The [confirmation experiment](context_tint_confirm.py) refit both paired networks on bags and reproduced their healthy validation limits. The initial proposed outline is the intersection of the fine vector and second-error masks. We compared keeping that intersection directly, requiring both fine peaks to exceed their maxima across training and validation, and requiring the seven-pixel second-error mask to touch the intersection. The last rule retains the fine outline. The training maximum recovered none of the five new defects. The scale check recovered 042 and 045 while leaving 047, 049 and 052 unmarked.

The [report](context_tint_report.py) replays each review on empty predictions from all eight previous bag configurations. The table uses classifier seed 7. The two practice assignments and upstream fits share the same color model and test images.

| Assignment | Upstream seed | Prior structural Dice | Scale check | Physical overlaps | Mean physical Dice per image |
|---|---:|---:|---:|---:|---:|
| 13 | 42 | 52.344% | 53.587% | 40/82 | 32.509% |
| 13 | 7 | 53.402% | 54.637% | 39/82 | 32.910% |
| 31 | 42 | 53.631% | 54.844% | 41/82 | 33.356% |
| 31 | 7 | 54.681% | 55.887% | 40/82 | 33.764% |

Across both classifier seeds the scale check improved structural Dice by 1.20 to 1.25 percentage points and mean physical Dice by about 2.05 points. All 122 healthy test bags stayed clear. The check added a wrong warning on logical bag 019, lowering logical Dice by about 0.01 points to 84.32% or 84.34%. Combined Dice ranged from 83.77% to 83.82%.

The less restrictive intersection reached 56.27% structural Dice in assignment 31 with both seeds 7, with one healthy alarm. The tradeoff remains unresolved. The additional confirmation rules were compared on bags after seeing development results. They have no blind validation or evidence of general benefit across products. The [full hybrid results](SURFACE_JOINT.md) are unchanged.

## Reproduction

Run in the vision environment with earlier count archives.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for i in 0 1 2 3 4
do
    python -B -m context_tint_check "${roots[i]}" | cmp - "context_tint_$i.txt" || exit 1
    python -B -m context_tint_check "${roots[i]}" --paired | cmp - "context_tint_pair_$i.txt" || exit 1
done
python -B -m context_tint_confirm "${roots[2]}" | cmp - context_tint_confirm.txt
python -B -m context_tint_report
python -B -m unittest tests.test_context_tint
```

For a new photo fit Confirmed.learn on healthy training and validation images, then call calibrate with a fresh pass over healthy training images. Use refine(image, prior, "scales") with the earlier boolean mask.
