# Can an outline network transfer to products it never trained on?

The [cell extension experiment](CONTEXT_INTRUSION.md) sometimes recovered a missing part of an object but also included unrelated pixels. We investigated how to decide membership locally. The earlier [affinity model](BOUNDARY_AFFINITY.md) summarized the colors on each side. This [small convolutional network](boundary_window.py) sees the arrangement of colors and predicted membership within a seven by seven window. We subtract the local color mean. There are no product identifiers, coordinates or product-specific settings in the network.

## What was held out?

For each fit the network used 48 healthy training photographs each from bottles, breakfast boxes and screw bags. The same fitted weights processed all 1,568 photographs. The outline network had no training images from pushpins or splicing connectors. The **upstream inspector** had already learned from healthy examples of each of the five products. We fixed its [seed 42 predictions](PAIRED_LIVE.md) before the optional inventory and other refinements in the [progress report](FIVE_PRODUCT_PROGRESS.md). This comparison tests transfer of one step only. Development used feedback from this benchmark.

We used the same training crops and initialization within each pair of experiments. One condition paints artificial marks, sometimes preserving a clean patch and its supplied mask. The mixed condition replaces every second example with a boundary extracted from a healthy crop by thresholding a random projection of its color channels. The network receives a slightly shifted copy of that mask and learns to recover the original. These automatically generated labels describe local edges and do not establish component identity.

We only consider pixels directly adjacent to a change in predicted membership. We add when the network predicts membership above 0.95 and remove below 0.05. Removal cannot erase a complete warning. An empty mask stays empty. The [evaluation](boundary_window_check.py) checks each incoming mask's annotation, overlap and prediction counts before reporting results for addition, removal and both together.

## Pooled structural Dice with both edits enabled

Each pair lists seeds 42 and 7 for the outline network. The starting masks stay fixed.

| Product | Starting mask | Painted examples | Mixed examples |
|---|---:|---:|---:|
| Juice bottles | 86.902% | 87.050 / 86.962% | 86.922 / 86.906% |
| Breakfast boxes | 89.398% | 89.434 / 89.410% | 89.400 / 89.399% |
| Screw bags | 85.187% | 85.240 / 85.221% | 85.194 / 85.192% |
| Pushpins | 85.163% | 84.400 / 84.707% | 85.167 / 85.182% |
| Splicing connectors | 89.383% | 89.605 / 89.479% | 89.437 / 89.410% |

Painted training increased combined Dice on pushpins even as structural Dice fell below 85%. Removal alone cost 0.766 and 0.509 percentage points of structural Dice. Mixed training reduced the number of damaged pushpin photos that got worse from 53 to 21 and from 42 to 1. It also reduced the number that improved from 16 to 11 and from 23 to 4. Mean structural Dice on pushpins still fell by 0.023 points in the first mixed fit.

Both mixed fits passed all 15 pooled thresholds. The original masks already passed them. The largest structural gain from mixed training was just 0.054 percentage points. All 561 logical cases and 414 of 432 damaged cases retained some overlap. No previously missed defect was recovered. These results do not justify replacing the five-product inspector. In particular, the [earlier three-source network](BOUNDARY_TRANSFER.md) gained more on connectors with removal alone.

## Do rotated views catch unreliable changes?

We repeated the evaluation with a stricter decision. The network must agree at the same pixel in all four quarter-turn views of the local image and mask window. Training is unchanged. For the painted condition the pushpin structural losses shrank to 0.108 and 0.045 percentage points. For the mixed condition the changes on pushpins were +0.00252 and −0.00051 points. In the second mixed fit no structural outline changed on either breakfast boxes or screw bags. The rotation check often suppresses both useful and harmful edits.

The consistent limitation is that this correction can only adjust an existing border. Learning where the missing evidence is and what part it belongs to remains a higher priority than further tuning local edits.

## Reproduction

Use the [verified archives](BOUNDARY_JOINT.md) for seed 42. The first three paths supply training examples. The [report](boundary_window_report.py) verifies the reference summaries. After the method name it prints the number of passed targets, changes in pooled logical Dice, pooled and mean structural Dice, pooled and mean combined Dice, change in combined overlap count, then physical losses and wins by photo. The result files also include the one-sided controls.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
for seed in 42 7
do
    for mode in 0 1
    do
        python -B -m boundary_window_check "$seed" "$mode" "${roots[@]}" | cmp - "boundary_window_${seed}_$mode.txt" || exit 1
        python -B -m boundary_window_check "$seed" "$mode" "${roots[@]}" --rotate | cmp - "boundary_window_rot_${seed}_$mode.txt" || exit 1
    done
done
python -B -m boundary_window_report
python -B -m unittest discover -s tests -p 'test_boundary*.py'
```
