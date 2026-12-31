# Inspecting repeated items at higher resolution

The [outline selector](MATERIAL_OUTLINE_CHOICE.md) still left 23 of 90 damaged breakfast boxes without any overlap. Several misses were small cuts, holes or foreign pieces on fruit. A compartment can have a normal color mixture while one item has a damaged surface.

## Locating the items

This experiment reuses the [earlier depression model](SITE_DEPRESSION.md) with a different eligibility check and the current standalone predictions. On healthy photos, we search for stable groups of regions, then count recurring centers within each region and estimate their typical radius. We require enough pixels for a 96 × 96 crop without enlarging the item in either direction. All training and validation frames must also be available. The same procedure runs on every product without reading its name to make a decision.

Breakfast boxes provided three recurring items with a typical radius of 29 on the 256 × 192 discovery grid. Juice bottles produced six apparent items of radius seven, too small for this view. The other three collections produced no eligible layout. This is a specialized capability inside the shared pipeline. The comparison does not establish that the resolution requirement is optimal.

## Checking surface damage

The network learns from healthy crops and artificial changes that move texture and brighten one side of a simulated dent. It scores quarter-turn views and repeats the check with a 45-degree offset. We also compare each response against the strongest warning on three similarly colored healthy training patches. Both the weaker view score and the color-adjusted score must exceed their respective healthy validation maxima. The view peaks can occur in different places.

The first model inspects empty predictions. The second model checks only those still empty. Both orders use the same two networks. This tests sensitivity to model order.

| Check on earlier empty masks | Damaged boxes with overlap, seeds 42 / 7 | Healthy alarms, seeds 42 / 7 |
|---|---:|---:|
| Previous | 67 / 67 | 0 / 0 |
| Original view only | 69 / 70 | 2 / 1 |
| Weaker view | 68 / 70 | 1 / 0 |
| Average at original peak | 68 / 70 | 1 / 0 |
| Require both views at original peak | 68 / 68 | 1 / 0 |
| Weaker view and healthy color adjustment | 68 / 70 | 0 / 0 |
| Same checks with second model available | 70 / 70 | 0 / 0 |

The second model helped when seed 42 went first. Seed 7 alone found all three. The original view also found tape in box 036 at seed 42, but raised two healthy alarms. The paired check still misses that tape in this run.

| Structural image | Actual pixels | Correct pixels | Predicted pixels | Dice |
|---|---:|---:|---:|---:|
| 047 | 2,391 | 634 | 843 | 39.21% |
| 067 | 2,029 | 501 | 536 | 39.06% |
| 074, seed 42 first | 513 | 411 | 822 | 61.57% |
| 074, seed 7 first | 513 | 402 | 862 | 58.47% |

For 047 and 067 the main issue is incomplete coverage. On 067, 501 of the 536 predicted pixels were correct, but most of the 2,029 damaged pixels were missed. The [five-product summary](FIVE_PRODUCT_PROGRESS.md) counts any overlap as a located defect.

## Reproduction and limits

A second fit reproduced the validation limits and all saved proposal counts for both models. Single-image inference agreed on the three recovered defects, two healthy controls and tape example. Earlier stages used archived counts. We inspected benchmark failures during development and the two models share training images. Generalization needs a separate evaluation.

```bash
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -B -m normal_parts.item_detail "${roots[@]}" | cmp - normal_parts_item_detail_results.json
python -B -m normal_parts.item_detail_results "${roots[@]}"
```
