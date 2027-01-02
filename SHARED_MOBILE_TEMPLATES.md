# Can an inspector find loose parts and learn how many belong together?

Imagine a bag with two washers and two nuts. Replacing a washer with a nut still leaves four items. Counting everything together misses the substitution. Our [patch experiment](SHARED_CONSERVED.md) learned measurements of a whole photo, but its strict warning rule found only three and one logical screw bag defects in two runs.

We tried finding repeated items first. **Both runs discovered four moving matches and divided them into two pairs.** On the same proposed parts, checking the two counts separately raised logical hits from 26 to 50 of 137 in both runs. The network received no item names. The split alone does not establish that it reliably recognizes every washer and nut.

## How discovery works

The first search found repeated printing along the bag. Those marks can shift with the packaging while keeping the same spacing. Loose parts also change their distances from one another.

1. Find bright and dark patches at six scales in the first two healthy photos. Average quarter turns to reduce sensitivity to orientation.
2. On the next 12 photos, compare the strongest matches. Look for a recurring gap between the last convincing match and the next one. Try counts from two through ten. Require movement and changes in the sorted distances between matches.
3. Average the strongest matching crops and check the same count on the next 26 healthy photos. The same search ran on all five products. Only screw bags passed. The winning template measured 27 by 27 pixels in an image with a 320 pixel long edge.
4. Train a small neural network on all 360 healthy bags. One output learns to distinguish the top four template matches from weaker candidates. The second learns to distinguish items while keeping the sum of their assignments stable. Each input is a nine by nine grayscale crop averaged over four rotations. The network sees neither match rank nor image coordinates.
5. Accept a split when a nontrivial count recurs in at least 95% of the top candidate sets in both training and validation. Separately require agreement on at least 90% of the 60 validation photos after filtering candidates.

The two outputs together gave the expected inventory on 352 / 342 of 360 training bags and 59 / 57 of 60 validation bags. Shuffling the top candidates across training photos removed the accepted split in both runs. Shuffling also changes the shared neural weights, so the cleanest comparison uses the same fitted network with the type check switched off.

The search, input scales, two-way split, thresholds and outline rules are engineered. There is no product-name branch or supplied location. A failure to find a recurring pattern means this check abstains. The previous patch study used fewer healthy training photos and different features, so it cannot isolate the effect of learning item types.

## What happened on all 341 test bags?

Each pair shows seeds 42 and 7. A hit means at least one correct pixel. Pooled Dice includes healthy false positives and gives large annotations more weight.

| Standalone check | Logical hits / 137 | Logical Dice | Healthy alarms / 122 | Combined Dice |
|---|---:|---:|---:|---:|
| Template threshold | 27 / 27 | 33.159 / 33.159% | 2 / 2 | 29.132 / 29.132% |
| Neural total count | 26 / 26 | 35.018 / 30.542% | 0 / 3 | 32.950 / 29.037% |
| Shuffled training | 26 / 26 | 35.012 / 34.979% | 0 / 1 | 33.017 / 32.988% |
| Neural type counts | 50 / 50 | 73.102 / 69.825% | 0 / 4 | 67.070 / 62.719% |
| Type counts and container edges | 50 / 50 | 79.842 / 76.322% | 0 / 4 | 72.897 / 68.113% |
| Edges with occupied space removed | 50 / 50 | 80.188 / 76.503% | 0 / 4 | 73.470 / 68.583% |

When a type is overrepresented and the total is too high, the inspector marks candidates of the extra type. For shortages or substitutions it cannot know the missing item's exact location. The initial warning covers the convex hull of healthy centers expanded by the template size. The edge check finds brightness transitions outside the usual centers in the average training photo. The last check excludes detected centers and unusually bright material from that rectangle.

Improving the outline added no new logical hits. The final variant missed 87 logical defects per run and reached only 0.632 / 0.671% structural Dice. This is a narrow inventory check. It cannot inspect screw length or reliably distinguish damage from a missing part. The [main inspector](FIVE_PRODUCT_PROGRESS.md) stays unchanged. Benchmark feedback informed development.

## Reproduce

Run from the repository root with the five datasets unpacked.

```bash
.artifacts/vision/bin/python -B -m normal_parts.shared_mobile_templates_report \
  .artifacts/cross/{screw_bag,breakfast_box} ~/Downloads/juice_bottle \
  .artifacts/five/{pushpins,splicing_connectors} | diff -u shared_mobile_templates.txt -
```

The [report](shared_mobile_templates.txt) gives the product, seed and method. Count rows show the inventory size, accepted positive type count, training agreement and validation agreement. Test rows give logical Dice, logical hits, structural Dice, physical hits, combined Dice and healthy alarms. An independent recount projected annotation pixels to the lower resolution grid and reproduced all 12 test rows.
