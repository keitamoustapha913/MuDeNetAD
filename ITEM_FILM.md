# Separating a translucent film from the tray around an item

The [small surface detector](ITEM_DETAIL.md) sometimes treated ordinary reflections like damage. Its second view suppressed the alarm on box 036, where a translucent strip covers part of a fruit. We investigated whether the broader change in surface appearance could give a more precise outline.

## What the crops revealed

We retrained the [film network](SITE_FILM.md) on the repeated items found by the current detector. On healthy training box 098 the item finder had included a pale strip of tray. The two pairs of networks gave it scores of 1,567 and 1,588. The real strip on box 036 scored 1,445 and 1,011. Raising or lowering the alarm threshold alone could not separate these examples.

The same regional discovery procedure ran on all five products. Only breakfast boxes provided eligible repeated items at this resolution. Each network trained on crops from healthy photos and simulated translucent bands. No real defect masks entered training.

## Where the score comes from

1. Recover the foreground from the channel, polarity and threshold selected by the regional detector on healthy training photos. This run selected saturation. Each network output covers four input pixels.
2. Add positive network responses on foreground pixels and subtract those on background pixels. Each pair must exceed its own maximum adjusted response across healthy training and validation crops.
3. Check how much of the central half of the crop belongs to the foreground. Require at least the smallest fraction observed on healthy validation crops, about 96% here.
4. Require the two pairs to agree on the same item. Average their maps and keep the largest connected region above a boundary threshold selected using artificial overlays on validation crops. The fitted threshold was zero. An accepted outline replaces the incoming mask.

The center check blocked an incorrect replacement on box 017. There the unfiltered proposal covered only 1,161 annotated pixels, whereas the old prediction covered 4,324. The two pairs use seeds 42 and 7, then 13 and 31. Both five-product replays share the four networks.

## What changed on real photographs

| Damaged box | Previous Dice, runs 42 / 7 | Updated Dice | Annotated pixels | Predicted pixels | Overlap |
|---|---:|---:|---:|---:|---:|
| 013 | 0 / 0 | 90.52% | 6,417 | 7,490 | 6,294 |
| 036 | 0 / 25.35% | 86.87% | 6,525 | 6,149 | 5,505 |
| 048 | 43.93 / 43.90% | 86.05% | 7,209 | 5,456 | 5,449 |
| 070 | 32.60 / 32.43% | 91.74% | 10,239 | 9,041 | 8,844 |

The detector also responds to damaged or exposed surfaces. These results measure localization and do not establish that it can identify the material causing a defect. The earlier predictions already overlapped box 036 in run 7. This explains why the two runs gained different numbers of newly located defects.

| Alarm rule | Mean structural Dice per damaged box, runs 42 / 7 | Pooled logical Dice on boxes |
|---|---:|---:|
| Earlier predictions | 57.01 / 56.33 | 89.56 / 89.64 |
| Both pairs, unadjusted scores | 58.56 / 57.88 | 87.29 / 87.34 |
| Both pairs, foreground adjustment | 59.52 / 58.57 | 89.56 / 89.64 |
| First pair with center check | 60.11 / 59.15 | 89.56 / 89.64 |
| Second pair with center check | 58.95 / 57.98 | 84.39 / 84.48 |
| Both pairs with center check | 60.11 / 59.15 | 89.56 / 89.64 |
| Same rule, fill empty masks only | 58.98 / 57.34 | 89.56 / 89.64 |

The single-pair controls change which alarms are accepted. They use the same four-network boundary map. The first pair alone selected the same cases as the joint rule.

## Sensitivity to simulated changes

We added 186 new overlays to the same healthy validation crops with edit seed 111. Before alarm filtering and projection, the mean pixel Dice on the 48 by 48 output grid was 92.01%. The foreground check accepted 174 overlays and scored 86.75% counting rejections as zero. Adding the center check accepted 159 and reduced that score to 79.04%. Healthy calibration images and these simulated examples share the same underlying photos. The center requirement can hide genuine changes that make the object look less like foreground.

## Repeated fits and limitations

Two separate fits matched the proposal counts and calibration values in the saved five-product run. With four different seeds (11, 23, 37 and 53) the model again selected exactly 013, 036, 048 and 070. Dice on those boxes was 90.00%, 86.21%, 79.51% and 92.51%. The alternative boundary threshold was 0.25.

The alarm conditions and crop checks were developed after looking at real errors. The evidence covers four examples in one product category. It cannot establish transfer to new products. The next limitation is the trade-off between rejecting a misplaced crop and detecting a change that obscures the item itself.

## Reproduce

Run from the repository root with the project environment. Earlier stages use archived counts. The stress report lists the unadjusted, foreground, first pair, second pair and joint decisions in that order.

```bash
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -B -m normal_parts.item_film "${roots[@]}" | cmp - normal_parts_item_film_results.json
python -B -m normal_parts.item_film_results "${roots[@]}"
python -B -m normal_parts.item_film --stress .artifacts/cross/breakfast_box
python -B -m normal_parts.item_film --seeds 11 23 37 53 .artifacts/cross/breakfast_box
```
