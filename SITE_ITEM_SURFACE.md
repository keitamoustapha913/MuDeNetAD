# Looking for local damage inside detected items

Many of the remaining [breakfast box misses](FIVE_PRODUCT_PROGRESS.md) are cuts or bruises. The [local identity vote](SITE_LOCAL_VOTE.md) checks the assortment when an entire compartment is flagged. It can leave a correctly counted but damaged item unmarked.

## Experiment

We reuse the [synthetic damage network](BLEMISH.md) with the region that contains the recurring landmarks discovered in healthy photos. Each training run uses 700 batches of 16 crops drawn from 351 healthy boxes. Random changes to texture, brightness and color provide pixel targets. The network sees color and two levels of detail. We average its scores over four rotations.

For each empty prediction, compare two searches on exactly the same neural scores.

* Search the full learned region.
* Restrict the peak to within seven eighths of the estimated radius of a detected item, the same fraction used by the identity vote. The expected number of landmarks and their locations come from the earlier detector.

Both searches average scores over 15 by 15 pixels. Each must exceed its own highest response on 62 healthy validation photos. Around the peak we follow connected positive scores averaged over five by five pixels and add a three-pixel margin. The outline can extend beyond the search area. Neither search changes an existing warning.

## Breakfast box results

Pairs show seeds 42 and 7. Mean structural Dice gives each of 90 damaged boxes equal weight.

| Search | Pooled structural Dice (%) | Mean structural Dice (%) | Complete misses | Alarms on 102 healthy boxes |
|---|---:|---:|---:|---:|
| Incoming | 86.155 / 85.206 | 42.937 / 42.704 | 33 / 32 | 0 / 0 |
| Full region | 85.948 / 85.206 | 43.931 / 43.597 | 32 / 31 | 2 / 1 |
| Item interiors | 86.192 / 85.237 | 43.931 / 43.597 | 32 / 31 | 0 / 0 |

Both searches recovered photo 064. The item search changed only that photo. Of 1,133 annotated pixels, 952 and 772 overlapped predictions of 996 and 788 pixels. The full search also placed a warning away from the damage on 054 in the first run. Restricting the peak prevented that error and all new healthy alarms.

The gain disappears if 064 is removed. We examined several search radii, smoothing scales and texture combinations on this benchmark. The result is retrospective. Only breakfast boxes supplied an eligible assortment model. Other products kept their previous predictions. This comparison does not establish transfer to new products.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
python -m normal_parts.site_set_route "${roots[@]}" --item-surface
python -m unittest discover -s tests -p test_site_item_surface.py
```

We reused the upstream models and prediction counts. We checked class order, annotation areas and overlap bounds for both searches and the incoming predictions on 1,568 photographs per seed.

Repeating training from disk with the same upstream assortment models reproduced every per-photo count for both seeds.

## What limits further recovery?

We removed the alarm cutoff for diagnosis while retaining the same proposed outline. Of the 33 and 32 incoming physical misses, 21 and 20 had at least one annotated pixel in the item search area. The strongest response landed on the annotation in only four and two cases. Even accepting every proposed outline would touch only two defects in the first run (064 and 073) and one in the second (064). Some peaks have no positive connected outline. Lowering the alarm cutoff alone therefore has little room to help. A better training task must improve where the network places its strongest response and how it draws the boundary.
