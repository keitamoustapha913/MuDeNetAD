# Finding narrow damage on individual items

The [earlier surface model](SITE_ITEM_SURFACE.md) often ranked a healthy patch above a real cut. Removing its alarm threshold would recover at most one more damaged breakfast box in the first run and none in the second. We changed the training examples and checked where the network looked before applying any threshold.

## Training and inspection

The [new model](normal_parts/site_item_injury.py) uses the existing neural landmark detector. We center a crop on each expected item and use twice the estimated radius as its width. This gives 1,053 crops from 351 healthy boxes. Each crop is resized to 96 by 96 pixels. The model receives no fruit names or manually supplied coordinates.

For 600 batches of 12 crops, we rotate the images and leave four unchanged. On the other eight we draw an irregular path with varying width. We change brightness, color and texture along the path and add a contrasting rim. A convolutional network learns to outline these synthetic changes from color and two levels of detail. Both the crop sampling and the artificial changes differ from the earlier model, so this experiment cannot isolate their individual contributions.

At inspection we average scores over four rotations. We find the strongest three-by-three average within seven eighths of each estimated radius and keep the strongest item. The score must exceed the maximum on 62 healthy validation boxes. Starting at the peak, we follow connected scores within two units below the peak average and expand the outline by three grid cells. We map the result back to the original photograph. Only empty predictions qualify.

Smooth color transitions on healthy fruit and a tray edge also produced high scores. We measure how strongly brightness changes in two independent directions around the peak using the smaller eigenvalue of the local gradient matrix in a 15-pixel window. We reject responses below the lower quartile of this measurement at healthy validation peaks.

## Breakfast boxes

Pairs show seeds 42 and 7. Mean structural Dice gives each of 90 damaged boxes equal weight.

| Method | Pooled structural Dice (%) | Mean structural Dice (%) | Complete misses | Alarms on 102 healthy boxes |
|---|---:|---:|---:|---:|
| Incoming | 86.192 / 85.237 | 43.931 / 43.597 | 32 / 31 | 0 / 0 |
| Centered network | 86.072 / 85.139 | 45.612 / 44.745 | 28 / 29 | 3 / 3 |
| Also require local texture | 86.207 / 85.248 | 45.612 / 44.745 | 28 / 29 | 0 / 0 |

Before applying the cutoff, we checked the strongest point against the annotation on the same incoming misses for both methods. The previous network placed it inside the defect on 3 of 32 and 1 of 31 photos. The centered network did so on eight photos per run. In both runs the peak landed inside 052, 056, 057 and 058 but was below the cutoff. These four are candidates for better calibration.

Both runs recovered 059 and 073. The first also recovered 065 and 067. The outlines remain partial. On 065 only 174 of the 746 annotated pixels were covered. No other predictions changed after the texture check. The texture rule, smoothing scales and outline widths were explored with benchmark feedback. The same test photographs were used twice. These are development results.

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
python -m normal_parts.site_set_route "${roots[@]}" --item-injury
python -m unittest discover -s tests -p test_site_item_injury.py
```

Only breakfast boxes supplied an eligible assortment model. Other products kept their previous predictions. This leaves transfer of the new method to other products unverified.

We reused upstream predictions and landmark models. Repeating the new training from disk and recomputing calibration and predictions reproduced all three sets of per-photo counts for both seeds. We checked class order, annotated areas and overlap bounds for 1,568 photographs per seed.
