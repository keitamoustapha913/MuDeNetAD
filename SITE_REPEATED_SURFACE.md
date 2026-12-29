# Two ways to use repeating texture

The [previous detector](SITE_LAYOUT_VOTE.md) missed 21 of 82 damaged screw bags. Three missed photos showed damage to an otherwise familiar shaft. On another, an extra part was barely visible behind the brighter components. We tested two complementary uses of repeated patterns in the experimental five-product pipeline.

## Learning and calibration

* **On detected parts**, the [pitch network](SITE_PITCH.md) learns to recognize local damage in aligned views. Both fits found a five-pixel spacing from healthy surfaces. We compare a network without the spacing channel, a network with it and a small expansion when the peak is near the edge of the sampled strip.
* **Elsewhere**, the [wave network](SITE_WAVE.md) learns from artificial ridges on normal crops. The first brightness rule missed the faint extra part in both runs and introduced a healthy alarm in one. We compared the existing conditional brightness rule with an additional way to qualify. Both the peak score and the connected area must exceed their respective healthy validation maxima for this additional path. The largest areas were 1,417 and 1,893 pixels. This recovered photo 067 in the second run, where the candidate had 3,392 pixels and was slightly too bright for the original filter.
* **At the boundary**, a [segmentation network](SITE_DIM_MASK.md) learns from faint overlays of real parts discovered in normal images. Both runs used 166 aligned pairs. Adding everything predicted by this network increased false area. Instead we keep additions connected to the initial warning that also have some supporting wave evidence. We compared no expansion with five cutoffs on simulated overlays on 60 normal validation photos. Both runs chose the weakest cutoff tested, a raw score above −6. This is a calibration result, not an independent test.

The check only runs on empty predictions with a learned mobile inventory and two recurring lengths. A warning on an assigned part takes priority. The search area, synthetic alterations, area condition and growth choices are engineered. We inspected benchmark failures and tried different growth thresholds during development.

## Screw-bag comparison

Pairs show seeds 42 and 7. Both Dice columns are percentages. The mean is over the 82 damaged bags.

| Method | Pooled structural Dice | Mean structural Dice | Complete misses |
|---|---:|---:|---:|
| Incoming | 67.379 / 63.702 | 52.062 / 50.646 | 21 / 21 |
| On parts without spacing | 67.956 / 64.311 | 53.965 / 53.415 | 19 / 18 |
| With spacing | 68.074 / 64.474 | 54.706 / 53.344 | 18 / 18 |
| With spacing and margin | 68.092 / 64.488 | 54.780 / 53.400 | 18 / 18 |
| Wave with brightness ceiling alone | 68.032 / 63.702 | 53.960 / 50.646 | 19 / 21 |
| Wave with conditional brightness alone | 69.669 / 64.595 | 54.905 / 52.545 | 18 / 19 |
| Both detectors including area check | 70.349 / 66.896 | 57.623 / 56.248 | 15 / 15 |
| Add unrestricted segmentation | 70.176 / 66.405 | 57.505 / 55.823 | 15 / 15 |
| Add connected, supported segmentation | **70.426 / 66.931** | **57.706 / 56.236** | **15 / 15** |

The six recoveries were 021, 022, 034, 067, 076 and 077 in each run. No healthy prediction changed. Seed 42 also recovered logical bag 098 with 813 correct pixels out of 847. The second run's mean structural Dice fell slightly with the last expansion. The gain comes mainly from adding the two detectors. Removing any one bag left at least 1.59 and 1.66 percentage points of pooled structural improvement over the incoming method.

## Reproduction and limits

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
python -m normal_parts.site_set_route "${roots[@]}" --repeated-surface
python -m unittest discover -s tests -p test_site_repeated_surface.py
```

We fitted the new networks on healthy photos and reused upstream inventories and predictions. A separate calculation using the same fitted models and cached candidate outputs reproduced the final per-photo counts for 341 bags per run. It grew the mask by repeated dilation instead of connected-component labeling. All nine comparisons passed class, annotation area and overlap bounds checks across 1,568 photos per seed. The other four products were unchanged. This replay does not verify a fresh end-to-end retraining or generalization to unseen products.
