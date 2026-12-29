# Can the same network outline damage on different products?

The [two-network check](SITE_PEAK_CONTEXT.md) required a detector for recurring items. It could not inspect connectors. We tested the same procedure on all five products without landmarks, hand-supplied geometry or product names as model inputs.

## Learn which neighboring colors are normal

A wire and its background can both have familiar colors while a small mark produces an unusual transition between them. The [transition detector](normal_parts/site_transition.py) averages three-by-three neighborhoods, samples every other pixel and bins two color differences and brightness into 16, 16 and 8 levels. On every third healthy training photo it counts horizontal and vertical color pairs four original pixels apart, pooling both directions.

Each pair contributes one divided by one plus its count to both endpoints. We average the resulting scores over three-by-three and seven-by-seven grid windows. A candidate requires both scores at the same location to exceed their respective maxima across the remaining healthy training photographs and the healthy validation set. Using validation images alone at one scale had produced healthy alarms. The detector reviews only empty predictions.

## Learn a shared outline

For each product we sample 480 crops of 96 by 96 pixels from healthy training photographs and add synthetic marks with irregular edges. A three-by-three average of at least one is required somewhere in the crop. This retained 939 and 977 examples for seeds 42 and 7. A convolutional network learns to predict the changed pixels from the transition map, two local averages and the map relative to its maximum. It trains on pooled crops for 500 batches of 12. We retain the connected region containing the strongest small-window response after resizing.

The direct comparison uses a quarter of the small-window maximum. The transfer comparison alternates collections in the documented input order and learns outlines using the opposite group. For the two collections with candidates, this means training on juice bottles, screw bags and pushpins only. The color counts and calibration always use healthy photos from the target collection.

## Results

Pairs show seeds 42 and 7. Individual Dice scores are percentages.

| Photo | Direct | Other collections | Shared across all five |
|---|---:|---:|---:|
| Breakfast box 036 | 49.6 / 3.8 | 49.6 / 2.7 | 49.6 / 2.5 |
| Connector 000 | 73.9 / 73.9 | 74.6 / 79.7 | 77.7 / 79.8 |
| Connector 007 | 46.8 / 46.8 | 53.8 / 37.1 | 52.1 / 39.2 |

The first run already covered 2,703 annotated pixels on breakfast box 036 and retained that prediction. The transition counts recovered both connectors in each run and the breakfast box only in the second. Neural training changed the outlines. Only connector 000 improved consistently over the direct threshold. On the breakfast box in the second run, the network found a small part of a transparent strip. Overlap with 82 of 6,525 annotated pixels is poor localization even though this no longer counts as a complete miss.

| Five-product result | Pooled structural Dice (%) | Mean structural Dice (%) | Complete misses |
|---|---:|---:|---:|
| Incoming | 85.992 / 85.488 | 66.383 / 66.570 | 42 / 42 |
| Direct | 85.995 / 85.494 | 66.662 / 66.859 | 40 / 39 |
| Other collections | 85.995 / 85.493 | 66.680 / 66.847 | 40 / 39 |
| Shared | 85.996 / 85.493 | 66.683 / 66.852 | 40 / 39 |

Healthy alarms stayed at 6 and 9 of 575. Logical predictions were unchanged. The shared network performed slightly better than the direct outline in one run and slightly worse in the other. The evidence supports the neighboring color check more strongly than the neural outline.

## Reproduction and limits

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order and run

```bash
python -m normal_parts.site_set_route "${roots[@]}" --transition
python -m unittest discover -s tests -p test_site_transition.py
```

The comparison reuses upstream predictions. We checked class order, annotated areas and overlap bounds for 1,568 photographs per seed. Refitting from disk reproduced the exploratory counts after accounting for the retained first-run breakfast box prediction. We explored pair spacing, smoothing, calibration, neural architectures and outline thresholds on this development benchmark. The transfer test excludes target collections only from outline training. It does not establish blind generalization of the full pipeline.
