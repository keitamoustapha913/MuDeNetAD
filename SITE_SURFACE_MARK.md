# Can a shared network trace thin damage on a bright surface?

Two remaining breakfast box misses, structural photos 000 and 003, show narrow dark cuts on a divider. Their surroundings vary because food moves near the divider. A dark pixel alone is common there. We therefore ask whether a narrow dark line lies on a locally bright surface and how often the same response occurs nearby in healthy images.

## How we locate a candidate

The [surface mark experiment](normal_parts/site_surface_mark.py) fills narrow dark gaps with grayscale morphological closing. We average the removed darkness over a five-pixel square and weight it by the fourth power of the local minimum filled brightness scaled to 0–1. At each position we divide by two plus the largest response within three pixels across healthy training photographs.

We first fit this reference to alternating training images and score the remaining training images. We then refit on all training images and score normal validation photos. The larger of the two maximum scores sets the alarm threshold. The same procedure runs on every product and only reviews empty predictions from the [missing surface experiment](SITE_MISSING_SURFACE.md).

Using validation alone also triggered on two healthy bottles, eight healthy bags and another damaged box. The additional calibration removed all eleven candidates. That tradeoff costs a possible recovery on the third damaged box.

## How we learned the outline

For each seed we use one convolutional network trained on 128 crops per product. The brightest center of eight random crops supplies each training example. About a quarter remain unchanged. The rest receive thin, irregular dark lines with blurred edges. The synthetic training mask extends four pixels around the line. The four inputs are brightness, removed darkness, the healthy reference and the normalized response. The network receives no product names or supplied coordinates.

The first version trained on broader simulated shadows and scored only 2–16% Dice on these two photos. Thin marks and wider training masks gave better results. We keep the nearest connected prediction within the averaging window around the peak. The direct control thresholds the response at a quarter of its local maximum. The expanded control grows this outline by the same four pixels used in the training masks.

| Structural photo | Direct Dice | Expanded Dice | Shared neural Dice, seeds 42 / 7 |
|---|---:|---:|---:|
| 000 | 35.90% | 81.92% | 70.69 / 79.42% |
| 003 | 26.32% | 73.50% | 62.57 / 71.20% |

The shared network improves on the narrow threshold but loses to the equally expanded control on both examples. The engineered candidate check accounts for the recoveries. The examples influenced development and only one product supplied candidates after calibration. This provides limited evidence about transfer.

## Five-product replay

We reused upstream predictions, reloaded normal photos and reviewed empty predictions. We checked class order, annotated areas and overlap bounds for each method across 1,568 photographs per seed. The two boxes were the only changed predictions. The final adjustment allowing a peak just outside a line reproduced all four neural pixel counts.

| Measure | Incoming | Shared neural outline | Expanded control |
|---|---:|---:|---:|
| Mean structural Dice on boxes (%) | 48.331 / 47.009 | 49.811 / 48.683 | 50.058 / 48.736 |
| Complete structural misses on boxes | 24 / 25 | 22 / 23 | 22 / 23 |
| Complete structural misses on all products | 38 / 37 | 36 / 35 | 36 / 35 |
| Healthy alarms | 6 / 9 | 6 / 9 | 6 / 9 |

## Reproduction

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order and run

```bash
python -m normal_parts.site_set_route "${roots[@]}" --surface-mark
python -m unittest discover -s tests -p test_site_surface_mark.py
```
