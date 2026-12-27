# Finding a narrow object among moving pieces

Two breakfast boxes had empty predictions after the [reflection check](SITE_GLAZE.md). A thin object crossed a compartment full of small pieces. Its brightness looked ordinary. Its smoothness along a straight path stood out against the rough texture on both sides.

## Learning from normal photos

We collect straight segments longer than 18 pixels. We sample brightness along each segment at 25 sideways offsets. We also count how often a line appeared near each pixel during training. This matters because a tray rim can be very straight and smooth in every photograph.

The classifier receives length, variation on the two sides, variation along the smoothest central path, contrast, line frequency and total nearby aligned length. To generate positive examples, we make some healthy measurements longer, smoother and more strongly supported by neighboring segments. We draw these from the highest quarter of surrounding texture and lowest tenth of line frequency. We train a small neural network to distinguish these examples from real healthy measurements.

At inspection we apply the same texture and frequency criteria. The strongest candidate must exceed zero and every score on healthy training and validation images. We follow adjacent aligned segments and use their lateral spread to estimate the width. Segmentation, eligibility thresholds and the synthetic changes are engineered. No product name or component coordinates enter the fit.

## What changed

Both runs produced the following counts on previously empty images.

| Box | Marked pixels | Predicted pixels | Overlap | Dice |
|---|---:|---:|---:|---:|
| 023 | 1,032 | 1,443 | 1,002 | 80.97% |
| 043 | 456 | 277 | 263 | 71.76% |

On 023 the outline was too wide. On 043 it covered only part of the length. Box 005 still had no proposal. The line extractor found no segment longer than 18 pixels with most of its sampled points within three pixels of the marked area.

The unrestricted experiment trained the same classifier on all five categories. When allowed to fill any empty mask, it also marked 2,589 pixels on healthy pushpin photo 009. Our selected version calls the check only on the [spatial route](SITE_ROUTE.md). The existing selector identifies stationary and mobile inventories from healthy examples. It keeps both of those routes unchanged. This restriction was selected after inspecting benchmark results. The only observed gain came from breakfast boxes.

A fixed comparison on boxes ranked candidates by the square root of length times side variation times the square root of contrast capped at 60, divided by central variation plus three. With the highest normal score as the cutoff it recovered neither object. Weighting by the square root of nearby aligned length and dividing by one plus 40 times line frequency recovered 023. Applying the same texture and frequency eligibility as the network recovered both. These controls support the importance of context. They do not establish that the neural classifier itself was necessary.

| Result | Seed 42 | Seed 7 |
|---|---:|---:|
| Complete physical misses on boxes before | 28 | 23 |
| Complete physical misses on boxes after | 26 | 21 |
| Mean structural Dice per damaged box before | 46.61% | 50.06% |
| Mean structural Dice per damaged box after | 48.31% | 51.76% |
| Complete physical misses across five products | 58 | 57 |
| Healthy alarms across five products | 9 | 9 |

## Reproduction

The first command refits both starts on every product and compares the sparse proposal counts before route selection. The second merges only into empty predictions, shows excluded warnings and checks annotation sizes and sensitivity. Earlier predictions come from saved counts. A complete image-to-mask rerun and blind evaluation remain open.

```sh
python -m normal_parts.site_filament_check "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
python -m normal_parts.site_filament_results "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
```
