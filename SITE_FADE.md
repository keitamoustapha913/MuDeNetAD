# Finding small scratches along a moving connection

The [previous detector](SITE_THREAD.md) missed 16 and 15 of 85 physically damaged connectors. In several cases a wire was present and connected properly, but a short section of its colored surface was missing. A dark patch alone is weak evidence. The background contains dark holes, and small changes in the estimated wire position can put a background pixel inside the sampled path.

## What we changed

The [existing path model](STRAND.md) learns whether two separated components recur in healthy photographs. It estimates the direction between them and the thickness of the colored material crossing the gap. It follows the middle of that material, then straightens the path to compare each section with its typical appearance. Only the connector collection qualified in the five-product check. We did not supply the positions, orientation, color or product name.

We trained a second convolutional network on the straightened healthy samples. We blend small noisy gray patches into the observed color, varying the angle, length, width and transparency. The network predicts which pixels changed. The simulated masks provide all its training labels.

We estimate the main color direction of each new path by removing the common brightness component from its median color. We measure how much color is lost relative to both sides of each pixel and multiply that drop by the network's predicted probability. The maximum response on healthy training and validation paths sets the alarm threshold. We skip the first and last two sampled widths for this test. We grow a warning along connected pixels with a network logit above −1. The simulation, margins and growth rule are engineering choices informed by development cases.

The original detector leaves its existing predictions intact. For an empty mask, the new review checks for a detached piece with the usual thickness first, then for internal color loss, then for other [path damage](STRAND.md). Order matters. On 045 the original path network marked the wrong location. The [detached piece check](normal_parts/loose_strand.py) reached 686 of 764 marked pixels and added eight extra pixels.

## Which checks helped?

All rows start with the same earlier predictions. Values give seeds 42 and 7.

| Added check | Structural Dice on connectors | Mean per damaged connector | Complete physical misses |
|---|---:|---:|---:|
| None | 86.23% / 85.43% | 58.54% / 57.69% | 16 / 15 |
| Original path network | 86.25% / 85.45% | 62.15% / 60.92% | 10 / 10 |
| Detached pieces then original network | 86.50% / 85.70% | 63.25% / 62.03% | 9 / 9 |
| New color loss check alone | 86.37% / 85.56% | 64.01% / 62.35% | 10 / 10 |
| All three | 86.55% / 85.74% | 66.53% / 64.92% | 6 / 6 |

On photos 001, 003 and 004 the original path network left the prediction empty in both runs. The new network and color measurement together recovered all three. Using just the two-sided color drop with its own maximum healthy threshold triggered only on 003 among the empty predictions. The new network helps distinguish small surface changes from ordinary color variation.

| Photo | Marked pixels | Overlap, 42 / 7 | Predicted pixels, 42 / 7 |
|---|---:|---:|---:|
| 001 | 45 | 30 / 31 | 39 / 41 |
| 003 | 131 | 91 / 92 | 91 / 93 |
| 004 | 53 | 50 / 50 | 66 / 66 |
| 006 | 372 | 243 / 251 | 250 / 260 |

Some recovered outlines remain incomplete. On 024 the detector reached just 41 / 45 of 393 marked pixels. The six remaining complete misses in both runs lie outside the sampled path. These include changes to the connector body and pieces near the ends.

## Verification

The first two commands fit the detectors from healthy images and check the recorded pixel counts before merging. The last replays the interventions and verifies annotation areas and sensitivity across 1,568 photographs. Matching counts do not guarantee identical masks. The full pipeline still needs a fresh end-to-end run and blind evaluation.

```sh
python -m normal_parts.site_fade_check 42 "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
python -m normal_parts.site_fade_check 7 "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
python -m normal_parts.site_fade_results "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
```
