# Can one network recognize a patch that does not fit its surroundings?

The [position-based texture search](TEXTURE_CANDIDATES.md) failed to place any of its strongest points inside ten of the 18 physical defects with empty predictions. A part can move freely, making its appearance hard to predict from image coordinates. We tested the relationship between a patch and its surroundings instead.

## Learning on normal photographs

We sample 64 good training images per collection, with 512 random sites per image. The [network](texture_relation.py) sees the center nine by nine pixels and two disjoint surrounding rings extending to widths 27 and 57. Near an image edge, it uses only the available pixels. Each region supplies three means (brightness and two color differences) and the logarithm of one plus each standard deviation in intensity levels.

The network distinguishes intact neighborhoods from ones where the center measurements come from a different draw within the same photograph. We compare three inputs using identical sampled sites and minibatches for each seed. The color model uses means, the texture model uses spreads, and the combined model uses both. Each model shares weights across all five products. It receives no product names or position coordinates. The two fits vary the weights at initialization and minibatch order while holding the sampled locations fixed.

## Did the network learn the exercise?

The [validation check](texture_relation_validation.py) uses 512 fresh draws on each of 305 healthy validation photos. A success means an exchanged center scores higher than the intact one in the same context. Ties count half. Random ordering would average 50%. The [results](texture_relation_validation.txt) below give seeds 42 and 7.

| Product | Color | Texture | Both |
|---|---:|---:|---:|
| Juice bottles | 81.1 / 81.7 | 82.9 / 82.9 | 86.3 / 87.4 |
| Breakfast boxes | 94.3 / 94.0 | 88.0 / 87.4 | 94.4 / 94.6 |
| Screw bags | 89.7 / 89.9 | 81.4 / 81.2 | 90.1 / 90.8 |
| Pushpins | 83.9 / 81.3 | 78.1 / 77.9 | 82.2 / 83.9 |
| Connectors | 63.3 / 63.0 | 64.6 / 64.3 | 66.3 / 66.9 |

The exercise can be easy when a patch is exchanged between very different materials. It does not require the network to recognize a small change within one material. We therefore also evaluated real defects.

## Reproduction

Use the ordered [product roots](LIVE_INVENTORY.md). The validation and test commands each fit the models from scratch.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m texture_relation_validation "${roots[@]}" | cmp - texture_relation_validation.txt
python -B -m texture_relation_check "${roots[@]}" | cmp - texture_relation_results.txt
python -B -m texture_candidates_report texture_relation_results.txt
python -B -m unittest tests.test_texture_relation tests.test_texture_candidates
```

## Real defects with empty predictions

The [checker](texture_relation_check.py) evaluates every third pixel, smooths scores over the equivalent of two image pixels and keeps up to eight strongest local maxima per model per photograph. The largest score seen on good validation photos sets each product's alarm threshold for each network. Annotation masks enter only when measuring candidate coverage. The [measurements](texture_relation_results.txt) cover 575 healthy images and 18 physically defective images whose prediction was empty in at least one of the two inspector runs.

| Inputs | Photos with any top-eight center in damage | Correct centers exceeding threshold | Healthy photos above threshold |
|---|---:|---:|---:|
| Color | 2 / 3 | 0 / 0 | 12 / 6 |
| Texture | 0 / 1 | 0 / 0 | 25 / 48 |
| Both | 3 / 5 | 0 / 0 | 53 / 51 |

Across all six fits, seven defective photos had a peak inside the damage. Five were absent from the previous candidate list, including bottle 084, boxes 049 and 066 and bags 014 and 016. Both combined fits found bottle 084 and box 066 within the top eight. None of the correct peaks reached the alarm threshold. Bags alone contributed 43 and 41 healthy alerts to the combined models, despite good synthetic ranking on that collection. This exercise supplied complementary locations but failed to separate real defects from normal extremes reliably. It remains a diagnostic. The number of peaks, input resolution and representation differ from the position experiment, so these results do not isolate a causal benefit of neural training.
