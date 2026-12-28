# Learning where a surface appears and disappears

In different photographs of a healthy breakfast box, a location can show dark fruit in one photo and a pale tray in another. An average of the two colors may look like neither. The [previous surface check](SITE_SURFACE_CONTRAST.md) inherited its search region from a chain of landmark, inventory and reflection checks. This experiment learns the search region directly from healthy images. The rest of the five-product detector still uses earlier stages.

## Discovering the region

We reduce each photo to one eighth of its width and height and use the minimum color channel. At each position we subtract its training mean and divide by its training standard deviation with a floor of 0.015 on the unit scale. An early unnormalized fit collapsed toward one appearance.

A neural network takes a location and its sinusoidal coordinates. It predicts two ordered means, two spreads and the probability of each appearance. Training maximizes the likelihood of healthy observations. No region coordinates, product names or real defects enter this fit. We fit each collection independently using identical code.

We measure how much the two appearances contribute to variation at each position. We threshold that map with Otsu's method and inspect the largest connected region. At least half the cells must have a gap between means greater than twice the sum of their standard deviations. If the largest region qualifies, the convex hull of all regions meeting that separation criterion supplies the search area. This can bridge gaps between disconnected surfaces. Half its inscribed radius, rounded to the sampling grid, defines the working scale. A healthy intensity histogram supplies the cutoff.

The number of modes, region selection rule, scale calculation and later outline methods are engineered. Both appearances can reflect lighting, texture or different components. The model alone does not determine what they mean.

## Predicting healthy validation images

We compared the neural model with a single Gaussian per location and with two Gaussians fitted independently at each location by 12 expectation-maximization updates. All three use the same normalized intensity units for scoring. Lower mean negative log density on healthy validation images is better. A continuous density can exceed one, so the negative logarithm can be negative.

| Product | One Gaussian | Two independent per location | Neural 42 | Neural 7 | Neural 13 |
|---|---:|---:|---:|---:|---:|
| Juice bottle | −2.8846 | −3.1199 | −2.9997 | −3.0342 | −3.0405 |
| Breakfast box | −0.9838 | −1.1247 | −1.2411 | −1.2178 | −1.2427 |
| Screw bag | −1.9493 | −2.1232 | −2.0535 | −2.0564 | −2.0685 |
| Pushpins | −2.0746 | −2.8174 | −2.6003 | −2.6261 | −2.6524 |
| Splicing connectors | −0.4930 | −0.6142 | −0.6385 | −0.6358 | −0.6340 |

The neural model improved on a single distribution for all products. Independent two-mode fits predicted healthy bottles, bags and pins better. Both two-mode approaches selected only breakfast boxes for surface inspection. The neural fits selected 62,952, 62,440 and 61,992 pixels respectively. The previous region covered 81,872 pixels.

## Does discovery follow the image when it rotates?

We rotated the reduced healthy training images by 90 degrees, refit the network and reversed the rotation on its six predicted maps. We compared the resulting region with the original region using intersection over union. This test covers discovery only.

| Start | Largest connected area only | Join all qualifying areas |
|---|---:|---:|
| 42 | 96.05% | 96.05% |
| 7 | 45.38% | 97.66% |
| 13 | 97.85% | 97.85% |

In start 7 a gap separated two qualifying pieces of 343 and 296 cells. The first version dropped the second piece. Joining them repaired the failure without changing any of the three original neural regions. We designed the correction after inspecting the rotation result, so these numbers measure a regression test. The estimated scale still changed under rotation for starts 42 and 13.

## What changed on real defects?

We fitted the same surface contrast networks with starts 42 and 7 for each discovered region. A single patch above the healthy limit generated three additional healthy alarms in run 42 and one in run 7. Each was an isolated peak. We now require another center one grid step away to exceed the same limit on the same check. Two scales at a single location cannot confirm each other.

| Measurement | Previous surface check | Learned region with agreement |
|---|---:|---:|
| Box 006 Dice (%) | 80.38 / 80.38 | 81.57 / 81.57 |
| Box 019 Dice (%) | 88.64 / 88.64 | 89.98 / 88.52 |
| Pooled box structural Dice (%) | 87.34 / 87.08 | 87.35 / 87.09 |
| Mean structural Dice per damaged box (%) | 57.65 / 55.83 | 57.68 / 55.84 |
| Additional healthy alarms | 0 / 0 | 0 / 0 |

For 006 both masks contained 11,871 pixels, including 10,780 of the 14,560 annotated pixels. On 019 both masks stayed inside the annotation, covering 1,199 and 1,164 of 1,466 pixels. The second run lost three correct pixels compared with its predecessor. The third region fit, seed 13, found 006 but missed 019 after the agreement check.

The independent two-mode control with the final joining rule selected 75,368 pixels. With the same downstream learning procedure it scored 80.27% on 006, missed 019 and avoided additional healthy alarms. Before joining separated regions, the same control scored 81.39% and 88.52% on these photos. Two small outlying pieces enlarged the convex hull. This sensitivity to region selection limits the evidence for a neural advantage.

We reused upstream counts through color prediction. The replay checked all healthy boxes and the union of previously empty box predictions. The other four products had no eligible region. Logical counts and complete miss totals stayed unchanged in the two main runs. These retrospective results include decisions guided by benchmark errors. They cannot establish generalization to new products.

## Reproduction

The first command compares healthy distributions. The second compares the original and new surface checks from the same incoming masks. The records are named `surface_combined`, `exposure_peak` and `exposure_adjacent`.

```bash
python -m normal_parts.site_exposure_check --rotate "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS"
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --surface-contrast --exposure
python -m unittest tests.test_site_exposure tests.test_site_surface_contrast
```

## Fresh five-product verification

Starting from the original photos at commit `f456a2c`, we refitted both runs with the second command above. All 15 pooled targets passed in each run. We compared the full per-photo count dictionaries for `exposure_adjacent` with the earlier replay using SHA-256 over `json.dumps(records[seed, "exposure_adjacent"], sort_keys=True).encode()`.

| Seed | Matching digest for 1,568 photos |
|---|---|
| 42 | `ea5551ecd22c6510e52ce3596b7ae9ca963d5ded14266a78fa0b5d5349631f01` |
| 7 | `d26d3d41e9027a4305ad3c9482f1a7ae5722f42f79d3234735cf379b45b4e801` |

Identical areas and intersections can come from different mask shapes. This verification covers the pixel counts on the original benchmark. It predates the subsequent change to neural pair discovery in the bridge check and the separate connector experiments.
