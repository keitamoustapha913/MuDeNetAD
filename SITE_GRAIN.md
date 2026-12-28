# Can the detector learn to see fine grain?

The [earlier texture check](SITE_ROUGHNESS.md) found only 2 of 102 small artificial rough patches. We tested two explanations. The averaging window might dilute small signals, or the smoothing filter might respond too strongly to ordinary edges.

## Changing the averaging width

The same 102 healthy test boxes received random brightness changes in a disk of radius 8 or 16 pixels. We recalibrated each width independently on healthy components. All entries use the neural predictor of peak texture by radial band. Each pair shows seeds 42 and 7.

| Averaging width | Radius 8 hits | Radius 16 hits |
|---|---:|---:|
| 5 | 3 / 3 | 10 / 10 |
| 9 | 11 / 12 | 18 / 18 |
| 13 | 5 / 5 | 44 / 47 |
| 17 | 2 / 2 | 89 / 88 |

Smaller windows exposed normal detail too. With the original size gate on real photos, width 5 added alarms on eleven previously clean healthy boxes in both runs. Width 9 added four and five respectively. Simply shrinking the window was insufficient.

## Predicting a hidden pixel

For each of 1,051 healthy training crops we sampled 128 neighborhoods of size 5 by 5. We hid the center and learned 24 weights by least squares to predict its color from the neighbors. The three channels share the same weights. This lets the filter respond to how pixels normally vary together. We then averaged the absolute prediction errors and trained the same neural peak predictor as before.

On 186 healthy validation crops we measured the mean absolute error per channel, excluding two pixels around each crop to avoid padding. Each comparison excludes the center from its input.

| Prediction | Seed 42 | Seed 7 |
|---|---:|---:|
| Four nearest neighbors | 1.730 | 1.730 |
| Gaussian weights on 24 neighbors | 2.262 | 2.263 |
| Learned weights on 24 neighbors | 1.362 | 1.360 |

The original smoothing check includes the center when blurring. The table uses a renormalized Gaussian for a fair comparison of hidden-pixel prediction.

## Which changes transfer?

We compared the learned filter at widths 9 and 17. The agreement mask is their pixel intersection. Both windows and the intersection recovered all 102 examples at both radii for independent brightness noise. Alone, width 9 produced alarms on two healthy boxes in each run, while width 17 and agreement produced none.

We then smoothed the same injected noise with a Gaussian of standard deviation one pixel and rescaled its standard deviation within each disk to 20 brightness levels. The original sharp noise uses the same nominal standard deviation. Component discovery runs again after each edit. Hits require at least one correct pixel and mean Dice includes misses.

| Agreement alone | Hits of 102 | Mean Dice |
|---|---:|---:|
| Independent noise, radius 8 | 102 / 102 | 85.08 / 85.17% |
| Independent noise, radius 16 | 102 / 102 | 87.83 / 87.83% |
| Smoothed noise, radius 8 | 0 / 0 | 0 / 0% |
| Smoothed noise, radius 16 | 6 / 5 | 4.36 / 3.78% |

The learned predictor excels on abrupt pixel changes. Smoothing makes these edits more predictable from their neighbors. The earlier width-17 check still found 82 and 83 large smoothed patches. We therefore preserve existing warnings and try the agreement check only on an empty prediction.

## Combining the two checks

The following challenge starts with an empty mask, runs the earlier neural texture predictor and uses the new agreement mask only when the earlier output is empty. It isolates these two stages from the rest of the inspection pipeline.

| Edit | Earlier hits | Combined hits | Earlier mean Dice | Combined mean Dice |
|---|---:|---:|---:|---:|
| Independent noise, radius 8 | 2 / 2 | 102 / 102 | 0.64 / 0.64% | 84.07 / 84.15% |
| Independent noise, radius 16 | 89 / 88 | 102 / 102 | 69.26 / 68.78% | 80.51 / 80.91% |
| Smoothed noise, radius 8 | 2 / 2 | 2 / 2 | 0.83 / 0.83% | 0.83 / 0.83% |
| Smoothed noise, radius 16 | 82 / 83 | 82 / 83 | 63.27 / 64.34% | 63.27 / 64.34% |

## Real photos and limitations

Only breakfast boxes supplied an eligible surface. We refit the two models using the previously discovered surfaces and checked every empty incoming prediction among the 275 boxes. The other photos retained their earlier counts. Width 9 alone added 266 and 267 incorrectly marked pixels on healthy box 096. Agreement preserved the preceding five-product count dictionaries exactly for both seeds. It recovered **zero additional real defects**. The second width alone gave the same real counts.

The window sizes, radial bands and fallback are engineered. Benchmark errors and artificial challenges informed the choices. These results establish sensitivity to a specific synthetic texture. They leave the small natural defects unresolved. Blind validation remains open.

## Reproduction

```bash
python -m normal_parts.site_grain_check "$BREAKFAST"
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --grain
python -m unittest tests.test_site_grain tests.test_site_roughness tests.test_site_correspond_flags tests.test_site_interior tests.test_site_exposure
```

Compare the sorted JSON count digests for `grain_agreement` and `grain_wide` against the [previous neural texture digests](SITE_ROUGHNESS.md#reproduction).

## Fresh five-product verification

A clean run at `7b2b8bf` refitted from healthy images and scored all 1,568 photographs per seed. The two sorted JSON count digests for both `grain_wide` and `grain_agreement` matched the [neural roughness digests](SITE_ROUGHNESS.md#reproduction). All twelve earlier checks listed in the [recovered scoring comparison](SITE_ROUGHNESS.md#recovered-five-product-scoring) also matched their archived counts in this fresh run. The comparison covers per-image truth, intersection and prediction counts. Different mask shapes can produce those same counts.
