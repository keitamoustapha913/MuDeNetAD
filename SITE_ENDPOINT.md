# Revisiting a warning when a component end is missing

The [previous detector](SITE_METAL.md) highlighted 1,629 and 1,605 pixels in screw-bag photo 024. Neither warning touched any of the 1,448 marked pixels. Searching only photos with no prediction could never recover this defect.

The [normal endpoint model](MOBILE_TIP.md) measures lengths along neural segmentation masks. A separate detector locates the distinctive ends. When an end is farther from a landmark than in the healthy validation images, the model checks the length of the other component and how much of the suspect part appears to be missing. It ranks the two ends and projects the expected footprint from the normal examples.

We now allow an existing warning to be replaced under two conditions.

1. Its area fits within the projected end area enlarged by the ratio of normal length tolerance to the learned half-length. The two fits learned tolerances of 4.05 and 4 pixels and half-lengths of 16 pixels.
2. There is no independent unusual-color region in the photo. The color check compares pixels to the frequently observed colors of healthy examples.

An unrelated color change could suppress a legitimate replacement. Both safeguards are designed rules. The model still assumes two elongated components.

## What changed on screw bags

| Replacement rule | Structural Dice, seed 42 | Seed 7 |
|---|---:|---:|
| Fill blanks only | 69.87% | 68.94% |
| Replace every eligible warning | 67.22% | 68.26% |
| Size protection alone | 71.86% | 71.24% |
| Color protection alone | 67.85% | 68.17% |
| Both safeguards, highlight both ends | 71.24% | 70.00% |
| Both safeguards, rank the ends | **72.55%** | **71.24%** |

The simpler central brightness comparison tied the neural ranking on the four changed photographs in both runs. These results do not establish a benefit from neural ranking over that comparison.

Photos 024, 026, 030 and 037 improved in both runs. Complete structural misses fell from 29 to 25 and 26 out of 82. Mean structural Dice per damaged photo rose to 51.46% and 51.42%. No logical or healthy predictions changed. The other four categories stayed unchanged. Test feedback informed development and 13 of 15 pooled targets pass.

## Reproduction

Run `python -m normal_parts.site_endpoint_results` and `python -m unittest tests.test_site_endpoint`. For fresh endpoint candidates, run `python -m normal_parts.mobile_tip_check ROOT OUT_DIR 42` and repeat with 7. The color check uses the quarter-threshold masks from `ColorCore`.

The live entry point `normal_parts.site_endpoint.inspect_mobile` accepts the masks from the border stage. It shares a single mobile segmentation fit across the unexplained texture, aligned appearance and endpoint checks. Use `normal_parts.site_endpoint.inspect` for only the endpoint correction after the aligned appearance stage.

Both endpoint refits matched the calibration limit and all 341 candidate records per seed. The shared color refit matched all 341 records and the validation thresholds. We tested the shared fit wiring separately using simulated outputs.
