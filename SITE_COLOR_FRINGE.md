# Following a faint continuation beside an extra part

After the [compartment review](SITE_CONSTRAINED_BREAK.md), the largest pushpin error in both runs was structural photo 049. A yellow object lay along a wall of the tray. Its reflection was included in the annotation. The neural shape check found the object but left much of the fainter region out.

## Separating color from brightness

The existing classifier compares the remaining shape with healthy shapes after subtracting a matching component. For an accepted extra object, subtract each pixel's average intensity from its three channels and take the median color vector inside the detected core. Project surrounding colors onto this vector. A response of one matches the original color strength.

Grow through connected pixels above one fifth of that strength. Protect the matched component. Keep the existing outline if growth adds no more than its one-pixel border or adds as many pixels as the original core. The first condition skips small edge changes. The second limits leakage into the background. The projection, threshold and growth bounds are engineered.

## Results on 310 pushpin photos per seed

| Method | Structural Dice | Mean per damaged photo |
|---|---:|---:|
| Previous | 85.059 / 85.415% | 78.402 / 79.122% |
| Protect all material outside the core, no size checks | 85.750 / 85.526% | 78.653 / 79.164% |
| Protect the matched component, no size checks | 85.693 / 86.027% | 78.624 / 79.335% |
| Also bound growth | 85.754 / 86.098% | 78.661 / 79.376% |

Only 049 changed with the final settings. Of 1,207 annotated pixels, correct coverage rose from 710 to 1,109 in seed 42 and from 728 to 1,113 in seed 7. The predictions grew to 1,177 and 1,179 pixels. Healthy and logical warnings stayed the same. Both runs still completely missed three damaged trays.

Refitting the neural shape classifier on the existing upstream models reproduced the prototype masks. Removing each of the 219 healthy or structurally damaged photos in turn left minimum pooled scores of 85.336% and 85.699%. These are sensitivity checks on the same benchmark. The gain comes from one example and its annotation convention. A different inspection task may exclude reflections.

Run the [inventory command](SITE_INVENTORY_TOTALS.md#reproduction) on pushpins with and without `--color-fringe`, keeping `--extra-shape` enabled.

## Fresh verification

Starting from the original photos reproduced all aggregate pixel counts at both seeds. The first job printed seed 42 results and was terminated before reporting seed 7. A separate seed 7 job printed both the metrics and the final counts before exiting with status 143. The printed results agree with the paired replay. Neither job recorded a clean process exit.

A subsequent two-seed run completed with exit status zero and reproduced both sets of aggregate results. Its [620 per-photo records](site_color_fringe_counts.csv) now supply the pushpin portion of the shared inventory audit.
