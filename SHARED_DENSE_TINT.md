# Where does a faint stain end?

The [inventory recheck](SHARED_DENSE_RESIDUAL.md) left 24 / 27 damaged bags with no correct pixels. Some already had warnings in the wrong place. For example, on photo 020 the first run marked 2,260 pixels away from the damage. On 057 the second run marked 13,934 pixels around a defect covering 5,613. Adding more warnings would leave much of that error intact.

## Deciding when to replace an outline

1. Build a palette from 96 healthy training photos. It records brightness together with two color differences. The [shade classifier](normal_parts/shared_shade.py) learns to recognize artificial tints and scores groups of unusual pixels.
2. Keep the highest scoring group and check that it lies inside the usual product boundary. Use the median opening diameter from healthy photos as the border margin. Compare the color score against the maximum across the 96 training and 60 validation photos.
3. Measure local texture by comparing pixel brightness with a slightly blurred version. Multiply the color score by the mean absolute difference inside the group. Require this second score to exceed its own healthy maximum. A smooth reflection can have an unusual color without much texture.
4. Keep the earlier prediction if its intersection with the proposed outline covers at least half their union. Otherwise compare replacement outlines on the same candidates.

The color check alone erased a correct logical warning on test index 141 in both runs. Requiring texture preserved it.

## Teaching a network to draw the boundary

The [segmentation experiment](normal_parts/shared_dense_tint.py) uses 768 patches from healthy photos per run. We leave some intact and tint an oval on the others. The network sees color differences and distance from the healthy palette. It predicts the edited pixels. At evaluation we keep only connected regions touching the unusual color group.

The two training versions share patch locations, shapes, original colors, tint directions and network initialization for each seed. One changes color abruptly. In the other, the change fades toward the boundary over a randomly chosen distance of one to twelve pixels. Both use the same target masks.

The comparison also includes the existing outline rule, which closes small gaps and expands weak color groups. The combined version keeps pixels selected by either that rule or the network trained on faded edges.

## Results on 341 bags

Pairs show [seeds 42 and 7](shared_dense_tint.txt). A hit requires at least one correct pixel. The mean gives every damaged photo equal weight.

| Method | Physical hits out of 82 | Mean structural Dice | Pooled structural Dice |
|---|---:|---:|---:|
| Previous | 58 / 55 | 49.906 / 47.346% | 69.995 / 64.138% |
| Color and texture with existing outlines | 62 / 61 | 56.066 / 55.062% | 73.625 / 70.888% |
| Sharp training edges | 62 / 61 | 54.590 / 53.940% | 72.791 / 70.238% |
| Faded training edges | 62 / 61 | 55.617 / 54.562% | 73.286 / 70.618% |
| Combined outlines | 62 / 61 | 56.089 / 55.100% | 73.635 / 71.018% |

The color and texture checks account for all four and six additional hits. Fading the training edges improved the learned outlines in both runs. The existing outline rule alone still scored higher than either segmentation network alone. Combining them added only 0.010 / 0.130 pooled percentage points over that rule.

On 020 the first run now marked 707 pixels, including 609 correct pixels. On 057 the second run reduced the warning to 5,124 pixels, including 5,016 correct pixels. That tighter outline also lost 264 correctly marked pixels. On 059 both runs still covered less than half the defect.

Logical hits remained 133 / 120 of 137 and healthy alarms stayed at 1 / 2 of 122. Overall pooled Dice reached 94.880 / 94.499%. The experimental inspector still missed 20 / 21 damaged bags. The selection rules and overlap cutoff are engineered. Test errors informed development, so these results need independent validation. The main five-product inspector is unchanged.

## Reproduce

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/vision/bin/python -B \
  -m normal_parts.shared_dense_tint_report .artifacts/cross/screw_bag \
  42 shared_dense_residual_42.txt.xz 7 shared_dense_residual_7.txt.xz
```

To save the final masks, insert `--save-to /tmp` after the product directory.
Use an existing directory with unused output filenames. The [seed 42](shared_dense_tint_42.txt.xz)
and [seed 7](shared_dense_tint_7.txt.xz) archives each contain 341 masks.
