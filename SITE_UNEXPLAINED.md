# What remains after accounting for the expected parts?

The two largest screw-bag structural errors after the [previous experiment](SITE_BORDER.md) were extra metal parts in photos 062 and 068. A component can look ordinary in isolation and still be unexpected once the usual parts have been located. In photo 068 both previous predictions were empty.

## Learning from normal bags

Only the mobile inventory route qualified. We reused the [neural segmentation of moving parts](MOBILE_RESIDUE.md). Estimates of the ends and lengths of elongated objects supply approximate training masks. The network learns to recognize these parts from brightness and texture. Matching recurring compact shapes accounts for other familiar objects. This detector still assumes two elongated landmarks and uses engineered shape checks.

After excluding these areas, we look for connected edges with more support than observed on the 60 healthy validation images. We compare two outlines around that evidence. The convex hull spans gaps, while morphological closing fills smaller gaps and tends to follow the texture more closely.

* Keep the existing warning unless both proposed areas exceed it.
* Require the closed area to be at least half the hull area. Widely scattered edges can otherwise create large false regions.
* Use the hull for empty predictions. When replacing an existing prediction, use the closed outline if its area is below three quarters of the hull area.

These area comparisons do not guarantee that the old and new masks overlap. We chose the rules after reviewing benchmark errors.

## Results

| Screw-bag structural Dice | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous | 58.73% | 56.87% |
| Fill empty predictions using projected shapes | 61.28% | 60.18% |
| Fill empty predictions using neural segmentation | 66.20% | 63.59% |
| Always take a larger neural hull | 64.42% | 59.40% |
| Require support and use the hull | 67.06% | 64.99% |
| Require support and choose the outline | **67.07%** | **65.84%** |

Mean Dice per damaged photo rose from 33.87% / 35.04% to 44.13% / 44.57%. Complete misses fell from 42 / 41 to 31 / 31 out of 82. In photo 068 the revised predictions covered 4,893 of 4,985 marked pixels, but included over 2,200 extra pixels each. Per-photo Dice deteriorated on three and four photos respectively, including 041 and 056 in both runs. Photo 062 remains the largest structural error.

No logical predictions changed. The two runs still flagged 9 / 12 of 122 healthy bags. Logical Dice stayed at 84.25% / 84.24% and combined Dice reached 83.93% / 83.92%. Both runs pass 13 of 15 pooled targets. The other four products were unchanged. This retrospective comparison does not establish generalization.

## Reproduction

Run `python -m normal_parts.site_unexplained_results` for the comparisons. The live refinement is `normal_parts.site_unexplained.inspect`. The archive contains predicted areas and overlap counts only. The selector receives predicted sizes, with no access to the annotations.

To refit the candidate models, run `python -m normal_parts.mobile_residue_check ROOT OUT_DIR 42` and repeat with 7 using the screw-bag dataset and an existing output directory. Compare the resulting per-image entries and calibration limits to the corresponding runs in `normal_parts_mobile_residue.xz`.

Both fresh refits reproduced the calibration limits and all 341 candidate records per seed, for 682 comparisons. These checks cover measured areas and intersections rather than pixelwise identity.
