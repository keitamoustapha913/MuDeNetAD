# Recovering holes and rough edges in packaging

After [checking missing component ends](SITE_ENDPOINT.md), the detector still missed entire tears along the outline of transparent packaging. In bag 015, for example, the dark area exposed by a tear looks like the dark background around the product. Both previous masks were empty.

## Learning the normal boundary

We reused the [silhouette completion experiment](STABLE_OUTLINE.md). The normal examples determine whether the product has a stable outer silhouette. Of the five collections, only screw bags passed that check. A network practices filling artificial gaps in healthy silhouettes. We compare missing areas to the largest normal gaps nearby, so a normal fold in one location does not raise the threshold everywhere. A second network trained on artificially roughened patches follows irregular edges around each gap.

An empty warning can be filled from this local evidence. To replace a nonempty warning we also require a gap above the global normal maximum, a local gap covering at least half the proposed area by pixel count and a proposed area at least as large as the earlier warning. These are engineering choices. The area test does not measure overlap with the earlier prediction.

## Screw-bag structural localization

| Method | Dice, seed 42 | Seed 7 | Complete misses out of 82 |
|---|---:|---:|---:|
| Previous | 72.55% | 71.24% | 25 / 26 |
| Fixed silhouette on blanks | 72.55% | 71.24% | 25 / 26 |
| Global limit on blanks | 73.88% | 72.65% | 21 / 22 |
| Local limits on blanks | 74.18% | 73.03% | 18 / 19 |
| Also expand the gaps | 74.99% | 73.78% | 18 / 19 |
| Follow rough edges on blanks | 75.20% | 74.04% | 18 / 19 |
| Also replace on every global alarm | 74.07% | 72.48% | 19 / 20 |
| Require support before replacing | **75.69%** | **74.51%** | **18 / 19** |

In photo 015 the revised predictions covered 1,885 and 2,052 of the 2,482 marked pixels. Across damaged photos, mean structural Dice rose from 51.46% and 51.42% to 58.59% and 58.77%. Expansion can overreach. In photo 008 both runs included more background and per-image Dice fell.

No logical or healthy predictions changed. The other four products were unchanged. The five-product pipeline still passes 13 of 15 pooled thresholds. Benchmark errors guided the design, so these results do not establish blind generalization.

## Reproduction

Run `python -m normal_parts.site_wrap_results` and `python -m unittest tests.test_site_wrap`. The live entry point is `normal_parts.site_wrap.inspect`. To regenerate candidates, use `python -m normal_parts.stable_outline_check ROOT OUT_DIR 42` and repeat with 7 for each product. The archive stores candidate areas and intersections, and the decision function receives only predicted sizes.

Both fresh screw-bag refits matched the stored calibration limits and all 341 candidate records per seed. The other four collections use archived stability checks.
