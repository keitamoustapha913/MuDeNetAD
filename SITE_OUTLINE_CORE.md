# Keeping a tear warning near the missing material

On screw bag 001, one deep opening touched a shallow strip of apparent background along the side. The [outline check](SITE_RADIAL_SCALE.md) selected the entire connected region. The [incoming detector](SITE_CONDITIONAL_WAVE.md) therefore marked 2,979 pixels for a 1,258-pixel annotation.

The optional `--outline-core` check measures the deepest apparent loss in each healthy validation photo. The median of those maxima was 1.5624 in the reduced distance field. Keep the existing warning within a tenth of the scoring window width (six image pixels here) of losses exceeding that typical peak. Preserve warnings with no deep core and warnings replaced by subsequent component checks. The margin is engineered. Neither the calibration nor the outline fit takes defect labels.

## Paired replay

We refit the statistical silhouette and its calibration on healthy photos for each run. We checked the regenerated outline masks against the saved in-memory stage predictions wherever the incoming radial check was empty. We applied the refinement to unchanged outline predictions in the 341-photo replay. The other detector stages were reused. We repeated the healthy foreground stability check across all five products. Only screw bags qualified for the outline model. This is a retrospective comparison on the same benchmark.

| Seed | Method | Structural Dice | Mean per damaged photo | Combined Dice |
|---|---|---:|---:|---:|
| 42 | Incoming | 77.285% | 68.682% | 88.761% |
| 42 | Trimmed | 77.904% | 69.371% | 88.779% |
| 7 | Incoming | 78.139% | 69.144% | 90.025% |
| 7 | Trimmed | 78.769% | 69.833% | 90.042% |

Both runs removed 4,369 false positives and lost 1,271 correct pixels. Seven photos improved and three worsened (007, 009 and 012). Photo 001 lost 1,762 false positives with no lost overlap. Excluding that photo entirely, structural Dice still rose from 77.747% to 77.909% and from 78.609% to 78.782%. Healthy and logical predictions stayed unchanged. Six damaged photos still had zero overlap in each run.

We explored several fixed depth cutoffs and margins. A seven-pixel margin gave 77.926% pooled at seed 42 but lower mean per photo (69.308%). Using the masked neural estimate for trimming at six pixels gave 77.684% and 78.601%. The statistical estimate performed better here. Test feedback informed these comparisons.

Separately, a paired classifier trained on healthy shaft interiors scored above 90% on a held-out subset of healthy pairs in one configuration but reversed the correct direction on all four ambiguous damaged examples. Using cropped internal threads as simulated cuts also gave inconsistent directions. The detector still marks both possible attachment sites in those cases.

Use the [shared inventory command](SITE_INVENTORY_TOTALS.md#reproduction) with and without `--outline-core` for the comparison. Run `python -m unittest tests.test_site_inventory_outline` for the calibration and fallback checks.
