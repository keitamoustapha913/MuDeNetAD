# Distinguishing a dim surface from a missing end

The [edge correction](SITE_SEAM.md) left the second run just below 85% structural Dice. We revisited two errors involving dim material. In photo 045 two components appeared short. In 049 the colour detector found only part of the damage.

We integrated the [aligned surface experiment](MOBILE_WEAR.md) into the mobile route. The system learns the two usual lengths, sorts aligned views and estimates each normal silhouette from the median image. When both components look short, the system tests where the longer one would normally continue. It uses colour differences learned from the ends and the surrounding background. When both lengths look normal, a network trained on artificially darkened sections of normal components identifies missing surface detail. The model projects the affected interval back to the original photograph. The size guard and margin remain hand-selected.

| Screw-bag structural Dice | Seed 42 | Seed 7 |
|---|---:|---:|
| Before | 85.2487% | 84.9745% |
| Surface check alone | 85.2922% | 85.0322% |
| Extension check alone | 85.5935% | 85.3093% |
| Raw neural mask | 84.9239% | 84.6567% |
| Both without margin | 85.5277% | 85.2556% |
| Both with half margin | 85.6259% | 85.3530% |
| Both with full margin | **85.6368%** | **85.3667%** |

Only two predictions changed per run. In 045 correctly highlighted pixels increased from 1,042 to 1,464 and from 1,063 to 1,436. In 049 they increased from 484 to 631 and from 468 to 671. Mean structural Dice per damaged bag reached 75.30% in both runs. Six complete misses remain.

We refit both paired and surface models from healthy data. Both runs exactly matched the saved calibration values and 341 test records each. Run `python -m normal_parts.site_wear_results` for controls and all five products. The live entry point is `normal_parts.site_wear.inspect`. The [five-product audit](SITE_AUDIT.md) describes the scope of verification and remaining limitations.
