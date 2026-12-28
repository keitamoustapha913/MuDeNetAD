# How far does an unusual color extend?

Some of the largest screw-bag mistakes covered entire pieces of hardware when the visible anomaly was local. In other cases the existing color check missed the damage completely. A component warning can stop the existing unseen-color check from contributing.

We reused the [neural color classifier](COLOUR_SUPPORT.md) trained on healthy colors and artificial perturbations. The new check runs on the mobile inventory route before the radial scale check. It can replace an existing warning. The later radial check still identifies a large washer even when its rim has unusual colors.

## Two levels of evidence

1. Find the largest connected patch where the network logit exceeds 2. Require more than twice the largest such area in healthy validation photos. Both runs had a healthy maximum of 65 pixels.
2. Grow that patch through neighboring pixels where the logit exceeds zero. Close small gaps with a seven-pixel square at both stages. Leave disconnected regions out.

The first step requires strong evidence before sounding an alarm. The second includes less distinct pixels around the affected area. The color distribution comes from training. The thresholds, gap closing and order of checks are engineered.

## Paired replay on all 341 bags

Each pair shows seeds 42 and 7. The distance control selects the largest region more than 1.5 color bins from training support and uses twice its own validation maximum.

| Method | Structural Dice | Mean per damaged photo | Complete misses out of 82 |
|---|---:|---:|---:|
| [Incoming](SITE_INVENTORY_EDGES.md) | 58.332 / 60.032% | 51.105 / 49.513% | 17 / 17 |
| Color distance | 58.568 / 61.384% | 48.386 / 48.242% | 16 / 16 |
| Strong neural evidence | 61.443 / 63.104% | 55.263 / 54.450% | 15 / 15 |
| Connected neural evidence | 62.828 / 64.540% | 56.903 / 56.126% | 15 / 15 |

Both runs recovered structural cases 049 and 050. The final replay preserved logical and healthy predictions. The detector can still replace a correct warning with an unrelated color patch. It has no way to recover damage whose colors all look normal through this check alone.

We inspected test errors and explored growth thresholds and margins during development. The results are retrospective. Use the [inventory command](SITE_INVENTORY_TOTALS.md#reproduction) on screw bags omitting `--pair-review` and `--arc-texture`, with and without `--color-extent`.

Two fresh fits reproduced the final pixel totals and scores across all 341 bags. The other four products retain their preceding evaluations. All 1,173 site tests passed. The [pooled totals](SITE_INVENTORY_TOTALS.md) now clear 85% structural Dice at seed 42 only. The per-product structural target remains unmet on both screw bags and pushpins.
