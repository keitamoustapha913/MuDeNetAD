# Learning whether a divider is present

The earlier [edge model](DIVIDER_EDGES.md) located both sides of a missing wall. A hand-set brightness rule still decided whether to look for one. That rule compared each separator with 75% of the weakest observed healthy brightness. Dimming the whole photograph can make intact dividers appear absent.

## Learning from neighboring strips

The [optional presence model](divider_presence.py) reuses the discovered grid. It learns from the 372 healthy training trays by comparing each interface with strips immediately to either side. Each section is scaled relative to the median contrast across the current tray. A shared neural network sees the sorted brightness values in each section and averages the four scores. Sorting prevents it from relying on a bright peak being at one exact coordinate.

Training contrasts intact interfaces with neighboring material. The threshold is the lower of zero and the weakest normal training score. The model must also leave every validation interface intact before it replaces the previous decision. This safeguard alone does not establish that it can detect missing material. The additional controls below test that question.

The grid wrapper uses the existing object classifier output before its manual wall alarms. It combines the object mask with the neural gap mask, then runs the existing appearance and damage checks. The original implementation still computes an unused brightness warning. It has no influence on the combined proposal when the learned model is active. The lattice discovery, neighboring-strip construction and calibration policy remain engineered.

## Controls

In the [presence check](divider_presence_check.py), the ordered-input network flagged a gap in an intact interface on logical image 084 at both seeds. It also missed the gap on 062 at seed 42. The sorted-input network agreed with the original 18 divider decisions on 13 trays. It raised no other gap warning across the 310 test photographs. The resulting isolated outlines matched the earlier edge model counts. The test error on 084 motivated the change, so this is a retrospective measurement.

For the synthetic test, substitute the profile from either adjacent strip for each of the 22 visible interfaces in turn on 69 validation photographs. The 3,036 trials reuse the same images and the same type of negative example seen in training. Each trial measures whether the substituted interface was recognized. It does not evaluate how well the system can find arbitrary industrial defects.

Both seeds found all 3,036 substitutions at full, three-quarter and half brightness. At half brightness the old rule flagged all 69 intact validation trays and the learned model flagged none. The [raw counts](divider_presence_results.txt) list intact trays flagged by the old and learned checks, followed by substitutions detected and attempted.

We also [dimmed all 310 test photographs](divider_gain_results.txt) and compared separator warnings with the original rule on unaltered photographs. At three-quarter brightness every method kept all decisions. At half brightness the absolute rule added 6,412 warnings across 310 trays. Both neural fits preserved the original 18 warnings without adding any. A simple relative threshold did equally well. This supports measuring brightness relative to the tray. It gives no evidence that the neural network alone improves robustness or that full-pipeline Dice increased.

## Reproduction

Use the paths from [the inventory setup](LIVE_INVENTORY.md). The last command evaluates this replacement in the original scene pipeline without the optional material reviews.

```bash
python -B -m divider_presence_check "${roots[@]}"
python -B -m divider_gain_check "${roots[3]}"
python -B -m divider_presence 42 "${roots[@]}"
```

## Full scene measurements on pushpins

The [targeted evaluation](divider_live.py) fits healthy landmarks for all five collections, then fits the full scene for the requested collection. It replaces the fixed divider alarm and outline with the learned presence and edge models. The other scene stages still run. The comparison uses the [previously reconstructed baseline](FIVE_PRODUCT_PROGRESS.md) and fresh measurements with the replacement. It excludes the separate grid discovery experiment.

| Seed 42 on 310 photos | Previous replay | Fresh replacement |
|---|---:|---:|
| Pooled logical Dice | 94.16% | 94.29% |
| Mean logical Dice on 91 logical photos | 87.06% | 89.35% |
| Pooled structural Dice | 85.16% | 85.16% |
| Pooled combined Dice | 94.02% | 94.15% |
| Mean combined Dice on 172 defective photos | 84.04% | 85.25% |

The [per-photo measurements](divider_live_42.txt) contain the key, annotated area, previous overlap and predicted area, then fresh overlap and predicted area. All 138 healthy trays stayed clear. Counts changed only on 13 logical photos. Eleven outlines improved. Photo 064 went from 34.26% to 86.49%. Two outlines worsened. Photo 063 went from 82.90% to 82.22% and photo 067 from 87.75% to 78.19%. The outcome is retrospective and covers one product.

Use the same ordered roots as above. The first command summarizes the archive. The second refits the new model and checks every fresh count against it. Index 3 chooses the collection for measurement only.

```bash
python -B -m divider_live 42
python -B -m divider_live 42 --index 3 --verify "${roots[@]}"
```

### Second full tray fit

The [seed 7 measurements](divider_live_7.txt) cover all 310 trays. The same 13 logical counts changed, with improvements on the same eleven photos. Photo 063 fell from 82.90% to 81.37% and 067 from 87.75% to 78.44%. The 138 healthy trays stayed clear. Structural counts did not change. Use `python -B -m divider_live 7` for the summary, or append `--index 3 --verify "${roots[@]}"` for a fresh fit.

| Seed 7 | Previous replay | Fresh replacement |
|---|---:|---:|
| Pooled logical Dice | 94.23% | 94.36% |
| Mean logical Dice | 87.41% | 89.65% |
| Pooled structural Dice | 85.36% | 85.36% |
| Pooled combined Dice | 94.09% | 94.22% |
| Mean combined Dice per defective photo | 84.34% | 85.52% |
