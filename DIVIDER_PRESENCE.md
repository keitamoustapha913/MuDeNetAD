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
