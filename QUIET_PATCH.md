# Can texture loss tell us how far a defect extends?

A smooth object covered some food in breakfast box 004. The detector marked
46,720 pixels in run A, including all 13,863 pixels of the object. A neural
network trained on simulated texture loss cut the warning to 14,980 pixels
and retained 12,800 correct pixels. Dice rose from 45.8% to 88.8%.
The second network's candidate scored 82.3%.

**Keep the existing detector.** The same approach often outlined only part of
a missing component. A smaller warning can discard useful evidence even
when it accurately locates a change in texture.

## Why look at outlines?

Each damaged photograph contributes one minus its Dice to the total loss.
A complete miss costs one. On other photographs, dividing missed pixels and
extra pixels separately by the sum of predicted and marked areas partitions
the remaining loss exactly. In both runs, 48 complete misses explain about
36% of that loss. Inaccurate outlines explain the rest.

## Experiment

For each product we used every fourth normal training image in filename order.
We measured brightness and contrast in 33-pixel windows and learned their
typical values and variation at each location. A small neural network
distinguished normal observations from simulated patches retaining 25–65%
of contrast and 45–95% of brightness. The same procedure ran on all five
products with separate fits for each product and seed.

For every existing warning of at least 10,000 pixels, we proposed a padded
outline around the largest connected region of high network scores.
We required a smaller outline and a score above every normal validation photo.
The first score measured region area. The second multiplied it by the region's
share of all responding locations and the average percentile of expected
contrast there. We also recorded the fraction of contrast retained for analysis.
The evaluator used annotations only to measure predictions. Test failures
informed the design, including the choice of texture features.

| Rule | Run | Changed / eligible | Pooled logical Dice | Pooled structural Dice | Pooled combined Dice | Mean structural Dice |
|---|---|---:|---:|---:|---:|---:|
| Existing detector | A | 0 / 415 | 92.14% | 86.25% | 91.65% | 69.41% |
| Area | A | 96 / 415 | 83.44% | 85.07% | 83.71% | 68.90% |
| Weighted area | A | 85 / 415 | 84.00% | 85.81% | 84.29% | 69.06% |
| Existing detector | B | 0 / 419 | 92.16% | 86.62% | 91.61% | 68.83% |
| Area | B | 94 / 419 | 84.32% | 85.73% | 84.47% | 68.39% |
| Weighted area | B | 82 / 419 | 84.61% | 86.91% | 84.85% | 68.62% |

Weighted area improved only 6 of 85 changed outlines in A and 11 of 82 in B.
It introduced one logical and one physical miss in each run.
The next experiment should test whether a model can distinguish covering a
small patch from removing a whole component using both kinds of simulation.
The current input features do not represent the extent of the original warning.

## Reproduce

Run `python -m normal_parts.quiet_results` from the repository root to
replay both rules on the saved counts. To train again with the five image
directories as shell arguments, use the following commands. The last
command replaces the compressed experiment record.

```bash
work=$(mktemp -d)
python -m normal_parts.quiet_results --baseline > "$work/rows.json"
for root in "$@"; do
    python -m normal_parts.quiet_check "$root" "$work/rows.json" "$work"
done
python -m normal_parts.quiet_results "$work"
```
