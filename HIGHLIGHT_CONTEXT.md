# Learning where a reflection is expected

A metal pin and a smooth tray can both show a continuous bright line. The [nine-row classifier](GLINT.md) learned to recognize the line, yet its first pair of networks produced six new false alarms on good pushpin trays. The existing [reflection check](LUSTER.md) avoided those alarms with a manually chosen brightness contrast rule. I investigated whether examples from normal images could replace that decision.

## Learning from the locations that fool the detector

For each product, the existing profile networks learn from normal images and synthetic highlights. We use the same search for all products. Each reflection candidate receives a description of its surroundings. We sample an 11 by 11 grid in a 41 by 41 window and calculate channel averages, channel standard deviations, brightness percentiles and differences between adjacent percentiles.

A small classifier learns to tell two sets of normal locations apart.

- Random image locations provide examples of what the product generally looks like.
- Locations that strongly activate the reflection detector show where the detector can be fooled on a good product.

The first version sampled 128 natural brightness peaks per image as negatives. The second version collected the strongest window from each normal training image with positive evidence. We drew 16 examples with replacement from within that window, favoring points with larger scores. We draw an equal number of random locations in each version. The two versions therefore differ in both sampling and sample count.

At inference, the original reflection proposal must first exceed the maximum normal validation score. The two context classifiers then score its surroundings, weighting each point by the original evidence. Both scores must favor the random-location class. This asks whether the proposed highlight is in a setting where normal images seldom trigger that detector. It does not estimate the probability of a real defect.

## Why check a second pair?

The first pair learned to reject three false alarms on good pushpin trays. It also accepted a connector proposal covering 5,368 pixels, only 131 of which were marked as defective. Raising the logit cutoff to log(4) eliminated the oversized warning but lost breakfast box 006 with the second pair.

| Context examples and cutoff | Profile starts | Structural Dice | Complete physical misses | Good photos with alarms |
|---|---|---:|---:|---:|
| Uniform brightness peaks, zero | 42 and 7 | 86.283% | 53 | 15 |
| Uniform brightness peaks, zero | 13 and 31 | 86.405% | 53 | 14 |
| Strongest window, zero | 42 and 7 | 86.683% | 53 | 12 |
| Strongest window, zero | 13 and 31 | 86.771% | 54 | 12 |
| Strongest window, log(4) | 42 and 7 | 86.778% | 54 | 12 |
| Strongest window, log(4) | 13 and 31 | 86.650% | 55 | 12 |

These comparisons use the fresh screw-bag group. They show why even a lower miss count can conceal inaccurate outlines. This stage uses archived candidate coverage after checking the refitted calibration. The subsequent paired check runs on all images.

The paired decision requires two independent fits of the full reflection and context stage to propose overlapping regions using the zero cutoff. The first pair supplies the outline. The second confirms the location. The old contrast rule is skipped. The context classifier learns its decision, but peak extraction, feature selection, window size, the agreement policy and color-based outline still involve manual choices. Reviewing these failures influenced the experiment.

## Repeat with fresh starts

We ran the paired decision on every test photograph, then kept existing predictions from the preceding stages. Starts 42, 7, 13 and 31 reproduced the previous saved pixel counts across the 1,568 photographs. That is a match in counts and does not by itself prove identical masks. The two recovered breakfast boxes remained the only changes to otherwise empty predictions.

With starts 1042, 1007, 1013 and 1031 the paired decision lost both recoveries. On the fresh screw-bag group, structural Dice fell from 86.778% to 86.614%, and the mean per damaged photo from 67.220% to 66.964%. All 15 pooled goals still passed. Neither run added a good-photo alarm. One of the breakfast-box profile cutoffs rose from 376.16 to 666.73, while the other fell from 319.76 to 143.43. These results motivated testing the order of calibration and context filtering.

## Reproduction

The experimental class is `normal_parts.highlight_context.ContextInspector`. It replaces only the last reflection check. The first two commands use the archived results. The remaining commands run the tests and regenerate the measurements. The candidate-only comparison depends on the archived Luster coverage. The paired refit evaluates all photographs directly.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.highlight_context_results
python -m normal_parts.paired_context_results
python -m unittest tests.test_highlight_context tests.test_luster tests.test_glint
out=$(mktemp -d)
set -- .artifacts/cross/breakfast_box .artifacts/five/splicing_connectors ~/Downloads/juice_bottle .artifacts/five/pushpins .artifacts/cross/screw_bag
python -m normal_parts.highlight_context_check "$out/uniform" "$@"
python -m normal_parts.highlight_context_check "$out/hard" --hard "$@"
python -m normal_parts.highlight_context_results "$out/uniform" "$out/hard"
python -m normal_parts.paired_context_check "$out/pairs" "$@"
python -m normal_parts.paired_context_results "$out/pairs"
```
