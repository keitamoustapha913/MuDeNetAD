# Finding damage on automatically located components

The [previous breakfast box detector](SITE_REGION_DEPTH.md) checked component counts and coverage. It could miss a cut or a damaged patch when the component still occupied the expected space. On the first run, all 49 complete structural misses had empty predictions. Many were small surface changes.

## How the network learns

The optional `--scuff` check runs on the shared region inventory route. The existing detector supplies component centers and a scale from healthy images. The 351 training boxes yielded 1,053 crops. We resized each to 96 × 96 pixels and made a copy with a small irregular patch of altered brightness, color and texture. The training task compares original and altered pixels sampled at the same locations.

A neural classifier uses 36 measurements, including [multiscale texture](normal_parts/site_ragged_edge.py), local color and differences from nearby pixels. At inspection, it checks reliable component centers only when the earlier stages produced no warning. We smooth the scores, search inside a central disk, and return the connected region nearest an unusually strong peak. The radius, synthetic edit distribution, score cutoffs and connection rules are engineered. We tried several thresholds with benchmark feedback.

## Why calibration matters

Healthy stems and highlights sometimes resemble damage. We require landmark confidence at least as high as the weakest accepted validation center. The response must exceed both the highest peak on healthy validation crops and the 99.5th percentile of training peaks. The resulting limits were 5.094 and 5.665. Validation alone produced six healthy alarms at seed 42. The extra training check removed them at the cost of three correctly localized defective photos. It had no effect at seed 7.

| Breakfast box measure | Seed 42 before → after | Seed 7 before → after |
|---|---:|---:|
| Pooled structural Dice | 87.499 → 87.531% | 86.533 → 86.708% |
| Mean structural Dice per damaged photo | 35.140 → 40.832% | 32.774 → 37.478% |
| Complete structural misses out of 90 | 49 → 40 | 52 → 44 |
| Healthy alarms out of 102 | 0 → 0 | 0 → 0 |

Both fits recovered 046, 047, 059, 072 and 073. Seed 42 also recovered 044, 064, 067 and 068. Seed 7 also recovered 036, 060 and 062. On 033 and 034 the first run highlighted an unrelated region. Both still count as misses. No logical prediction changed.

We refit the classifier on the existing discovered landmarks. Both sets of weights matched the exploratory fits exactly. All 275 replayed masks per seed matched the prototype. The other four products retain the [preceding checkpoint](SITE_COLOR_REACH.md) counts. A fresh five-product evaluation started before this optional check was added. These results remain retrospective.

See the [shared command and raw pixel counts](SITE_INVENTORY_TOTALS.md). Omit `--scuff` for the preceding comparison.
