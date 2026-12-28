# Is the wire actually connected?

A loose wire can end close enough to the correct opening to look connected. In healthy examples, a small area inside the housing looks different when the wire is present. We use that difference to check the connection.

The earlier geometry check locates two supports and estimates repeated positions. On each side, the position nearest the visible wire tip supplies a likely occupied example. The other positions supply examples of empty openings. Averaging the color differences over healthy photos reveals a 290-pixel window. A small neural classifier learns to distinguish occupied and empty windows from color measurements. It tries 25 nearby alignments before raising a warning below both zero and the lowest healthy validation score on that side.

## What changed on 85 damaged connectors?

Each pair shows seeds 42 and 7. The replay reused earlier predictions and evaluated the new check where the earlier mask was empty.

| Check | Pooled structural Dice (%) | Mean per photo (%) |
|---|---:|---:|
| Previous | 87.54 / 86.86 | 64.35 / 65.06 |
| Window alone | 87.53 / 86.82 | 66.40 / 66.03 |
| Include distance to visible wire | 87.62 / 86.87 | 67.45 / 66.64 |
| Also reject unusually tilted supports | 87.69 / 86.95 | 67.45 / 66.64 |

The first run recovered photos 024, 026, 028 and 032. The second recovered 024 and 032. It already marked part of the damage in 026 and 028. Rejecting angles outside the healthy range avoided 452 misplaced pixels on 037, which remains missed. No logical or healthy predictions changed.

The window location is learned. The geometry assumptions, nearest-tip rule and outline construction are engineered. This check leaves existing outlines alone, including incomplete ones. Test errors informed development, so the results need independent validation.

## Completing a partial warning

The earlier check skipped every photo with an existing warning. On some detached ends a separate detector already marked the exposed wire. That prevented the learned window from adding the missing part inside the opening.

The fourth output, `contact_supported`, keeps the earlier outline and adds just the learned window if the classifier reports an empty opening at a reliable angle. The existing warning must fit within the area of one exterior crop and more than half its pixels must fall in that opening's exterior crop. This spatial rule is engineered. It prevents a distant mark or a warning along the entire wire from triggering completion. For example, adding the window indiscriminately on 039 would have lowered seed 42 Dice from 69.05% to 39.95%.

| Seed | Photos improved | Pooled structural Dice (%) | Mean per damaged connector (%) |
|---|---|---:|---:|
| 42 | 027, 029, 031 | 87.69 → 87.73 | 67.45 → 67.96 |
| 7 | 026, 027, 028, 029, 031 | 86.95 → 87.01 | 66.64 → 67.62 |

All changed outlines improved. On 026 in seed 7 the earlier mask covered 151 of 436 defective pixels. Adding the window raised that to 331, with 190 false positive pixels in the final outline. Dice rose from 49.11% to 69.17%. Complete misses stayed at 10 and 9 of 85. Healthy and logical counts were unchanged.

This comparison reused earlier per-photo counts. For eligible existing warnings where the connection check fired, we checked the reconstructed or cached masks against the previous pixel and overlap counts before scoring the union. Only connectors activated this stage. This is a retrospective replay, pending a fresh fit of the complete pipeline.

## Learning which warning belongs to an opening

The fifth output, `contact_learned`, replaces the area cap and majority vote for completing a warning. A small neural network sees the warning's location, spread and closest approach along and across the wire, relative to spacing between openings. The fourth output retains both original rules for comparison. If no examples are available, the learned output leaves existing warnings alone.

On each healthy training photo we extract the visible span from both ends. We sample a short piece at the tip as a warning needing completion. Four alternatives teach the network when to stop. We move the tip sideways by one opening, take a piece farther along the wire, use the whole span, or include the learned window in the tip warning. Without the last alternative, the network expanded two already covered warnings in each run. Dice fell from 73.86% to 73.68% on 025 and from 56.74% to 55.37% on 030.

With all four alternatives, the learned check matched the previous outlines for both runs. We refit the contact stage, screened all 312 connector photos for empty-window predictions and reconstructed the earlier masks for every existing warning where the check could fire. We verified those masks against their recorded areas and overlap counts. Three completions in seed 42 and five in seed 7 survived. The other four products had no eligible bridge model, so we retained their previous counts.

We also generated 600 synthetic warnings from the 60 healthy validation images, using sampling seed 17 in both runs. These are related examples from the same photos. The result measures the completion decision in isolation.

| Training seed | Tips identified | Shifted tips accepted | Middle pieces accepted | Whole spans accepted | Completed tips accepted |
|---|---:|---:|---:|---:|---:|
| 42 | 114/120 | 0/120 | 0/120 | 0/120 | 0/120 |
| 7 | 115/120 | 0/120 | 0/120 | 0/120 | 0/120 |

For a fitted `Contact` instance named `model` and the healthy validation images `val`, reproduce the five counts in column order with the following code.

```python
import numpy as np
import torch
from normal_parts.site_contact import examples, supports

spans = []
for image in val:
    supports(image, model.bridge, spans)
region = model.net[-1]
window = np.argwhere(region)[:, ::-1] - [region.shape[1], region.shape[0] // 2]
features = np.stack([x for x, _ in examples(spans, 17, window)])
with torch.no_grad():
    print((model.gate(torch.Tensor(features)) > 0).reshape(-1, 5).sum(0))
```

The training examples still encode which relationships we expect. The detector also relies on engineered span extraction and geometric alignment. This experiment replaces one decision while keeping benchmark performance unchanged. It does not establish transfer to new products.

## Reproduce

Run the following from the repository root with the five dataset paths set. The full command refits earlier stages too.

```sh
python -m unittest tests.test_site_contact
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --contact
```
