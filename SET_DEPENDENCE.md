# Learning which parts compensate for each other and which parts match

The [inventory classifier](INVENTORY_SURFACE.md) starts from a proposed count and a clustering. This experiment asks whether one objective can discover two types of relationships from unordered sets of crops. One feature should have a stable total across a photograph even when individual items differ. Another should agree within the photograph and change across photographs.

## How the network learns

We use the existing normal-image landmark detector to choose a set of centers. It supplies the number of candidate parts and one spare peak. We omit the spare. The median nearest-neighbor distance across the fitting subset determines the crop diameter. A shared network sees color and texture summaries at three scales. It receives no product names, absolute positions, ordering, type labels or required inventory. We fit new weights per collection with the same code and settings.

For each output, center scores on their grand mean. Average the product of scores at distinct positions in the same photograph and divide by the average squared centered score. Call this value R. For a set of n items the first objective maximizes −(n−1)R. A perfectly constant sum with varying individual scores gives 1. The second maximizes R. Identical item scores within each photo with variation between photos give 1. We also reward variance to discourage constant outputs. These two objectives, the binary outputs and the input summaries are engineered.

Every fifth training photograph is excluded from fitting the relationship network. The landmark stage used the whole normal training collection. This is a holdout for relationship learning only. The control fits an identical network after randomly regrouping the same training crops. A second check regroups the held crops during inference. Neither control removes shared lighting or the possibility of overlapping crops.

## Results across two landmark seeds and two network seeds

Ranges span four fits on the same photographs. Count agreement is the frequency of the most common count after splitting the first output at 0.5. Matching means every item falls on the same side of 0.5 for the second output. A constant classifier can pass the latter check, so variation and the regrouped controls matter.

| Collection | Candidate items | Most frequent count agreement | Matching sets | Stable total score | Matching score |
|---|---:|---:|---:|---:|---:|
| Bottle | 2 | 67/67 | 67/67 | 1.000 | 0.996–1.000 |
| Breakfast | 3 | 71/71 | 33–40/71 | 0.999 | 0.333–0.432 |
| Bag | 2 | 42–45/72 | 50–59/72 | 0.187–0.273 | 0.322–0.449 |
| Pushpins | 15 | 22–40/75 | 0/75 | 0.741–0.823 | 0.138–0.256 |
| Connectors | 2 | 71–72/72 | 72/72 | 0.990–0.995 | 1.000 |

All four breakfast fits discovered a two-to-one split, with the binary labels reversed in some runs. Fitting on regrouped crops reduced its best held stable total score to 0.131. For connectors the best regrouped-training matching score was 0.004. These checks show that grouping information matters. They cannot establish semantic identity or defect localization.

For screw bags both scores exceeded 0.90 during fitting but neither reached 0.45 on held photographs. Only two candidate peaks represent each bag. The experiment has no evidence that these peaks cover the full inventory. For pushpins the stable total of continuous scores did not reliably translate into a fixed number of binary labels.

## Reproduction

After [paired live evaluation](PAIRED_LIVE.md) prepares all five landmark arrays, run `python -B -m set_dependence_check DIRECTORY` on each checkpoint directory. The input and source signatures and array checksums are verified before using the coordinates. See the [seed 7](set_dependence_results.txt) and [seed 42](set_dependence_42_results.txt) landmark runs. Both include training, held, regrouped-training and regrouped-inference measurements.
