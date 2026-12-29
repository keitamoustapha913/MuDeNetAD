# Finding a small defect in a compartment of loose material

The [patch vote](SITE_LOCAL_VOTE.md) improved the fruit compartment. It still missed damaged breakfast boxes 012, 023, 026, 033, 038 and 043. A patch can look ordinary somewhere in the photograph and unusual in its own compartment. We trained a detector on patches from the interior of each automatically discovered material.

## Why restrict the search?

The first version confused normal changes in the proportions of foods with damage. In one run it also reduced three correct logical warnings to small patches. We now compare changes in a region's average features across healthy photographs with variation among individual patches. We take the mean of these standard deviation ratios across 12 features. The more stable food region scored 0.228 and 0.238. The mixed region scored 0.373 and 0.372. We require less than 0.25 and exclude the region with individually tracked items. Only one region on breakfast boxes qualified.

## Two complementary checks

We sample every fourth healthy training photo. The existing material classifier learns to predict the region of origin from color and texture at two scales. If its mean probability for the expected material is below 0.8, we preserve the previous warning. Otherwise we compare each interior patch in two ways.

* A memory of normal patches measures squared distance to the nearest example after standardization.
* A neural network learns to distinguish healthy patches from examples with feature noise or inconsistent fine and coarse scales. We create those examples directly from normal features.

Each score is averaged over three by three grid cells. We divide by the highest response on healthy validation images, with a further margin of 2 for memory and 1.25 for the neural score. If the strongest normalized response exceeds one, we keep pixels above 35% of the peak after interpolation. Only blank predictions and warnings with the area of the full region qualify. Equal area is a proxy for an unchanged mask. A simultaneous unrelated warning might be lost. The stability cutoff, margins and outline rule were selected with feedback from benchmark failures.

## Results on 90 damaged breakfast boxes

The two runs use seeds 42 and 7. Pooled Dice includes healthy photos. The mean gives each damaged box equal weight. Both are percentages.

| Method | Pooled structural Dice | Mean structural Dice | Complete misses |
|---|---:|---:|---:|
| Incoming | 82.377 / 81.600 | 38.247 / 38.055 | 39 / 38 |
| Memory only | 84.191 / 83.233 | 40.903 / 40.652 | 36 / 35 |
| Neural only | 84.074 / 83.091 | 41.102 / 41.189 | 35 / 33 |
| Both on blank predictions | 82.367 / 81.623 | 41.611 / 41.532 | 33 / 32 |
| Both including whole-region review | 84.076 / 83.140 | 42.311 / 42.077 | 33 / 32 |

Memory alone scored slightly higher on pooled Dice. We kept both checks for their better per-photo overlap and three fewer complete misses than memory alone in each run. All seven changed photos improved per run. No logical or healthy prediction changed. The six recovered cases alone barely changed pooled Dice. Narrowing a single warning on 032 and 029 respectively accounts for most of the pooled improvement. Some new outlines remain much too large. For example, on 023 the first run predicted 4,875 pixels with 863 correct out of 1,032 annotated.

## Verification

We reused upstream predictions and learned regions, reloaded photos and trained the new models again. All five comparisons reproduced the per-photo counts. We checked class, annotation area and overlap bounds for 1,568 photographs per seed. The other four products were unchanged. This retrospective replay leaves transfer to new products unproven.

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
python -m normal_parts.site_set_route "${roots[@]}" --stable-texture
python -m unittest discover -s tests -p test_site_stable_texture.py
```
