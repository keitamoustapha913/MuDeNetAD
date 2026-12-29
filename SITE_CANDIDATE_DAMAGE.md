# When damage looks like an inventory error

The [five-product audit](SITE_MOTION_SWAP.md) found that just ten photos contributed 97.9% and 89.5% of the excess structural pixels on screw bags. In the first run, six damaged bags appeared to be missing a compact part and three appeared to have an incorrect mix. In the second run, six looked incomplete, three looked incorrectly mixed and two triggered the elongated-part check. Each prediction covered 121,891 or 139,032 pixels.

A local defect can make an expected object unrecognizable. We investigated whether visible evidence of local damage could explain a count warning before marking the entire enclosure.

## Learning on healthy parts

The [local detector](normal_parts/site_candidate_damage.py) takes the existing template search results and resizes each color crop to 24 by 24 pixels. The highest-ranked candidates up to the learned count serve as provisional healthy objects. Lower ranks supply negative examples. The count was four and the search returned ten candidates per bag.

We simulate local erasure, discoloration and occlusion. A shared convolutional encoder predicts both the presence of damage and its location. For the first network we average classification scores and restore the masks from four quarter turns. A second fit uses the median appearance of healthy parts to constrain erasures and recoloring. It also learns additions near the center. This second check only narrows broad warnings. Each classifier must beat its maximum score on healthy validation candidates and zero. We leave small prior predictions alone.

Two existing techniques provide complementary evidence.

- The [color density model](normal_parts/site_color_density.py) estimates color frequency from healthy photos. Require a stronger concentration than healthy validation at all three log-count thresholds of 1, 2 and 3. Use the middle outline on blank predictions or when the prior covers more than ten times its area. The three peaks need not coincide.
- The [angular gap model](SITE_ARC_GAP.md) learns breaks in a bright band around compact parts. We compare neural confidence, brightness contrast and their product on blank or broad warnings. Only candidates above the original presence threshold qualify. All three comparisons use the neural outline.

## Screw-bag comparison

Pairs show seeds 42 and 7. The first four alternatives and the color check each start from the original prediction. The remaining rows accumulate checks, except that the last three compare alternate decisions on the same incoming masks.

| Method | Pooled structural Dice |
|---|---:|
| Original inventory and length warnings | 1.438 / 2.529% |
| Single view, four candidates | 2.573 / 2.362% |
| Rotation average, ten candidates | 2.773 / 3.095% |
| Rotation average, four candidates | 2.566 / 3.111% |
| Color alone | 2.853 / 3.330% |
| Color followed by four-candidate rotation average | 4.272 / 3.855% |
| Also use the median appearance check | 5.997 / 4.294% |
| Add neural gap decision | 6.063 / 4.889% |
| Add contrast gap decision | 6.063 / 4.889% |
| Add joint gap decision | 7.700 / 4.888% |

Checking all ten candidates lowered logical Dice from 80.299 / 85.074% to 79.315 / 84.109%. The neural gap decision alone also dropped the first logical score below 80%. We retained the joint gap decision with the learned candidate count. This choice used benchmark feedback.

| Measurement | Before | After |
|---|---:|---:|
| Mean Dice per damaged bag | 2.182 / 3.610% | 19.198 / 20.139% |
| Complete misses out of 82 damaged bags | 67 / 64 | 53 / 48 |
| Structural predictions over 50,000 pixels | 9 / 11 | 2 / 6 |
| Excess structural pixels including healthy alarms | 1,118,845 / 1,540,955 | 277,104 / 860,140 |
| Combined Dice | 73.228 / 76.049% | 77.932 / 79.562% |

Each run improved Dice on 21 damaged bags and reduced it on none. The 122 healthy and 137 logical records retained their previous predicted areas and overlaps. Large warnings persist on 017 and 037 at both seeds. On 017 the closest candidate is 41 pixels from the defect center, outside the half-width of the crop. Improving the local classifier cannot by itself guarantee coverage.

## Five-product replay

| Pooled Dice | Before | After |
|---|---:|---:|
| Logical | 87.001 / 87.616% | 87.001 / 87.616% |
| Structural | 39.755 / 35.030% | 46.143 / 38.820% |
| Combined | 80.824 / 80.360% | 82.292 / 81.494% |

Only bags qualified for the mobile branch. The other four products retained their previous records. We repeated training of the local, color and angular models with the same healthy images and cached candidate detections. The count records matched the exploratory replay. We checked all 1,568 annotation areas and classes per seed and independently aggregated the chosen records. The remaining structural misses number 247 and 238. These retrospective results do not replace the stronger hybrid system.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
python -m normal_parts.site_set_edit_check "${roots[2]}" --damage
python -m normal_parts.site_set_route "${roots[@]}" --damage
python -m unittest discover -s tests -p 'test_site_candidate_damage.py'
```
