# Which view gives a trustworthy endpoint?

The [single-view comparison](SITE_PROFILE_COMPLETION.md) flagged 14 and 18 of 122 healthy screw bags. An object sometimes appeared to end at very different positions after reflecting the same photo. We tested whether normal examples could teach a network to choose a reliable measurement.

## Learning to choose

The [selector](normal_parts/site_profile_views.py) observes the original photo and its horizontal, vertical and double reflections. It reverses the coordinate changes and matches the two strongest centers to the original pair by minimum total distance. For each member it compares detector confidence, brightness along and beside the object, brightness beyond the proposed tip, and agreement with the other views on centers and endpoints.

We reuse the 163 healthy training images that supplied contour endpoints for the detector. A small network predicts the log of scaled endpoint error on each view. Training uses the opposite endpoint of the nearest contour end. Assuming that contour endpoints always arrived in the correct order gave noisy targets. Allowing either orientation raised mean logical Dice with majority confirmation from 66.28 / 67.71% to 68.49 / 69.66%.

On the 30 of 60 healthy validation images with qualifying contours, the mean distances from these automatic endpoint labels were 14.81 / 15.67 pixels for the original, 15.21 / 15.93 for the most central observation and 13.51 / 9.54 for learned selection. These are proxy labels on a selected subset. The network has no human endpoint annotations.

The central observation minimizes total tip distance to the four observations. Both selectors use median ranked detection scores and take the third candidate from the view closest to the median third score. The earlier compact decisions take priority. We compare unrestricted warnings, strict majority confirmation and unanimous confirmation. Each view votes on the presence of a warning, with its own healthy calibration. Agreement does not require the outlines to coincide.

## Logical localization on screw bags

Pairs show seeds 42 and 7. Mean Dice includes missed defective photos. Healthy warnings contribute to pooled Dice.

| Endpoint selection | Pooled Dice (%) | Mean Dice (%) | Overlap / 137 | Healthy alarms / 122 |
|---|---:|---:|---:|---:|
| Original | 79.574 / 80.406 | 66.769 / 67.040 | 132 / 132 | 14 / 18 |
| Central | 81.165 / 80.287 | 69.239 / 67.928 | 135 / 130 | 17 / 18 |
| Central with majority | 81.144 / 80.315 | 68.196 / 67.928 | 133 / 130 | 10 / 15 |
| Central with unanimity | 81.088 / 80.392 | 64.081 / 66.942 | 123 / 128 | 3 / 8 |
| Learned | 81.134 / 80.409 | 69.404 / 69.970 | 134 / 131 | 14 / 15 |
| Learned with majority | 81.116 / 80.405 | 68.492 / 69.663 | 132 / 130 | 10 / 14 |
| Learned with unanimity | 81.039 / 80.457 | 64.024 / 68.522 | 122 / 128 | 3 / 8 |

Majority confirmation removed four healthy alarms per seed relative to the original. The second run lost two net overlaps. The learned choice improved mean Dice over the central control at both seeds. It did not consistently improve pooled Dice. The four views share the same model and photo, so agreement cannot eliminate systematic errors.

## Five-product standalone experiment

Only bags qualified for the paired detector. With learned selection and majority confirmation, pooled logical Dice across five collections was 39.609 / 39.497%, mean Dice was 21.631 / 22.073%, overlap was 234 / 233 of 561, and healthy alarms were 36 / 39 of 575. The single-view baseline had 40 / 43 healthy alarms. This remains a retrospective diagnostic with engineered alignment and a two-object assumption. It does not evaluate structural damage or change the hybrid pipeline.

We recomputed the six options from cached observations of all four views, independently assembled the vote filters and matched each pixel-count row for all 259 bags at both seeds. The other four collections retained their earlier scores.

## Reproduction

Use the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) in the documented order.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m normal_parts.site_set_completion_check --profile-views "${roots[@]}"
python -m unittest discover -s tests -p 'test_site_profile*.py'
```

The six columns follow the table after the original row. The routed aggregate uses learned selection with majority confirmation.
