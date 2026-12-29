# Learning how much of a compact part is missing

The [radial review](SITE_RADIAL_REVIEW.md) found extra parts at unfamiliar sizes. Broken parts still caused oversized warnings and complete misses. We trained a network to estimate the angular extent of a break, then tested whether it could distinguish an isolated gap from damage affecting the rest of the part.

## What the network sees

The [optional experiment](normal_parts/site_sector_completion.py) samples 128 directions around each of the expected top detections and measures brightness at 28 distances along each direction. The scale comes from the fitted compact detector. Only screw bags supplied this detector in the five collections.

During training we erase a random angular interval in healthy samples. We replace it with brightness based on the center, adding noise, a slope and a soft boundary. We leave about a quarter of samples intact. A convolutional network predicts the erased fraction in each direction. Circular padding joins the first and last directions. Subtracting the brightness near the center reduces sensitivity to lighting. We estimate the normal inner and outer boundaries from the median healthy profile.

## Checking the prediction

* A candidate must score above the 95th percentile of the first surplus detection on healthy training photos. This lets partially visible parts qualify. Warnings larger than a template square bypass the experiment.
* The sum of predicted gap probabilities must exceed its healthy validation maximum. A second check looks for adjacent directions with less than one tenth the usual radial contrast. We require at least eight consecutive directions and more than the maximum on validation images.
* When both checks agree on a part, we compare probability cutoffs of 0.5 and 0.2 for drawing the missing section. The network alone produced two additional healthy alarms in each run.
* In 039, marking only the gap lowered Dice from about 50% to 33%. The brightness profile across the entire part differed from healthy profiles. We compare the normalized profile with its nearest healthy training neighbor. If that distance exceeds the healthy validation maximum, we mark the wider band of the whole part. Dice reached 78.7% in both runs.
* A bent edge can extend into the center. We check whether excess brightness inside the normal band exceeds its validation maximum in a direction the network also flags. We then follow shifts in the radial center of brightness and include the inward extension. This recovered 016 in both runs.

## Screw-bag comparison

Pairs show seeds 42 and 7. Mean Dice includes all 82 damaged bags. The last two rows build on the 0.2 cutoff.

| Method | Pooled structural Dice (%) | Mean structural Dice (%) | Complete misses | Healthy alarms |
|---|---:|---:|---:|---:|
| Incoming | 82.142 / 81.926 | 71.965 / 72.486 | 5 / 4 | 1 / 0 |
| Low contrast alone | 82.733 / 82.386 | 73.678 / 73.303 | 3 / 3 | 1 / 0 |
| Network alone | 82.172 / 82.357 | 73.257 / 73.460 | 4 / 4 | 3 / 2 |
| Both checks, cutoff 0.5 | 83.018 / 82.653 | 75.284 / 74.829 | 3 / 3 | 1 / 0 |
| Both checks, cutoff 0.2 | 83.053 / 82.708 | 75.402 / 75.015 | 3 / 3 | 1 / 0 |
| Add whole-profile comparison | 83.327 / 82.990 | 75.956 / 75.581 | 3 / 3 | 1 / 0 |
| Add inward deformation check | 83.592 / 83.187 | 76.898 / 76.518 | 2 / 2 | 1 / 0 |

All ten changed photos improved in both runs. The final method recovered 016 and 029 in both runs and 019 in seed 42. Logical and healthy predictions were unchanged. The two remaining complete misses were 014 and 036, with 1,165 and 32 annotated pixels respectively. The largest remaining pixel errors were in 068 and 067.

## Reproduction and limitations

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
python -m normal_parts.site_set_route "${roots[@]}" --sector-completion
```

The replay reused fitted upstream detectors and predictions, trained the new networks on healthy photos, and checked all seven variants against independently counted labels and ground-truth areas for 1,568 photos per seed. The two seeds share the same photos. We used test failures to design the checks. The angular representation, simulated edits and decision rules remain engineered. The results are retrospective and do not establish transfer to new products.
