# Finding damage on connector housings

The [contact study](SHARED_CONTACT_PATH.md) left 20 and 21 of 85 damaged connector photos with no overlap. Several misses were on the plastic around the wire. Comparing the same point in two photos is unreliable because the two housings can turn independently, come in several sizes and show different wire colors through their openings.

## What the inspector learns

1. Use the existing attachment detector to find two connected supports. Only splicing connectors qualified among the five products. The inspector receives no product names or hand-drawn boxes.
2. Rotate the supports into a common orientation and reflect one side so the wire enters from the same direction. Group the 192 supports from 96 healthy training photos by height. Three typical heights emerged, approximately 85, 114 and 174 pixels.
3. Build a median template per group. Refine each pose by aligning the difference between the strongest and weakest color channels with the template. Recompute the median after alignment. This extra step corrects small shifts and rotations left by the initial bounding box.
4. Learn typical intensity and color variation at each position. The inspector checks for unusually bright regions, appearance outside the range of nearby healthy pixels, and color loss or change in consistently colorful areas. Require a stronger response than on every training and validation support. Comparing color everywhere also flagged two healthy connectors near the openings.
5. Train a small neural network to outline simulated dark, light and colored marks on healthy supports. It sees 21 measurements of local appearance and deviation from the healthy reference. For each of 192 supports we generated two soft-edged marks. The network trains for 600 updates and extends warnings through connected pixels it classifies as damaged. The inspector maps the result back to the original photograph.

The check only runs on empty previous predictions. It cannot correct existing warnings. The local windows, simulated shapes, alignment method and warning rules are engineered. Test failures influenced development.

## What changed on 312 real connector photos?

Each pair shows seeds 42 and 7. A hit means at least one correct pixel. Mean Dice gives all 85 damaged photos equal weight.

| Method | Hits | Healthy alarms out of 119 | Pooled structural Dice (%) | Mean per damaged photo (%) |
|---|---:|---:|---:|---:|
| Previous inspector | 65 / 64 | 0 / 0 | 86.527 / 86.500 | 59.571 / 58.076 |
| Coarse alignment with network outlines | 72 / 71 | 1 / 1 | 85.939 / 86.201 | 63.676 / 62.697 |
| Fine alignment, color alone | 73 / 72 | 2 / 2 | 86.795 / 86.769 | 65.782 / 64.286 |
| Fine alignment, network alone | 76 / 76 | 2 / 2 | 87.265 / 86.947 | 67.771 / 66.272 |
| Fine alignment, statistical checks and outlines | 76 / 75 | 0 / 0 | 87.053 / 87.027 | 66.230 / 64.735 |
| Fine alignment, statistical checks and network outlines | **76 / 75** | **0 / 0** | **87.342 / 87.394** | **67.098 / 65.880** |

Fine alignment recovered four more photos per run than coarse alignment with the same training procedure. We kept the combined method because it avoided the two healthy alarms and gave the highest pooled overlap. The network alone scored higher on mean overlap and found one additional photo in seed 7.

The same 11 photos changed in both runs. Logical predictions and healthy predictions were unchanged. Combined Dice rose from 92.176 / 92.183% to 92.216 / 92.228%.

| Photo | Statistical outline Dice (%) | Combined outline Dice (%) |
|---|---:|---:|
| 012 | 21.10 | 66.73 / 69.67 |
| 013 | 49.32 | 67.16 / 69.77 |
| 014 | 69.26 | 52.49 / 52.71 |
| 015 | 67.86 | 69.64 / 69.45 |
| 017 | 7.18 | 10.46 / 12.30 |
| 020 | 85.28 | 85.49 / 84.74 |
| 022 | 34.43 | 69.57 / 70.45 |
| 032 | 45.20 | 40.28 / 40.50 |
| 036 | 64.40 | 52.92 / 63.12 |
| 037 | 65.68 | 68.28 / 67.55 |
| 044 | 56.28 | 56.72 / 63.12 |

On 017 the inspector covered only 123 / 146 of 2,228 damaged pixels. The two runs still missed 9 and 10 photos completely. Both missed 001, 004, 011, 019, 021, 039, 040, 047 and 048. The second also missed 035. These include thin defects along wires and foreign objects on the background. Blind evaluation remains necessary.

## Verification and reproduction

A second fit using saved aligned patches reproduced every reported connector metric for the fine alignment comparison. A separate count of the saved masks found 222,699 / 222,480 correct pixels among 250,184 / 249,375 predicted pixels against 259,765 annotated structural pixels.

Run from the repository root with the five collections extracted.

```bash
for seed in 42 7; do
  for mode in fine coarse; do
    flags=()
    prefix=shared_housing_
    if [[ $mode == coarse ]]; then
      flags=(--coarse)
      prefix=shared_housing_coarse_
    fi
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
      -m normal_parts.shared_housing_report "${flags[@]}" "$seed" ~/Downloads/juice_bottle \
      .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors} \
      | diff -u "${prefix}${seed}.txt" -
  done
done
```

These commands refit the earlier inspector on eligible products. Recorded evaluations reused verified connector predictions from the contact check and refitted the housing models. The four other products retained archived scores after eligibility checks. See fine alignment [42](shared_housing_42.txt) and [7](shared_housing_7.txt) and coarse alignment [42](shared_housing_coarse_42.txt) and [7](shared_housing_coarse_7.txt) in the [connector report format](SHARED_CONTACT_PATH.md).
