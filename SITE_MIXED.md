# Why did the surface network miss small marks?

The [curved edit experiment](SITE_CURVED.md) missed every artificial disk. Two things could explain this. Training emphasized long cuts, and the detector averaged its output over a 13 by 13 neighborhood. A strong response on a few pixels can vanish in that average. We changed each factor separately.

## Experiment

Both models use the same convolutional architecture, input channels, crop detector, training schedule and healthy photos. The original model sees bent, elongated edits. For the second model we choose between the original generator and a rough, compact ellipse with equal probability. Each generator leaves about 30% of examples untouched. Random edits, weight initialization and batch order depend on the seed.

We compare three ways of deciding when to outline a mark. Each averaging width has its own maximum healthy peak over training and validation. All three comparisons trace the same raw neural output when triggered.

- **Wide** uses the original 13 by 13 average.
- **Selected** chooses one width from 1, 3, 7 and 13 by maximizing summed Dice on artificial edits of healthy validation crops. Width 1 skips averaging. Ties favor the smallest width. Both models see the same mixed validation edits with seed 83.
- **Any** accepts a peak exceeding its corresponding limit at any width. This gives a healthy photo more chances to raise an alarm.

The final fallback preserves the original curved detector's smoothed outline if it has one. Otherwise it uses the mixed model at any width. The comparison starts from the same empty pre-curve masks and preserves every earlier nonempty mask. Only breakfast boxes supplied an eligible surface in the five collections.

## Controlled challenges

Each cell gives hits for training starts 42 and 7 on the same 102 healthy test boxes per challenge. We used the previous [disk](SITE_INTERIOR.md) and [bend](SITE_CURVED.md) generators at original image resolution. We ran these stages alone and re-estimated component centers after each edit. Any overlap counts as a hit. For two disks, touching just one is enough.

| Training | Alarm | One disk | Two disks | Bend |
|---|---|---:|---:|---:|
| Curves | Wide | 0 / 0 | 0 / 0 | 18 / 39 |
| Curves | Selected | 12 / 8 | 35 / 17 | 97 / 78 |
| Curves | Any | 16 / 8 | 40 / 17 | 98 / 95 |
| Mixed | Wide | 0 / 0 | 0 / 0 | 11 / 86 |
| Mixed | Selected | 57 / 0 | 83 / 0 | 98 / 86 |
| Mixed | Any | 58 / 44 | 84 / 65 | 98 / 86 |
| Preserve broad warnings, then mixed | Any | 58 / 44 | 84 / 65 | 98 / 86 |

The selected widths were 1 and 3 for curve training, 1 and 13 for mixed training. In the second mixed run the validation choice missed every disk. The validation edits differ from the native-resolution challenge in shape, scale and resampling.

Adding compact shapes alone recovered no disks with wide averaging. With multiple widths, adding compact shapes recovered 42 and 36 more single edits than curve training. Curve training at multiple widths still found nine more bends in the second run.

| Mean Dice including misses | One disk | Two disks | Bend |
|---|---:|---:|---:|
| Previous smoothed curve stage | 0 / 0 | 0 / 0 | 12.55% / 24.69% |
| Mixed at any width | 50.36% / 39.26% | 55.86% / 44.19% | 86.59% / 75.87% |
| Fallback | 50.36% / 39.26% | 55.86% / 44.19% | 82.54% / 65.86% |

Preserving broad outlines costs accuracy on thin bends. These are development challenges that motivated the changes. They measure responses to the chosen edits. They do not establish improved detection of real damage.

## Real-photo replay

We refit the mixed network and recalibrated both networks on the previous discovery results. We checked all eligible empty predictions and retained earlier counts elsewhere. Using any width with the original network raised a new 450-pixel alarm on healthy box 023 in the first run. The mixed network at any width introduced no new healthy alarms. It detected box 069 but outlined only 800 and 445 of the 1,191 marked pixels, versus 946 and 895 correct pixels with the earlier smoothed outline.

The fallback reproduced all [previous per-photo counts](SITE_CURVED.md#reproduction) across 1,568 photos in both starts. Complete structural misses remain 28 and 30 of 432. The fallback added **zero real hits**. The design used benchmark feedback. Fresh full-pipeline verification remains open.

## Reproduction

The first command reports the challenges in the table's row order. The second runs the shared evaluator, including the original curve controls and the seven new comparisons. Compare the sorted JSON count digest for `mixed_fallback` with `curved_neural`.

```bash
python -m normal_parts.site_interior_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --mixed
python -m normal_parts.site_correspond_gate_check "$JUICE" "$BREAKFAST" "$BAGS" "$PINS" "$CONNECTORS" --mixed
python -m unittest tests.test_site_mixed tests.test_site_curved tests.test_site_interior tests.test_site_scar tests.test_site_exposure
```

## Full evaluator correction

The fresh run through this stage stopped on the second seed of the first bottle. A local variable named `mixture` replaced the earlier five-output mixture switch with an absent mixed texture model. The next seed skipped five predictions and strict pairing raised an exception. The earlier replay used the saved per-photo counts and did not exercise this loop.

The evaluator now keeps the switch and model separate. The regression test in `tests.test_site_correspond_flags` checks that the fitting and scoring loops preserve all boolean parameters. The interrupted run's partial records are invalid. Verification requires scoring from the first photo and comparing every count digest.

## Verification after the correction

We retained the models freshly fitted on all five collections by the interrupted run at `ecdd6c1`. We discarded its partial predictions, restored the enabled mixture switch and reran the scoring loop from the first bottle with the local model renamed. Across 1,568 photos per seed, the sorted per-photo count digests for seeds 42 and 7 matched all seven expected comparisons.

- [Exposure](SITE_EXPOSURE.md) and both [pair review](SITE_PAIR_REVIEW.md) predictors matched their recorded values.
- [Dark agreement](SITE_DARK_DETAIL.md) and the [interior network](SITE_INTERIOR.md) matched their respective records.
- Both the curved network and mixed fallback matched the [curved network digests](SITE_CURVED.md). The fallback produced no change in these counts.

This verifies the recovered scoring run through mixed texture. The counts measure truth area, intersection and predicted area. Equal counts can still correspond to different pixel locations. Later stages require separate verification.
