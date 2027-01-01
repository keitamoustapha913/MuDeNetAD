# Can healthy examples tell us when gap detection will help?

The [silhouette network](CONTEXT_GAP.md) located eight or nine additional damaged bags but also fired on healthy bottles and boxes. Brightness separation made a silhouette possible without establishing whether the model could reliably restore missing material. Bag 009 remained one of the largest boundary errors. One run missed its entire 5,008-pixel tear and the other missed 3,738 pixels.

## A separate practice set

Use sorted healthy training photos at indices 0, 6, 12 and so on to learn silhouettes and train the network. The original healthy validation set supplies alarm thresholds. Reserve indices 1, 7, 13 and so on from the training directory to test the gap module. This separation applies only to this module. Other stages of the inspector may have seen these photographs.

For each reserved image, make two new exercises. Center one irregular polygon near the foreground edge and one deeper inside. Replace the covered foreground with samples from the inferred background of the same photograph. Compare each resulting warning against the changed region. A missed cut gets zero Dice. Also score the original intact image. Training used ellipse cuts in binary masks. The new cuts are made at image resolution before recomputing the mask.

Compare four ways to combine the eight transformed views and four expansion radii. Each candidate is evaluated separately on the two placement groups. The model receives no product names or supplied coordinates.

## What failed

Choosing the highest weaker-group mean Dice above 50% separately per seed selected the median without expansion on bags at seed 42. It localized 39 of 82 damaged bags but raised four healthy alarms. Seed 7 chose majority voting with two pixels of expansion and localized 38 with no healthy alarms. Both bottle fits also passed this test and each flagged two healthy bottles without localizing any physical bottle defect. Boxes abstained and pushpins and connectors failed the initial contrast check.

The strict alternative required both starts to agree on a viable option with zero false alarms on reserved normal photos. It rejected every bag option because every method flagged healthy training image 133. It accepted majority voting on bottles. Zero observed false alarms in a small set was an unreliable selection rule.

## A common decision from both starts

For each placement and seed we subtract the fraction of reserved intact photos flagged by that method from mean synthetic Dice. We also subtract sqrt(log(20) / (2n)) for n simulated cuts in that group. This is a conservative small-sample penalty. It is not a simultaneous confidence guarantee after comparing options. Take the smallest adjusted score across placements and seeds, then choose the largest of those minima only if it exceeds 0.5. This threshold concerns the practice task. The real structural target remains above 85%.

The rule selected the mean with a two-pixel expansion only on bags. With 60 reserved photos per placement its weaker edge result was 77.33%. The method flagged one intact reserved photo in each run, leaving a minimum adjusted score of 59.86%. It declined bottles and boxes and did not override the earlier abstentions. We developed this rule after seeing benchmark failures. Its decisions use healthy examples, but an independent evaluation is still needed.

## Screw-bag comparison

Scores give seeds 42 and 7 on the same 341 development photos. All rows preserve existing predictions and have zero healthy test alarms. The previous manual choice used feedback from the development results.

| Method | Structural overlap of 82 | Structural Dice | Mean per damaged photo | Combined Dice |
|---|---:|---:|---:|---:|
| Before gap review | 29 / 29 | 41.31 / 44.46 | 21.80 / 23.14 | 83.62 / 83.69 |
| Automatically selected | 37 / 38 | 50.16 / 52.32 | 29.52 / 30.98 | 83.73 / 83.79 |
| Earlier four-pixel expansion | 37 / 38 | 51.07 / 53.39 | 29.90 / 31.52 | 83.74 / 83.80 |

The automatic rule retained the additional overlap at a cost of about one pooled structural point. It improves selection across products relative to running the same surface module everywhere. It does not improve the strongest bag outlines. The earlier hybrid benchmark is unchanged.

## Reproduction

Use the vision environment. The trial archives give thresholds, exercise counts, positive overlaps and mean Dice per placement and option, followed by the single-fit selection and sparse test counts. The intact archives record which withheld healthy examples triggered each response. The report checks the original healthy calibration values, per-method proposal coverage, both selection rules and the live counts for the selected method against the previous two-pixel border experiment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
bag=.artifacts/cross/screw_bag
for run in trial intact
do
    python -B -m "context_${run}_check" ~/Downloads/juice_bottle .artifacts/five/pushpins | cmp - "context_${run}_0.txt"
    python -B -m "context_${run}_check" .artifacts/cross/breakfast_box .artifacts/five/splicing_connectors | cmp - "context_${run}_1.txt"
    python -B -m "context_${run}_check" "$bag" | cmp - "context_${run}_2.txt"
done
python -B -m context_trial_live "$bag" | cmp - context_trial_live.txt
python -B -m context_trial_report
python -B -m unittest tests.test_context_trial
```

Call TrialReview.learn with the complete sorted collection of healthy training images and separate healthy validation images. It returns None when no common option qualifies. For a fitted review, refine(image, prior) uses the first fit. Passing index=1 uses the second. Both preserve all existing nonempty warnings.
