# Can the inspector spot two screws of the same length?

This standalone screw-bag experiment extends the [damage review](MOVING_ERASURE.md). It leaves the [five-product benchmark](SURFACE_JOINT.md) unchanged. The earlier inspector often missed a wrong mix when the total count was correct.

In 360 healthy training photos, each photo casts at most one vote per rounded length among elongated candidates. Two peaks have nearby support from a majority of photos. Their lengths are 115 and 166 pixels and the median inventory is one each. A small convolutional network learns from aligned grayscale crops labeled by length, with a rejection class for other shapes. Agreement requires both classifiers to assign the same type. For a substitution the mask marks the difference in length at the ends of both possible parts. Shape selection, alignment, voting and projection are engineered.

## Results

The replay keeps all previous warnings. Numbers give seeds 42 and 7 on the same 341 test photos. Overlap means at least one correct pixel on a logical defect. Healthy alarms count photos among 122. Dice scores are percentages.

| Review | Overlap of 137 | Healthy alarms | Mean logical | Pooled logical | Pooled structural | Combined |
|---|---:|---:|---:|---:|---:|---:|
| Previous | 52 / 52 | 0 / 0 | 35.31 / 35.31 | 83.90 / 83.90 | 5.13 / 5.55 | 82.94 / 82.94 |
| Agreement | 102 / 103 | 2 / 2 | 60.79 / 60.96 | 84.68 / 84.68 | 5.76 / 5.06 | 83.69 / 83.73 |
| Agreement with expected total | 93 / 94 | 0 / 0 | 55.49 / 55.66 | 84.34 / 84.34 | 5.13 / 5.55 | 83.38 / 83.39 |

Both agreement rules stayed silent on all 60 healthy validation photos. Length alone raised two validation alarms and the network alone raised nine and three. Filtering by correlation with healthy median crops at the first, fifth or tenth percentile retained both healthy test alarms. Requiring the expected total avoided those alarms at the cost of nine logical overlaps per run. MobileReview.refine uses this conservative rule. Physical damage remains poorly localized. Test failures informed these choices and independent evaluation remains open.

## Reproduction

Use the vision environment and the previous archived inspector and damage counts. The report checks agreement counts after refitting and adds only proposals for empty masks.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m moving_modes_check .artifacts/cross/screw_bag | cmp - moving_modes_results.txt
python -B -m moving_modes_filter_check .artifacts/cross/screw_bag | cmp - moving_modes_filter_results.txt
python -B -m moving_modes_report
python -B -m unittest tests.test_moving_modes
```
