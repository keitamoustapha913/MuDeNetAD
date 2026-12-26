# Recovering damage when the vote is empty

We reviewed all six complete physical misses in the fresh screw-bag
group. In photo 071 two fits covered most of the obstruction, but four
returned empty masks. In 033 two fits from the first group located the
damage, again outvoted by four empty masks. Simply accepting pairs of
stable warnings would also recover false alarms on good photos.

We therefore trained an independent check from the normal photographs.
It runs only when the preceding mobile inspector has no warning.
The component search learns the scale and count of repeated round
structures. On these photos it selected four locations. We aligned
1,440 patches from the training set to a median template and used 240
more normal patches from validation to help calibrate two checks.

* A convolutional network trained on smooth synthetic displacements
  predicts damaged pixels. We average eight rotated and reflected views
  and require the strongest local average to exceed every training and
  validation example. The network found the cut on 033. Neither total
  affected area nor summed excess confidence separated the bent washer
  on 016 from all normal parts.
* The template supplies an enclosed region. We measure the brightness
  variation in its core. Above the largest normal value, we hide the
  core when matching the surrounding appearance to similar training
  patches. The opening in their median image predicts where material
  is unexpected. On 071 the standard deviation was 41.3 grayscale levels,
  compared with a normal maximum of 29.23.

The second check uses statistics. The location search, transformations
and fallback rule involve engineering. Neither check uses test masks to
make decisions. Inspection of benchmark errors informed the design.

## Results

We trained the additional detector twice and evaluated it on all 341
screw-bag photos per start. Only 033 and 071 produced proposals. We
replayed the fallback against saved upstream predictions for 924
overlapping groups. Each proposal filled 462 empty predictions.
698 groups improved in structural Dice and none declined. No good or
logical prediction changed.

| Photo | Training start | Correct pixels | Predicted pixels | Marked pixels |
|---|---:|---:|---:|---:|
| 033 | 42 | 192 | 338 | 204 |
| 033 | 1042 | 189 | 331 | 204 |
| 071 | Both | 359 | 479 | 364 |

| Screw-bag measure | First group, start 42 | Fresh group, start 1042 |
|---|---:|---:|
| Structural Dice | 85.65% → 85.68% | 83.36% → 83.46% |
| Mean structural Dice per damaged image | 76.49% → 77.36% | 74.89% → 75.93% |
| Complete physical misses | 5 → 4 | 6 → 5 |
| Good bags flagged | 3 → 3 | 3 → 3 |

At start 42 the number of groups passing 85% rose from 168 to 187.
At 1042 it rose from 179 to 198. Differences between starts include
the earlier reflection model. The same test photographs and base fits
appear in many groups. Generalization remains unverified.

## Controls and reproduction

On 488 aligned patches from 122 good test bags the contrast check fired
zero times, including after horizontal shifts of one, two or three pixels
after alignment. Adding 30 grayscale levels to the upper half of the
core triggered only 6 alerts. Adding 60 triggered 398 and adding 90 or
120 triggered all 488. This probes contrast sensitivity on artificial
edits. It does not measure full-image detection or precise boundaries.

Run the saved comparisons and the control as follows.

```sh
python -m normal_parts.shape_alarm_results 42
python -m normal_parts.shape_alarm_results 1042
python -m normal_parts.shape_control SCREW_BAG_ROOT
python -m unittest tests.test_shape_alarm
```

Append the dataset root to either comparison command in a checkout
without that seed's output archive to refit the fallback.
The integrated entry point is `normal_parts.shape_alarm.ShapeInspector`.
The comparisons reuse verified earlier predictions for the other routes.
