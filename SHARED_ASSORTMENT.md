# Do these objects belong together?

The [loose material review](SHARED_REMAINDER.md) left a warning on healthy breakfast box 044. It covered the entire fruit compartment, adding 81,984 false positive pixels to each run. It was the largest single contributor to structural pixel error. The same outline also appeared on boxes with genuine logical errors. Simply discarding broad warnings would have hidden those problems.

## Learning combinations from normal photos

The [assortment model](normal_parts/shared_assortment.py) reuses the neural landmark detector. We measure the distribution of color and texture near each center. A small network encodes each object independently. A second network reads the sum of those representations. Changing the order of the objects leaves the sum unchanged.

For each batch of healthy boxes we shuffle the objects between boxes to make a second batch. The network learns to distinguish the original groups from the shuffled groups. This preserves the number and individual appearances of the objects. Some shuffled groups happen to be valid. This gives a noisy training signal and the output is not a calibrated probability of a defect.

At inspection time we require the expected number of landmarks, all inside the learned compartment. Otherwise we keep the prior warning. We reconsider only a mask matching the whole compartment pixel for pixel. We clear it when the group looks at least as consistent as the least consistent eligible healthy validation example. There are no fruit labels or fixed component coordinates. The features and the rule for when to reconsider an alarm are manually designed.

## What did the network contribute?

The independent comparison finds the closest healthy object for each observed object. The joint comparison matches all objects one to one with those in a single healthy photo and uses the best such photo. All three methods use their own healthy validation maxima. Each pair below gives seeds 42 and 7.

| Breakfast box check | Logical Dice | Structural Dice | Combined Dice | Logical hits out of 83 |
|---|---:|---:|---:|---:|
| Previous | 81.30 / 81.32% | 85.08 / 84.32% | 82.80 / 82.65% | 78 / 78 |
| Independent neighbors | 79.59 / 79.58% | 87.57 / 86.78% | 81.54 / 81.38% | 75 / 75 |
| Joint matching | 82.04 / 81.07% | 87.57 / 86.78% | 83.37 / 82.48% | 78 / 77 |
| **Neural group check** | **82.04 / 82.07%** | **87.57 / 86.78%** | **83.37 / 83.23%** | **78 / 78** |

The independent check dismissed logical cases 053, 057 and 063 in both runs. Joint matching dismissed 063 in the second run. The neural check preserved all three. Their neural scores were only 2.4% to 2.8% above the validation limit. This is a small comparison, sensitive to threshold choice.

The selected model changed only healthy photo 044. Healthy alarms fell from 3 / 6 to 2 / 5 of 102. Pooled Dice includes false positive pixels from healthy photos, so all three scores improved. Mean structural Dice on damaged photos remains 43.44 / 40.84%, with 34 / 37 complete misses out of 90. A healthy assortment could still hide genuine damage if it triggered an identical full-compartment mask. The rule was developed with benchmark feedback and needs blind evaluation.

## Reproduction

Set ROOT to the extracted breakfast box directory. The check compares newly fitted scores and region counts on all 275 photos. The report uses archived areas to identify candidate full masks. The live evaluation refits the preceding detector and checks pixelwise mask equality before clearing a warning, then compares every final area and ground-truth overlap to the report. Both full breakfast box refits reproduced all 275 final pixel counts at each seed. The other four products use previous archived counts.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7
do
  python -B -m normal_parts.shared_assortment_check "$ROOT" "$seed" --verify
  python -B -m normal_parts.shared_assortment_live "$ROOT" "$seed"
done
python -B -m normal_parts.shared_assortment_report
python -B -m unittest tests.test_shared_assortment
```
