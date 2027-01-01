# Which material is missing, and how far did it move?

The [previous material detector](SHARED_BLENDS.md) learned three large regions on breakfast boxes. Two problems stood out in its errors. Different mixtures could look similar after shrinking the photograph. Also, a single regional alarm always painted a whole region. A missing piece can expose a small part of a tray, while ingredients mixed across a boundary can affect two regions at once.

## What changes in this experiment?

We refit the earlier normal-only region discovery and eligibility check on each of the five collections. The following steps apply only if it finds evidence for multiple interior mixtures. They receive no category names, ingredient labels or supplied compartment boundaries.

### Measure texture before shrinking the image

Imagine a black and white checkerboard photographed from far away. The squares merge into a gray surface. Measuring the brightness changes first preserves evidence of the pattern. At the working resolution of 640 pixels on the long side we compare grayscale brightness with three Gaussian blurs and average the absolute differences onto a 160 by 128 grid. We combine these three measurements with three color channels, saturation and two channel differences. Two neighborhood averages give 18 features at each position.

We standardize the features with the first 96 healthy training photos. As in the previous experiment, we compare distributions in each region using random Fourier features and the five closest healthy training examples. This time we use 128 projections. A distance above 1.25 times the largest healthy validation distance for that region raises an alarm. The basic outline expands the learned region by five cells. This comparison changes the descriptor, projection parameters, cutoff and margin together, so it cannot isolate the effect of resolution alone.

### Learn which appearances belong to each region

We use the discovered regions as provisional labels. A small neural classifier sees 18 appearance measurements and predicts the region of origin, with one extra class for everything outside the discovered regions. Training draws 128 samples per class for each of 400 updates. Two hidden layers have 48 and 32 units. It gets no coordinates. Averaging the class probabilities inside each region tells us how much it resembles each of the others.

We compare those predictions in both directions. Strong evidence of a shared mixture can expand the mask to the neighboring region. A partial transfer in one direction can restrict it to the patches that resemble the other region. A sufficiently thick patch that looks like the outside class can narrow the mask to a possible vacancy. The [outline function](normal_parts/shared_grain.py) uses engineered thresholds for these choices. The outside class includes all unassigned areas and can confuse other material with a vacancy.

### Check for a missing appearance

Some changes barely exceed the healthy distance range. If no region triggered the stronger alarm, we check any region above its validation maximum. We cluster the earlier ten appearance measurements within each region at four resolutions of 8, 12, 16 and 24 groups and two fixed initializations. Only healthy training photos fit the clusters. Training and validation photos establish the smallest observed count for each group.

For each clustering we measure the largest positive count shortfall divided by the normal minimum plus five. A group that was absent in any healthy example cannot contribute a positive shortfall. If the average across the eight clusterings exceeds 0.4, we ask the same classifier to outline the violation. This counts patches with similar appearance. It does not identify individual ingredients by name or count whole pieces of food.

All three alternatives use the [earlier inspector](SHARED_RIMLOSS.md) when they produce an empty mask. Collections that fail the mixture eligibility check keep the existing detector unchanged.

## Breakfast-box outcomes

Pairs show seeds 42 and 7 on the same 275 test photos.

| Method | Logical Dice | Structural Dice | Combined Dice | Logical overlap out of 83 | Damage overlap out of 90 |
|---|---:|---:|---:|---:|---:|
| Previous | 75.304 / 75.668% | 55.134 / 55.210% | 70.761 / 70.848% | 57 / 58 | 26 / 26 |
| Texture | 74.954 / 73.990% | 70.842 / 72.179% | 74.018 / 73.608% | 62 / 62 | 30 / 28 |
| Add region relationships | 77.157 / 74.032% | 81.172 / 82.093% | 78.194 / 76.125% | 62 / 62 | 30 / 28 |
| Add appearance inventory | 80.803 / 77.666% | 79.299 / 78.714% | 80.442 / 77.975% | 71 / 70 | 31 / 28 |

The relationship classifier improved the outlines on already detected damage. Adding inventory recovered nine and eight more logical cases and cost 1.873 and 3.379 percentage points of structural Dice. We kept the inventory check because logical and combined Dice are the first two priorities, and both improved in both runs. Healthy alarms remained at 1 / 3 out of 102. The other four collections retained their earlier detectors.

Only seed 42 cleared the logical and combined thresholds. Neither cleared the structural threshold. Mean logical Dice per defective photo rose from 56.113 / 56.272% to 69.199 / 65.725%. Mean structural Dice rose from 17.462 / 16.601% to 24.227 / 22.200%. The large gap between pooled and per-photo structural Dice reflects the many missed small defects. Test failures informed these design choices, so this is a retrospective benchmark.

## Reproduction

Run in the repository environment using the same ordered dataset roots.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7
do
  python -B -m normal_parts.shared_grain_report verify "$seed" \
    "$JUICE_BOTTLE" "$BREAKFAST_BOX" "$SCREW_BAG" "$PUSHPINS" "$SPLICING_CONNECTORS"
done
```

The [seed 42](shared_grain_42.txt) and [seed 7](shared_grain_7.txt) reports list the seed, collection, method, active region count, pooled logical Dice, logical photos with overlap, pooled structural Dice, damaged photos with overlap, pooled combined Dice and healthy alarms. For eligible collections the final two fields are mean logical and structural Dice per defective photo. Test masks are read after the competing predictions are formed. The prior row must reproduce the selected earlier pooled scores and counts. For ineligible collections the earlier measurements are carried forward after refitting the eligibility check. Verification compares reports at three decimal places.
