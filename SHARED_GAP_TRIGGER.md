# Can a network learn when to inspect a gap?

The [outline network](SHARED_GAP_EXTENT.md) could only act when the same pixel looked unusual at three blur scales. That requirement rejects weak signals even when unusual texture extends across a larger area. We tested whether a classifier could use neighboring pixels to decide when to raise a warning.

## What changed

The classifier sees nine numbers per candidate pixel. These are three texture measurements divided by their healthy limits, plus the same measurements averaged over 11 by 11 and 31 by 31 windows. It learns from normal gap pixels, including strong edges, and from two simulated translucent inserts per healthy training photo. It samples up to 256 pixels per group with replacement. A network with hidden layers of 24 and 16 units trains for 500 updates.

We used 96 healthy photos for training and included 62 healthy validation photos when measuring the largest network output on each photo. In an initial trial the maximum of those peaks alone produced two extra healthy test alarms in seed 7. We then added one standard deviation of the healthy peaks to the cutoff. This choice reflects benchmark feedback.

The experimental inspector uses the learned alarm in place of three-scale agreement. Earlier warnings are preserved. When the classifier fires, the outline network uses the previous single-scale candidate locations where available. If no scale exceeds its old limit, the classifier's warning pixels supply those locations. The previous rule is a fallback if the classifier cannot be trained. The outline network still trains on edits selected by the old agreement rule.

## A separate test with known answers

We reserved the remaining 255 healthy training photos for this gap experiment. They were excluded from fitting and calibration of the gap models. For each run we compared each unmodified photo with a copy containing one simulated insert. All methods saw the same copies within a run. The two runs use different random edits. The table counts raw alarm pixels overlapping an insert before outline expansion. One overlapping pixel qualifies as a detection.

| Alarm method | Inserts detected out of 255, seeds 42 / 7 | Unedited photos flagged out of 255 |
|---|---:|---:|
| Original three-scale agreement | 156 / 151 | 0 / 0 |
| Any scale exceeds its healthy maximum | 227 / 220 | 12 / 12 |
| Network above its healthy maximum | 229 / 230 | 2 / 5 |
| Network with one standard deviation added | 228 / 229 | 1 / 3 |
| Strongest normalized scale with one standard deviation added | 215 / 212 | 0 / 0 |

The network with the margin recovered 72 and 78 simulated inserts without losing any of the original detections. Relaxing the agreement requirement alone accounts for much of the gain. Compared with the simpler detector using the same margin policy, the network found 13 and 17 more simulated inserts at the cost of one and three false alarms.

## What happened on real products?

Only breakfast boxes qualified. The learned alarm with the margin and the existing outline network reproduced every previous mask across 275 test photos in both runs. The same four gap cases triggered the check. No real miss was recovered.

| Method | Structural Dice (%) | Mean per damaged box (%) | Healthy alarms out of 102 |
|---|---:|---:|---:|
| Previous inspector | 88.515 / 88.062 | 61.529 / 58.307 | 1 / 3 |
| Network with peak cutoff and outline | 88.515 / 87.663 | 61.529 / 58.307 | 1 / 5 |
| Network with margin, alarm pixels only | 88.238 / 87.769 | 60.530 / 57.425 | 1 / 3 |
| Network with margin and outline | 88.515 / 88.062 | 61.529 / 58.307 | 1 / 3 |

The simulator uses the same family of rectangles and ellipses for training and evaluation. This measures sensitivity to that family. It does not establish improved real defect detection or transfer to other products. We retain this as an experimental alternative because the simpler method produced fewer alarms on held-out healthy trays. Gap selection, texture measurements and the calibration policy remain engineered.

## Reproduction

Run from the repository root with the five collections extracted.

```bash
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_gap_trigger_report "$seed" ~/Downloads/juice_bottle \
    .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors} \
    | diff -u "shared_gap_trigger_${seed}.txt" -
done
```

The [seed 42](shared_gap_trigger_42.txt) and [seed 7](shared_gap_trigger_7.txt) reports use the [connector format](SHARED_CONTACT_PATH.md) for product rows. The prior row precedes gap inspection. The agreement row reproduces the previous inspector. The clean and edited rows give the sample count followed by the five methods in table order.

The recorded runs reused verified loose material masks, refitted the gap models and checked eligibility on all five collections. The four ineligible collections retained archived scores. A separate refit using saved inventory regions checked the direct prediction path against the previous masks and repeated the simulated comparison with the additional single-scale control.
