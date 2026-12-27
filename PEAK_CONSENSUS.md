# Checking the same reflection twice

The [calibration experiment](CONTEXT_CALIBRATION.md) recovered breakfast box 015 with one set of training starts. The other set missed it. On that photo, the two pairs of networks had selected different parts of the image. One saw the affected surface and the other preferred the edge of the tray.

## What changed

The earlier inspector keeps its predictions. On an empty prediction, both pairs must still exceed their own normal validation strength limits and at least one pair must pass the learned context check. We take the strongest context score and ask both pairs to inspect that same 41 by 41 window. Each pair must independently exceed its strength limit inside the window, pass the context check with both networks and produce a mask overlapping the other pair's mask. The proposing pair supplies the outline. The same procedure runs on every product without using product identity or prescribed coordinates.

For box 015 in set A the second pair's strongest window scored 175.55 with a context score of −4.34. At the first pair's location its strength was 161.44, above its validation limit of 127.34, and its context score rose to 0.95, clearing the log(2) cutoff. The resulting prediction covered 4,424 of 6,383 marked pixels and highlighted 7,745 pixels in total. The outline includes 3,321 extra pixels.

## Reproduction

The check replays all earlier counts and uses the archived peak scores to exclude cases that cannot reach the new decision. For every remaining candidate it refits the reflection models from normal photos and requires identical validation limits and original scores before comparing the new mask with the annotation.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python -m unittest tests.test_peak_consensus tests.test_context_calibration
python -m normal_parts.peak_consensus_check .artifacts/cross/breakfast_box .artifacts/five/splicing_connectors .artifacts/cross/screw_bag .artifacts/five/pushpins ~/Downloads/juice_bottle
```

The experimental entry point is `normal_parts.peak_consensus.ConsensusInspector.learn`. The selection rule and outline procedure remain engineered. A known benchmark failure prompted the change, so this is a retrospective test of consistency.

## Five-product replay

Only three previously silent photos qualified in set A. Screw bag 014 and connector 042 still failed the context check. Only box 015 changed. Set B already detected this defect and had no eligible silent photos. All four combinations passed 15 pooled targets, retained some overlap on all 561 logical cases and raised 12 alarms on 575 good photos.

| Screw-bag group | Reflection set | Pooled structural Dice | Mean structural Dice per damaged photo | Complete physical misses |
|---|---|---:|---:|---:|
| Fresh | A | 86.824% | 67.365% | 53 |
| Fresh | B | 86.814% | 67.357% | 53 |
| First | A | 86.896% | 67.477% | 53 |
| First | B | 86.886% | 67.469% | 53 |

The remaining 28 complete breakfast-box misses account for 45,101 annotated pixels in the fresh comparison with set B. Five of those photos already have a warning in the wrong place. An approach that only handles empty predictions cannot repair those five. The largest misses include a translucent strip across a fruit, loose peel, and material in the wrong compartment. A useful next test would compare local appearance with the surrounding material using simulated changes to normal images.
