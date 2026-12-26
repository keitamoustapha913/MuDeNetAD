# Distinguishing reflected light from foreign material

On good bag 068 an ordinary fold produced a bright region. The fresh
vote flagged 3,696 pixels there. No inventory warning appeared in three
earlier traces. A shift preserved the error. This made lighting a more
promising explanation than counting or alignment.

We simulate 1,200 pairs on good training views. Each pair uses one
irregular shape. One edit adds light and the other blends in opaque
material. A network reads brightness, color spread, fine detail and
gradient statistics at the center and rim. We calibrate its score to
the maximum over 300 synthetic inserts on validation views. The network
alone confused some real damage with glare. We require both the warning
and bright regions covering more than half of it to look like reflections.
Otsu thresholding on normal training photos determines the bright level.

In both starts, only good 068 changed in the replay of 341 photos.
The first group already had no alarm there. Fresh structural Dice rose
from 81.79% to 82.79% and false alarms fell from five to four. Across
the 924 overlapping combinations of twelve saved fits, 462 improved,
none declined, and the number passing 85% rose from 90 to 149. Median
structural Dice rose from 83.31% to 84.03%. Removing false positives
on good images helps both pooled metrics but finds no additional defects.

## Stress test

On 300 further simulated pairs from the same validation pool, the
classifier accepted 290 and 297 reflections and misclassified zero
and one inserts at 42 and 1042. The full suppression rule also faced
a different control. We inserted neutral ellipses into 60 normal photos,
supplied their exact masks as warnings, and changed the blur width.

| Start | Erased at sigma 1 | Sigma 4 | Sigma 8 |
|---|---:|---:|---:|
| 42 | 0/60 | 0/60 | 6/60 |
| 1042 | 0/60 | 1/60 | 9/60 |

These are synthetic checks with known locations. The result on real
photos is retrospective. The fold motivated the design and both the
network inputs and the two-view requirement involve engineering.

Run the following for either seed. To regenerate the archive use an
unused output path followed by the seed, dataset root, packed screw-bag
folders from 915, 916 and 917 and texture folder from 923.

```sh
python -m normal_parts.gloss_results normal_parts_gloss_42.json.xz 42
python -m normal_parts.gloss_control SCREW_BAG_ROOT
python -m unittest tests.test_gloss
```

## Soft inserts during training

We broadened the training distribution. Half of simulated inserts in
expectation now use low texture contrast and a Gaussian edge width
between 2 and 10 pixels. The underlying shapes, simulated reflections
and calibration procedure remain paired with the original experiment.

Each start preserved every insert at all three blur settings, on the
original placements and a second set from seed 31. That is 360 simulated
warnings per start on the same 60 validation photos. On 300 additional
pairs from the original generator, both starts preserved every insert.
They recognized 258 and 252 reflections respectively, down from 290
and 297. The broader training reduced sensitivity to lighting.

| Correction training start | Groups improved over preceding inspector | Groups passing structural target | Fresh structural Dice |
|---|---:|---:|---:|
| Original 42 | 462 | 149 | 82.79% |
| Original 1042 | 462 | 149 | 82.79% |
| Soft 42 | 387 | 139 | 82.79% |
| Soft 1042 | 0 | 90 | 81.79% |

No group lost pooled Dice compared with its input. The wider simulation
did not produce a repeatable improvement on the real photos. Keep these
variants separate. Use `GlossInspector.learn(train, val, seed, soft=True)`
or add `--soft` to the regeneration command. Replay stored counts with
`python -m normal_parts.gloss_results normal_parts_gloss_soft_42.json.xz 42`
and substitute 1042 in both positions for the second fit.

The replay checks the joint prediction frequencies against the saved
inputs. It skips groups where even assigning all new outline pixels
to the reflection could not cover half the final warning. For eligible
groups it computes the veto on each distinct mask and checks the pixel
counts of any reconstructed upstream correction. Defect annotations
are used for evaluation only. The other four product routes reuse their
previous results.
