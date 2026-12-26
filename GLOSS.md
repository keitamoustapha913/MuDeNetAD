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

## Check the warning separately from its surroundings

The soft-insert model at 1042 scored the warning on 068 at 6.96,
above its cutoff of 5.39. It scored the surrounding bright region at
3.75. Replacing the whole scan therefore lost the correction even
though the network recognized the warning. At 42 both scores cleared
the cutoff.

The [guarded classifier](normal_parts/gloss_guard.py) keeps the original
scan. It suppresses a warning only when the original classifier accepts
both views and the soft-insert classifier also accepts the warning.
It fits two networks per start. This is an engineered combination.

| Start | Original simulated inserts erased | With guard | Groups improving on the pre-reflection vote | Fresh structural Dice |
|---|---:|---:|---:|---:|
| 42 | 44/1,080 | 0/1,080 | 387 | 82.79% |
| 1042 | 60/1,080 | 0/1,080 | 462 | 82.79% |

Each run used 60 normal validation images, three placements per image
(seeds 13, 31 and 71), three blur widths and two noise levels. Noise
adds the same Gaussian offset to all channels at a pixel, with standard
deviation 2 or 0. The repeated images and synthetic masks make this a
controlled stress test. It measures preservation of supplied warnings.
It cannot establish detection of unseen damage. In both runs the only
changed benchmark photo was good 068. The first six-fit group had no
warning on that image.

Run `python -m normal_parts.gloss_guard_results normal_parts_gloss_guard_42.json.xz 42`
with either matching seed and archive. Use the same regeneration paths
as above. The archives store per-condition counts in the order tested,
originally erased and erased with the guard.

## Recheck warnings after a one-pixel translation

In the earlier shift study, 13 of 50 nonempty individual predictions on
good validation images disappeared after translation. Weighting all
predictions by stability had mixed effects. The new experiment keeps
a positive mobile warning if **any** of its six underlying detail models
still flags any pixel in the shared field of view after shifting one
pixel right and one up. It drops a warning only on unanimous silence.
It can require up to six additional predictions. Fragile real defects
could also disappear under translation.

We replayed all 4,092 saved shift comparisons, validating original areas
against the joint histograms. Only good bags 089 and 092 changed, each
in 252 combinations. The two sets overlap. In total 407 combinations
improved and none declined compared with the guarded classifier. No
damaged or logical prediction changed. The fresh group dropped 2,062
false pixels on 092 and structural Dice rose to 83.36%. The first group
was unchanged.

| Guard start | Median structural Dice | Groups above 85% before shift check | After |
|---|---:|---:|---:|
| 42 | 84.07% | 139 | 168 |
| 1042 | 84.18% | 149 | 179 |

Run `python -m normal_parts.shift_empty_results` for both comparisons
and the five-product replay. The integrated entry point is
`normal_parts.shift_empty.ShiftEmptyInspector.learn(train, val, seed)`.
The counts reuse earlier upstream fits. A full retraining and a blind
evaluation remain outstanding.
