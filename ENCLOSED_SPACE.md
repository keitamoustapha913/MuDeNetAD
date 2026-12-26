# When can the detector safely remove a dark center?

Both incoming [surface inspectors](STRIP_PRACTICE.md) marked the center of the ring on damaged bag 079. This shared error survives simple combinations of the two training starts. The key ambiguity is whether a dark region is an opening or an unexpected material blocking one.

We learned a recurring opening size from normal training photographs and used it to label enclosed regions automatically. A small network used shape, brightness and contrast to recognize similar openings at different sizes. We considered only regions almost entirely surrounded by an existing warning. Inventory warnings were protected.

We tested thresholds at the local dark median plus 0.5, 1, 1.5 or 2 interquartile ranges. At one interquartile range all four starts removed 1,026 false pixels and 58 correctly identified pixels from the same photo. Structural Dice rose from 79.91% to 80.17% and from 82.00% to 82.25% on the earlier masks. No other image contributed to that gain.

## Test with known inserts

On 60 normal validation images, the recurring-size procedure found 96 usable openings. We simulated an oversized warning covering each opening. We then copied texture from a random normal patch into the opening, centering its color around the original mean before clipping. With identical surroundings, removal is desirable on an open region and harmful on an inserted region. These are artificial controls using automatically estimated boundaries.

| Training start | Empty pixels removed out of 72,115 | Inserted pixels erased out of 72,115 |
|---|---:|---:|
| 42 | 25,255 | 16,973 |
| 7 | 23,361 | 13,712 |
| 13 | 17,024 | 14,375 |
| 31 | 21,463 | 13,089 |

At the benchmark's best tested setting the classifier erased 18–24% of inserted pixels. A region can resemble a recurring opening even when filled with dark material. We excluded this correction. A future model should learn the distinction using examples of both states and evaluate it on independent inserts.

Run `python -m normal_parts.space_control ROOT` for the paired controls. Each group of three numbers gives the example count, pixel count and removed pixels, first for open and then for filled regions. Run `python -m normal_parts.enclosed_space_check ROOT STRIP_CACHE normal_parts_enclosed_space.json.xz` to replay the benchmark. Pass an unused output path to regenerate the archive with the original surface predictions. Run `python -m unittest tests.test_enclosed_space` for control and boundary tests.
