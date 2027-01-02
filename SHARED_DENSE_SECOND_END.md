# What if the detector hides the damage from itself?

On bag 030 the [previous check](SHARED_DENSE_UNEXPLAINED.md) treated a headless shaft as a complete part. It removed the shaft from the search area before looking for unexplained edges. Run 42 had already marked 2,665 pixels elsewhere. Run 7 left the photo blank. Both missed every damaged pixel.

## Look at the uncertain part again

The [new review](normal_parts/shared_dense_second_end.py) sets aside the less confident of the two predicted heads. It removes the stronger shaft and the compact components, then finds the strongest remaining group of sharp edges. This makes the uncertain shaft visible again.

1. Look inward from both ends of that group. On the first 96 healthy training photos, provisionally label the brighter end as the head. Train a small convolutional network to recognize each end independently. This lets it reject both ends when neither resembles a head.
2. Review a proposed end only if the weaker original head score falls below the tenth percentile of scores from 96 training and 60 validation photos. Replacing an existing warning requires a score below the entire healthy range.
3. When the shape check projects most of the proposed warning beyond the remaining material, require the network to reject both ends. The shape check alone added a misplaced warning on damaged bag 036 in both runs. The network suppressed it. Bag 036 still counts as a miss.
4. When a broad end remains visible, compare its area with the largest comparable healthy end. Use this check only on blank predictions.

The last step initially used only low-confidence healthy cases to estimate the maximum area. That flagged healthy bags 045, 054 and 077 in run 42. Including all eligible visible ends increased the sample to 139 / 138 healthy examples. The largest areas were 1,682 / 1,631 pixels. The damaged end on bag 035 covered 1,832 predicted pixels.

## Results

Pairs show seeds 42 and 7. A hit means at least one predicted pixel overlaps the damage. The [full report](shared_dense_second_end.txt) lists the changed photos. Both runs use the same test images.

| Review | Physical hits / 82 | Mean structural Dice | Pooled structural Dice | Healthy alarms / 122 |
|---|---:|---:|---:|---:|
| Previous | 73 / 71 | 69.073 / 67.130% | 79.797 / 78.336% | 1 / 2 |
| Missing end by shape alone | 74 / 73 | 70.195 / 69.330% | 80.613 / 79.507% | 1 / 2 |
| Confirm missing end with network | 74 / 73 | 70.195 / 69.330% | 81.044 / 79.912% | 1 / 2 |
| Large end, weak references only | 74 / 72 | 70.126 / 68.184% | 79.092 / 78.832% | 4 / 2 |
| Large end, all eligible references | 74 / 72 | 70.126 / 68.184% | 80.288 / 78.832% | 1 / 2 |
| Both final checks | 75 / 74 | 71.248 / 70.384% | 81.530 / 80.397% | 1 / 2 |

Both runs recovered bags 030 and 035 with about 92% and 86% Dice. Run 7 also recovered 037 at about 88%. The missing-end network improved pooled Dice by rejecting an incorrect outline. The shape calculation found the new locations.

The final checks changed no healthy or logical mask. Combined pooled Dice reached 95.311 / 95.150%. Seven / eight damaged photos still had no overlap. Neither run meets the 85% structural target.

These results apply to the experimental screw-bag route. The brighter-end assumption, geometric projection and decision rules are engineered. Test errors informed development, so the results need independent validation. The main five-product inspector is unchanged.

## Reproduce

Run from the repository root with the vision dependencies installed. The evaluation refits the inventory models, reproduces the previous edge review from the archived alignment predictions and compares all options on the same 341 bags.

```sh
python -m normal_parts.shared_dense_second_end .artifacts/cross/screw_bag \
  42 shared_dense_axis_42.txt.xz 7 shared_dense_axis_7.txt.xz
python -m unittest tests.test_shared_dense_second_end
```

To save the final predictions, insert `--save-to /tmp` after the product folder.
The directory must exist and the output filenames must be unused. The [seed 42](shared_dense_second_end_42.txt.xz)
and [seed 7](shared_dense_second_end_7.txt.xz) archives each contain all 341 masks.
