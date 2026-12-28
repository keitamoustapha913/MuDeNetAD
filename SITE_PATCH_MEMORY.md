# When does a local patch explain an oversized warning?

The [endpoint review](SITE_END_PROFILE.md) still left a 5,408-pixel alarm on bag 031 in seed 42. The annotation covered 929 pixels. Bright material on a thread was hard to separate from ordinary reflections by color alone. We asked whether that color normally occurs with the surrounding texture.

## A reference collection made from healthy patches

From each of 360 healthy training photos, sample 512 locations. In a 19-pixel square measure average green intensity, two channel differences, three measures of local variation, fine detail and the fraction of bright pixels. Round the scaled measurements to half steps and keep unique combinations. Each training seed samples its own collection.

Every fifth pixel in a new photo gets a distance to the nearest stored example using an approximate tree search. Average distances over three by three grid positions. The highest value must exceed all 60 healthy validation peaks. Interpolate the grid back to the photo and mark values above the median validation peak.

An existing warning can shrink only if the new patch is connected, covers less than three quarters of its area and overlaps it on at least a fifth of the new patch. This protects multi-part warnings such as logical case 064. With no existing warning, require the peak within one learned scale of a candidate center whose length is within half a scale of a normal length.

## What we compared

All comparisons used the same 341 bags per run. Values show seeds 42 and 7.

| Method | Structural Dice | Mean per damaged photo | Complete misses | Healthy alarms |
|---|---:|---:|---:|---:|
| Previous | 74.020 / 73.154% | 64.733 / 63.913% | 9 / 9 | 4 / 2 |
| New warnings based on area | 75.186 / 76.163% | 66.564 / 67.823% | 8 / 7 | 5 / 5 |
| New warnings based on neural context | 75.207 / 76.537% | 65.595 / 67.078% | 9 / 8 | 4 / 2 |
| New warnings based on learned lengths | 75.391 / 76.537% | 66.564 / 67.078% | 8 / 8 | 4 / 2 |

The area comparison required more active grid positions than any healthy validation photo. It raised alarms on reflections. For the neural comparison we trained a small convolutional classifier to distinguish the middle of healthy spans from their ends and surroundings using 352 reliable spans. We hid the center of each crop and averaged scores across rotations and reflections. This missed 020 in seed 42. The simpler length check preserved healthy and logical predictions in both runs and caught one additional damaged bag per run. The implemented option uses the length check.

On 031 the warnings shrank from 5,408 and 5,287 pixels to 1,188 and 1,123. Correct coverage dropped slightly from 901 pixels to 899 and 897. On 060 the first seed lost 79 correct pixels while the second gained 520. The newly detected cases were 020 in seed 42 and 022 in seed 7.

## Reproduction and limits

Run the [inventory command](SITE_INVENTORY_TOTALS.md#reproduction) on screw bags with `--faint-opening learned` in place of `--faint-opening anchored`, with and without `--patch-memory`. Other products retain their preceding results. The patch measurements, neighborhood sizes and decision rules are engineered. We inspected benchmark errors and tried different smoothing, overlap and size choices. This is a retrospective improvement and does not demonstrate fully neural discovery.

Refitting the patch collection from healthy images on the existing upstream span models reproduced all 341 prototype masks per seed.

Fresh training and evaluation from the original photos reproduced the aggregate pixel counts at both seeds with independent per-radius decisions. The subsequent [connected band comparison](SITE_ANCHORED_BAND.md) uses a separate paired replay.
