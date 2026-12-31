# Learning whether a crop is centered

The [film review](ITEM_FILM.md) checks how much foreground appears in a central square. A translucent layer can change the very colors used to make this decision. In the first simulation that rule discarded 15 of 174 otherwise detectable overlays. Removing the check also allowed a misplaced crop to overwrite a useful outline on box 017.

## Learning from healthy frames

The current item finder proposed three views per healthy training box. We used the 1,053 original views as positive examples of placement. For each one we moved its center by 30% to 100% of the estimated radius in a random direction. We resampled the shifted view from the source image, so no artificial borders were pasted onto the training crop. The labels describe the shift we applied. The item finder itself sometimes misses the true center.

A small neural network sees each crop at 12 by 12 pixels. It learns to distinguish shifted and original views with equal numbers of both classes. It sees no simulated film during training. During inspection, the detector accepts an item if both film scores pass the earlier foreground checks and the classifier favors the original placement. The previous central square is retained only for comparison. The new network makes a decision about placement and cannot move an item back into position.

## What changed in simulation

We generated a new film on each of 186 validation crops for each of three random seeds. All three sets share 62 source photos. The underlying film network had already used these healthy photos for calibration. Each cell below counts an overlay if it passed both film scores and the indicated placement check.

| Edit seed | Passed the film scores | Old center check | Learned check, seed 42 | Learned check, seed 7 |
|---|---:|---:|---:|---:|
| 111 | 174 | 159 | 173 | 173 |
| 231 | 171 | 155 | 170 | 170 |
| 347 | 172 | 155 | 171 | 171 |
| Total | 517 | 469 | 514 | 514 |

Mean Dice on the network output grid rose from 77.49% to 85.28%, counting rejected simulations as zero. We resampled whole source photos 5,000 times, preserving their three items and all random edits. The 95% bootstrap interval for the paired improvement was 5.28 to 10.39 percentage points. This measures simulated films before mapping an outline back onto the full photo.

The learned check also admitted fewer deliberately shifted crops. Across 558 shifts without overlays, the old check accepted 266. The two classifiers accepted 11 and 25. On the original 186 healthy validation crops the old check accepted all 186 and each classifier accepted 185. Both rejected the same view, which included a large part of the tray. Placement rejection in a healthy crop does not itself produce a defect alarm.

## Benchmark limits

Only breakfast boxes qualified for this inspection. The learned check rejected the candidate on box 017 and retained the four improved outlines on 013, 036, 048 and 070. This was a retrospective comparison on familiar photos. The shift sampling range, network input resolution and earlier foreground checks remain designed choices. The gain concerns simulated defects. The earlier real-image localization scores remain unchanged.

## Reproduce

From the repository root in the project environment, run the following commands. The first fits the film and placement networks. The second uses archived earlier pixel counts and checks both learned alternatives against the old center decision.

```bash
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -B -m normal_parts.item_alignment "${roots[@]}" | cmp - normal_parts_item_alignment_results.json
python -B -m normal_parts.item_alignment_results "${roots[@]}"
```
