# How many pieces are actually visible?

The [overlap experiment](SHARED_RESIDUAL_LABELS.md) compared the two best matches. Both runs still missed 31 of 137 logical defects in screw bags. On several missed photos the bag held three elongated parts. Stopping at two matches meant the inspector could see a perfectly normal pair and ignore the extra piece. Even when it noticed a mismatch it could highlight only the ends.

## Learn an inventory from healthy photos

The [count experiment](normal_parts/shared_residual_count.py) continues the search after two matches and estimates the usual count from the most frequent number of candidates in the first 96 healthy training photos. It still uses the earlier two-length model to generate proposals and estimate sizes. That model checks whether a short and a long match typically occur together. Removing the two-match limit from the search does not remove that assumption from the full pipeline.

A long bright reflection can look like an extra piece. We use surface texture to check the match.

1. Rotate each proposed region so its long axis runs horizontally. Measure changes in brightness along the original full-resolution rows. A Fourier transform measures how strongly each spacing repeats. We use both a central strip and a wider strip.
2. Use the highest-ranked candidates up to the usual count as tentative positive examples. Shift their sampling regions to either side and include lower-ranked matches as tentative negatives. No one marks up the pieces by hand. A neighboring piece can contaminate a shifted example.
3. Train a small neural network to distinguish the two sets of frequency measurements. In parallel, identify frequency ranges where the strongest peak regularly appears in tentative positives. No thread spacing is specified.
4. Multiply the network score by the ratio of the strongest peak inside those ranges to the strongest outside. A score above 0.5 keeps the candidate. Accept the inventory only if at least 80% of healthy training and validation photos separately reproduce its count and the most frequent training size mix has that total.
5. On a surplus, rank the surviving parts by the earlier network's long-part probability. Allocate at least the usual number to each size group. Highlight all members of each overrepresented group. If two short pieces look alike, either could be the extra one.

The new warning can replace the earlier endpoint prediction when there is a surplus. An existing compact inventory or missing-material warning takes precedence. The same eligibility checks run on five products. Only screw bags reached the elongated-part stage.

## What the controls measure

The [report](shared_residual_count_results.txt) includes the earlier overlap adjustment as the reference. Raw uses every retained match. Peak uses just the dominant frequency. Neural uses just the network's surface score. All combines the two texture checks. These four controls highlight every accepted candidate when their count is too high. Template highlights only overrepresented groups using the original template sizes. Complete assigns groups using the learned size probabilities and the expected inventory.

## Results on screw bags

Both runs inferred a usual count of two elongated pieces and a mix of one short and one long. The combined texture check found exactly two pieces in 95 of 96 training bags in both runs and in 60 and 59 of 60 validation bags. These are counts, so they cannot prove that the correct pieces were selected.

Entries show seeds 42 and 7 on the same test photos. Hits require at least one correctly highlighted pixel among the 137 logically defective photos. Mean logical Dice gives each of these photos equal weight. Healthy alarms count photos among 122 healthy test bags.

| Method | Logical hits | Mean logical Dice | Pooled logical Dice | Combined Dice | Healthy alarms |
|---|---:|---:|---:|---:|---:|
| Previous overlap adjustment | 106 / 106 | 62.247 / 61.488% | 90.271 / 89.285% | 87.545 / 87.423% | 1 / 0 |
| Raw matches | 116 / 118 | 66.142 / 65.208% | 89.604 / 88.169% | 86.124 / 85.344% | 12 / 15 |
| Frequency peak alone | 115 / 114 | 66.940 / 65.936% | 90.445 / 89.471% | 87.682 / 87.618% | 1 / 0 |
| Neural texture alone | 115 / 116 | 66.117 / 66.783% | 90.363 / 89.384% | 87.658 / 87.480% | 1 / 2 |
| Combined texture, all pieces | 115 / 115 | 67.057 / 66.425% | 90.480 / 89.499% | 87.769 / 87.647% | 1 / 0 |
| Template size groups | 115 / 115 | 67.525 / 66.596% | 90.602 / 89.572% | 87.882 / 87.714% | 1 / 0 |
| Learned size groups | 115 / 115 | 67.921 / 67.163% | 90.675 / 89.669% | 87.952 / 87.809% | 1 / 0 |

Raw counting found more defects but raised alarms on 12 and 15 healthy bags. Texture filtering removed most of those false alarms. Selecting the overrepresented size group improved the outlines without finding additional photos. A simple frequency check was already competitive. The strongest evidence for the neural size review is the improvement over the template size groups on identical detections.

Each run recovered nine logical photos and lost no earlier hits. Among those nine, median Dice improved from 62.311 / 61.173% when highlighting every piece to 77.380 / 74.150% with learned groups. In each run eight of the nine exceeded 50% Dice and two exceeded 80%. Highlighting all pieces put all nine above 50%, so the group assignment sometimes picked the wrong pieces.

## What remains unresolved?

The earlier and final models both touched just 4 of 82 physical defects per run. Structural Dice stayed at 1.637 / 2.126%. Raw counting touched 18 / 21 and scored 8.393 / 9.887%, partly because unfamiliar objects triggered broad warnings. Rejecting a candidate as an inventory item can discard evidence of a foreign object. A separate local appearance check should examine what remains unexplained.

Two earlier seed 42 predictions on damaged bags 017 and 041 each highlighted 146,170 pixels. Their annotations cover just 697 and 928 pixels. In both photos the fourth compact part scored below its healthy minimum and the detector treated it as missing. Distinguishing damaged pieces from absent ones is important before combining the two kinds of warnings.

The standalone model still uses shape assumptions, fixed search settings and manually chosen decision rules. Reviewing benchmark failures informed development. The two runs check repeatability on the same images. No unfamiliar product was evaluated and the main inspector is unchanged.

## Reproduction

The [evaluation](normal_parts/shared_residual_count_report.py) checks the archived overlap scores and inactive collections. Each result starts with collection, seed and compact count. Inventory rows give the inferred elongated count, expected short and long counts, and training and validation count agreement. Change rows give method, newly recovered logical hits, recoveries above 50% and 80% Dice, their median Dice over all recoveries, and lost hits. Method rows give logical Dice and hits, structural Dice and hits, combined Dice, healthy alarms and mean logical Dice per photo. Scores are percentages.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m normal_parts.shared_residual_count_report verify \
  ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
  .artifacts/five/pushpins .artifacts/five/splicing_connectors
python -B -m unittest tests.test_shared_residual_count
```
