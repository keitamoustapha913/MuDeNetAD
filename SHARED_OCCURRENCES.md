# Do the same number of parts appear in healthy photographs?

The [appearance groups](SHARED_ROLE_CONTEXT.md) measured how much of a pattern appeared. Two touching items can look like one large region. Here we look for distinct repeated centers and test whether their counts stay stable as they move.

## Learning without supplied coordinates or counts

We run the same [discovery procedure](normal_parts/shared_occurrences.py) separately on the first 96 healthy training images of each collection. It receives no product names, part labels, component coordinates or expected counts.

1. Reduce the image to 128 by 96 grayscale samples. At four patch sizes, subtract the patch mean and average quarter-turn rotations. This favors patterns that keep their appearance when rotated.
2. Cluster the 2,000 strongest examples from 20 healthy photos into 16 templates per size. Scan the first 24 photos with each template and keep distinct local peaks. Select the largest median score drop between consecutive ranks, considering counts from two to twenty.
3. Treat the highest ranked patches up to that count as provisional examples. Train a small convolutional classifier to distinguish those patches from the remaining candidates. Repeat with the network's own strongest responses as training examples, retaining earlier crops.
4. Put the counting threshold halfway between the median scores immediately before and after the selected drop. Require the exact count in at least 80% of both healthy training and validation photos before attempting localization.

The earlier [moving patch detector](SHARED_ROAMING.md) also used ranked matches. Here we cluster patches across photos, remove the minimum movement rule, expand the rank search and test the resulting counts directly. The rotation prior, patch sizes, rank range and stability requirement remain engineered.

## Does the pattern recur?

Pairs show neural seeds 42 and 7. The template column is a separate control before neural training. Unstable numbers are candidate ranks only. For example, the bottle result gives no evidence that a bottle contains thirteen parts.

| Product | Candidate count | Template agreement on healthy validation photos | Neural agreement | Accepted |
|---|---:|---:|---:|---|
| Juice bottle | 13 | 15 of 54 | 12 / 22 of 54 | No |
| Breakfast box | 20 | 16 of 62 | 14 / 13 of 62 | No |
| Screw bag | 4 | 51 of 60 | 57 / 57 of 60 | Yes |
| Pushpins | 4 | 22 of 69 | 15 / 15 of 69 | No |
| Splicing connectors | 2 | 16 of 60 | 10 / 11 of 60 | No |

On the 122 separate healthy test bags, agreement rose from 119 with the template to 120 and 121 with the network. The selected centers moved a median of about 13 grid cells between consecutive training photos, measuring each center against its nearest neighbor in the previous photo. The patch was 11 cells wide.

## From count to location

The [localization comparison](normal_parts/shared_occurrences_report.py) uses a stricter decision than the counting threshold. A shortage requires a fourth response below the weakest fourth match seen in training. A surplus requires a fifth response above the strongest fifth training match. Both ranks follow from the discovered count.

For a shortage the mask covers the convex hull of healthy center positions expanded by half a patch. This estimates a plausible search area for a missing object. For a surplus we highlight the five candidate centers because the detector has no evidence identifying which single item was added. The fine scan evaluates the same learned filters at half-cell intervals and recalibrates the two limits on training photos.

| Standalone screw bag method | Logical Dice | Logical hits / 137 | Structural Dice | Combined Dice | Healthy alarms / 122 |
|---|---:|---:|---:|---:|---:|
| Template | 20.218% | 21 | 0.565% | 19.286% | 1 |
| Network | 27.917 / 28.077% | 24 / 24 | 0.979 / 0.740% | 25.683 / 27.286% | 0 / 0 |
| Network with finer scan | 28.604 / 28.563% | 25 / 24 | 1.402 / 1.429% | 27.474 / 27.747% | 0 / 0 |

A hit requires any correct pixel. Most of the gain over the template came from neural classification. Finer scanning added 0.687 and 0.486 points of logical Dice. The extra sampling recovered a new logical photo only in the first run. Physical damage can suppress a response and cause an inappropriate shortage warning.

Counting a single family cannot distinguish a substitution that leaves its total unchanged. The next test is to learn whether the discovered patches separate into types with stable individual counts. Other products still need a reliable way of finding individual parts. The shared hybrid inspector remains unchanged. This was retrospective development on familiar data.

## Reproduction

The [count report](shared_occurrences_counts.txt) lists product, seed (zero for templates), width, candidate count, median gap, center movement, exact agreements on training, validation and healthy test images, then counts of logical photos below and above the candidate count. The [localization report](shared_occurrences_localization.txt) lists product, seed, candidate count, scan mode, logical Dice and hits, structural Dice and hits, combined Dice and healthy alarms. Inactive rows skipped localization. Dice is in percent.

```sh
for study in shared_occurrences shared_occurrences_report; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts."$study" verify \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```
