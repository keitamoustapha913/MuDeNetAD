# Finding a wire that no longer meets its connector

A loose wire and a wrong connection can look similar. On damaged connector 030 the detector highlighted roughly 15,000 pixels in each run, while the actual damage occupied 2,741. On three other photographs a short gap went entirely unnoticed. Improving this distinction could remove a large error and recover several small defects.

## Learning where the wire should go

The [previous detector](STRAND.md) follows a thin path between two recurring parts. Only the connectors qualified when we repeated the initial discovery check across all five sets of normal images. A metal mesh sometimes looked like part of the path. Discounting changes in brightness when comparing colors reduced the largest apparent gap in the training examples from about 125 to 12 pixels.

The new model measures the distance between the visible tip and the edge of each part. It also measures how close the path comes to the outer sides. Training and validation photographs establish the largest normal gap and smallest normal margin, rounded outwards to whole pixels. For a suspicious end the model estimates its expected position from nine similar training examples using both part sizes, the opposite attachment and the color of the path. It learns how far normal paths bend at 64 positions along their length.

To find the contact inside the part, we give a small classifier two views of a normal end. One is centered on the observed attachment. The other comes from a different position where a path attached in another similarly sized training example. The network learns where appearance best distinguishes occupied and empty positions. It selects a small window inside the part. A control that used equally spaced shifts instead tended to highlight a broader area near the edge.

The model highlights the expected contact and the gap to the observed tip. For a path running past the side, it follows the displaced section until it returns within the normal range plus one path radius. A gap can fill an empty prediction. A sideways displacement can replace a broad warning. Predictions covering at least half the image take precedence because they can represent a global relationship error. The [detached fragment check](STRAND.md#follow-up-experiment-on-loose-material) also runs and takes priority over local attachment proposals.

These decisions still use engineering choices. The network learns the contact window. Nearest neighbors estimate its location. The path tracker, thresholds for choosing predictions and rules for drawing the final mask are human-designed. Test errors informed development.

## Results on 85 damaged connectors

Values show seed 42 followed by seed 7. Dice is in percent. The mean gives each damaged photograph equal weight.

| Method | Pooled structural Dice | Mean structural Dice | Complete misses |
|---|---:|---:|---:|
| Previous | 77.25 / 77.88 | 54.69 / 55.64 | 17 / 18 |
| Detached fragments alone added | 77.78 / 78.51 | 56.27 / 57.25 | 17 / 17 |
| Attachment check alone added | 79.18 / 79.88 | 57.70 / 58.64 | 13 / 14 |
| Both with equally spaced shifts | 79.26 / 80.03 | 57.99 / 58.93 | 13 / 13 |
| Both with learned alternative positions | **79.73 / 80.54** | **59.27 / 60.25** | **13 / 13** |

Using real alternative positions improved the outlines but recovered no extra photographs over the shifted comparison. The attachment check recovered 025, 026, 027 and 029 in both runs. On 030 the new mask covered 1,281 correct pixels out of 1,670 predicted. It still missed over half the true area. On 010 a gap proposal would have replaced a useful warning with a worse one. Keeping existing localized warnings for gaps avoids that regression.

Fresh integrated fits reproduced the selected route and all three pixel counts on 624 connector evaluations across the two runs. Earlier fits supplied the unchanged results for the other four products.

Logical Dice stayed at 93.93% and 94.15%. False alarms stayed at four and three out of 119 good connectors. Combined Dice reached 93.33% and 93.53%. Fitting the contact window with seed 123 and replaying it on both existing baselines produced 79.73% and 80.54% structural Dice after rounding. That sensitivity check changed only the new stage.

## Should two runs have to agree?

We counted photographs with a nonempty prediction in exactly one of the two runs. This measures whether an alarm occurred. It cannot establish spatial agreement when both masks are nonempty.

| Product | Good photographs flagged once | Damaged photographs flagged once | Of those, how many touched the defect? |
|---|---:|---:|---:|
| Juice bottle | 4 | 8 | 7 |
| Breakfast box | 3 | 7 | 6 |
| Screw bag | 6 | 9 | 4 |
| Pushpins | 4 | 8 | 8 |
| Splicing connectors | 3 | 0 | 0 |

Requiring both runs to raise an alarm would suppress 20 false alarms across the union of the runs. It would also discard the only correct localization on 25 damaged photographs and one logical case. We did not adopt this rule. The four bottle false alarms alone account for 50,775 pixels. Studying why they cover such large regions is a better next step than discarding every warning seen in only one run.

## Reproducing the comparison

Use the connector dataset as ROOT. Create separate directories for the normal and shifted runs. Run these commands from the repository root with the project environment active.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$OUT/normal" "$OUT/shifted"
for seed in 42 7 123; do
    python -m normal_parts.junction_check "$ROOT" "$seed" "$OUT/normal"
done
for seed in 42 7; do
    python -m normal_parts.junction_check "$ROOT" "$seed" "$OUT/shifted" --shifted
    python -m normal_parts.repeated_inspector_check "$seed" "$ROOT" "$OUT" --junction
done
python -m normal_parts.junction_results --live normal_parts_junction_live.json.xz
python -m normal_parts.junction_results --live normal_parts_junction_live.json.xz --disagreements
```

The last two commands read the committed archives. The stage archive groups individual JSON outputs by seed, dataset directory name and training method (normal or shifted). The integrated archive groups complete predictions by seed and dataset directory name. The verifier reconstructs each decision, checks earlier stages and compares the selected route and per-image truth, overlap and prediction counts. These counts do not prove pixel-for-pixel identity. The other four products reuse their previous verified fits.
