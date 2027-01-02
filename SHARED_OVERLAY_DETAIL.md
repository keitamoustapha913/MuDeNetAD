# Why small translucent strips were being missed

The [overlay check](SHARED_OVERLAY.md) first draws a map of possible damage. Three small networks then review that map before the inspector raises an alarm. The second training run reached only 66 of the 191 smallest simulated strips, compared with 141 of the 190 largest.

Imagine shrinking a photo until a narrow strip and the surface beside it share one pixel. Their colors blend together. The same thing can happen when a reviewer compresses a warning map. We tested whether keeping more detail would help and whether it would also make harmless reflections look suspicious.

## What changed

We kept the first network, the 40 by 40 response maps, the 474 clean calibration crops and the outline rule unchanged. We compared four ways of training the reviewers.

| Report row | Grid seen by the reviewers | Synthetic training examples |
|---|---:|---:|
| original | 10 by 10 | 186 |
| more | 10 by 10 | 744 |
| detail | 14 by 14 | 186 |
| joint | 14 by 14 | 744 |

The 744 examples contain the original 186 edits plus three new random edits for each of the same 186 healthy validation crops. The first 186 determine the outline cutoff for every comparison. Each reviewer still trains for 400 updates. The finer grid changes both spatial detail and the number of input weights, so this experiment cannot isolate those two effects. No real defect annotations enter training.

## What happened on simulated strips?

We used 763 other crops from 255 healthy photos. The first set of edits helped guide development. After selecting the joint setting, we evaluated it on a second set of randomly placed strips on those same crops. Each pair shows training seeds 42 and 7. A hit requires at least one correct pixel after drawing the final outline. The mean includes zero for every miss.

| Reviewer | Clean crop alarms | First set hits | First set mean Dice | Fresh placements hit | Fresh mean Dice |
|---|---:|---:|---:|---:|---:|
| Original | 2 / 3 | 553 / 441 | 66.214 / 53.624% | 567 / 433 | 68.167 / 52.944% |
| More examples | 2 / 2 | 551 / 421 | 65.847 / 51.269% | 569 / 404 | 68.348 / 49.435% |
| Finer grid | 2 / 6 | 565 / 545 | 67.530 / 65.689% | 588 / 518 | 70.544 / 62.833% |
| Both changes | 2 / 3 | 580 / 534 | 69.166 / 64.371% | 591 / 529 | 70.879 / 64.080% |

On fresh placements the joint reviewer recovered 29 and 101 missed strips, while losing five earlier hits in each run. That gives **24 and 96 additional hits**. Among the 191 smallest new strips, hits rose from 91 to 105 and from 51 to 83. The second run still missed 108 of those 191 small strips.

More examples alone reduced sensitivity in the second run. The finer grid alone added false alarms. Together the changes improved mean Dice in both trials at the original clean alarm counts. Other pilots included local convolutional reviewers, extra color inputs and harder negative sampling. They could raise sensitivity, but repeatedly mistook healthy reflections for damage.

## What happened on real products?

**Every final test mask stayed unchanged.** Only breakfast boxes qualified for this check. The finer grid alone raised alarms on four additional healthy boxes in the second run. Adding the extra training examples eliminated those four alarms. Both joint runs preserved the earlier detection of box 013. The remaining 11 and 16 damaged boxes still had no correctly highlighted pixels.

The gain is limited to simulated overlays. Both edit sets use the same generator and healthy backgrounds. We investigated failures on this benchmark and selected the grid and training mix retrospectively. The system still uses engineered candidate selection and fusion. These experiments do not establish improvement on unfamiliar real defects or products.

## Verification and reproduction

We reloaded the earlier overlay network and pre-overlay masks, then refit the reviewers from the source photos. We checked eligibility on all five collections. The four ineligible products retained their archived scores. A separate replay from saved response maps checked all 550 box masks and the synthetic comparisons.

The [seed 42](shared_overlay_detail_42.txt) and [seed 7](shared_overlay_detail_7.txt) reports use the [standard columns](SHARED_INNER_LANDMARK.md#reproduction). Prior precedes overlay inspection. Original reproduces the previous overlay inspector. The [simulation report](shared_overlay_detail_challenge.txt) lists seed, trial, method, cutoff, crop count, clean alarms, hits and mean Dice. Paired rows list seed, paired, trial, gained hits, lost hits, smallest group size, original hits and joint hits. We sort by edited pixel count, preserve input order for ties and split into four groups as evenly as possible.

To also regenerate the earlier predictions and retrain the initial overlay network, run from the project root.

```bash
set -eo pipefail
tmp=$(mktemp -d)
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .artifacts/vision/bin/python -B \
    -m normal_parts.shared_overlay_detail_report "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} \
    .artifacts/five/{pushpins,splicing_connectors} 2>"$tmp/$seed.log" \
    | diff -u "shared_overlay_detail_${seed}.txt" -
done
grep -hE '^[0-9]+ (paired|overlay|fresh) ' "$tmp/"{42,7}.log \
  | diff -u shared_overlay_detail_challenge.txt -
```
