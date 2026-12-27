# Does the same detail appear on a good product?

A pair of [shared surface networks](FLANK.md) flagged the leaf on an ordinary bottle label and a reflection along the glass. A printed leaf can shift from one photo to the next. Comparing it with the same position in a good photo may compare the leaf with the plain label underneath.

## How the check works

1. Preserve every nonempty prediction. For an empty prediction, ask two networks for their strongest regions. Require overlap and at least one response above its normal validation limit.
2. Use the first network's early convolutional layers to describe local colour and detail with 16 numbers. Store the same features on the normal training images sampled for the spatial reference. No product names or component coordinates enter the comparison.
3. Sample up to 32 positions across the union of the proposed regions. For each, look for the closest match in the normal bank within 16 feature positions in each direction, equivalent to 32 image pixels. Different positions may match different photos. Average the Euclidean distances.
4. Calculate this distance on the union of the strongest proposals for every good validation image, including weak proposals. Require a test distance above the largest validation distance in the collection. If accepted, return the union.

The same procedure runs on all products. Pushpins had no eligible proposals in either pair. The first pair also had none for screw bags. The comparison only needs to run where the proposal stage passed.

## What changed on 1,568 test photos?

Run A uses baseline 42 with network seeds 42 and 7. Run B uses baseline 7 with seeds 13 and 31. The table counts complete physical misses among 432 damaged products and alarms among 575 good products.

| Method | Misses A / B | Good alarms A / B | Mean physical Dice A / B |
|---|---:|---:|---:|
| Before shared surface correction | 78 / 77 | 2 / 1 | 64.41% / 64.06% |
| Overlap and either network above cutoff | 73 / 72 | 5 / 10 | 64.97% / 64.66% |
| Also compare features at fixed positions | 78 / 77 | 3 / 2 | 64.41% / 64.06% |
| Search nearby positions with the second network | 75 / 74 | 3 / 2 | 64.78% / 64.37% |
| Search nearby positions with the first network | **74 / 72** | **2 / 2** | **64.84% / 64.66%** |

Both runs recovered breakfast boxes 025 and 043 and connector 044. A also recovered box 042. B recovered box 033 and bottle 065. The printed leaf on good bottle 074 found a close match. The reflection on good bottle 056 still triggered an alarm in B. Neither run changed any defective logical prediction. Good-photo alarms count against all pooled scores.

We retained the first network as the feature source for the experimental detector. Both runs gained physical overlap and mean Dice while keeping all 15 pooled targets. This choice accepts one additional good-photo alarm in B. The gains were small and sometimes partial. On connector 044, A covered 90 of 438 marked pixels and B covered 50. Swapping the surface pairs across baselines recovered four physical defects in each case with one additional good alarm for baseline 42 and none for baseline 7.

These are retrospective comparisons. Test failures motivated the change and informed the decision to retain it. We have no blind generalization result. The search radius, candidate selection and decision rules remain engineered. Local matches do not establish that the network understands component identity.

## Reproduction

Run in the vision environment. The first two commands use the saved distances and the per-photo counts from the previous paired surface experiment. The audit checks both retained runs. To recompute distances, preserve the order of the five training collections. The check verifies proposal scores and areas against the paired surface archive before replay.

```bash
python -m normal_parts.familiar_results
python -m normal_parts.familiar_results --peer
python -m normal_parts.five_product_audit
python -m unittest tests.test_familiar tests.test_flank tests.test_five_product_audit

roots=(.artifacts/five/splicing_connectors .artifacts/cross/breakfast_box .artifacts/five/pushpins .artifacts/cross/screw_bag "$HOME/Downloads/juice_bottle")
python -m normal_parts.familiar_check /tmp/nearby "${roots[@]}"
python -m normal_parts.familiar_results /tmp/nearby
python -m normal_parts.familiar_check --peer /tmp/nearby-peer "${roots[@]}"
python -m normal_parts.familiar_results --peer /tmp/nearby-peer
```
