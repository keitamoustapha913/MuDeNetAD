# Do these two parts belong together?

After the [connection experiment](PATH_MATERIAL.md), the only logical miss was screw bag 012 in run 7. Both screws were long. The previous length alignment score in run 42 was 0.5741 against a threshold of 0.5573. Run 7 required 0.5751. Its template confidence of 0.5741 capped the score even for a perfectly confident classifier. The endpoint model already had a useful outline available. Lowering a cutoff on the basis of this test photo would say little about the relationship between the parts.

## Training on pairs

The [optional inspector](normal_parts/pair_compatibility.py) uses the existing discovery of two recurring lengths with one of each in the most common healthy inventory. Only screw bags qualified. It aligns each candidate to examples from training. A shared convolutional network encodes the two crops. The sum and absolute difference of their features let the model judge the pair in either order.

We assemble pairs from healthy crops. Each crop appears in both a mixed and a repeated length pair. The first experiment scored bag 012 at 2.24 / 7.85, below the maximum healthy scores of 14.22 / 11.51 across 329 aligned pairs. It missed the bag in both runs.

Eight healthy training photos had two separate candidates of apparently equal length. We replace 16 of 64 compatible pairs in each training batch with examples sampled from these difficult photos. The other 48 and all 64 incompatible pairs come from the balanced exercise. The learned score must exceed zero and the highest healthy score for the same proposed length. The calibration pool is small. Only two apparent short pairs and nine apparent long pairs qualified across training and validation.

| Measurement | Run 42 | Run 7 |
|---|---:|---:|
| Short pair limit | 10.31 | 9.02 |
| Long pair limit | 0.00 | 4.86 |
| Score on bag 012 | 5.07 | 12.29 |
| New proposals before checking existing masks | 33 | 28 |
| Changed predictions | 0 | 1 |

A separate masked inventory model predicts the expected length given the other component. The earlier direction network and joint alignment project both potential extensions. A nonempty earlier prediction always takes priority. Run 42 already had an outline. Run 7 recovered 2,262 of 2,805 annotated pixels with 2,566 predicted, giving 84.23% Dice. Mean logical Dice per bag rose from 85.89% to 86.51% in run 7.

## Does the network use both appearances?

The [exchange check](normal_parts/pair_exchange.py) found 49 validation photos with a stable pair. We paired each crop with one from the preceding photo, wrapping around at the start. Identical sets of individual crops appear on the two sides of the comparison. The table counts raw positive scores before calibration or inventory checks. Reversing the inputs preserved all scores exactly.

| Pair type | Expected response | Run 42 positive | Run 7 positive |
|---|---|---:|---:|
| Short and long | Compatible | 2/49 | 0/49 |
| Long and short from different source combinations | Compatible | 2/49 | 1/49 |
| Both short | Incompatible | 47/49 | 49/49 |
| Both long | Incompatible | 49/49 | 49/49 |

This is a synthetic diagnostic using automatically assigned length classes. It reuses validation images. The final system still relies on engineered contour proposals, alignment and projection. Test failures influenced the investigation. Earlier counts are archived, and the [five-product results](FIVE_PRODUCT_PROGRESS.md#checking-pairs-of-mobile-parts) remain retrospective.

## Reproduction

Run in the vision environment from the repository root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
roots=(~/Downloads/juice_bottle .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -m normal_parts.pair_compatibility "${roots[@]}" | cmp - normal_parts_pair_compatibility_results.json
python -m normal_parts.pair_compatibility_results "${roots[@]}"
python -m normal_parts.pair_exchange .artifacts/cross/screw_bag
python -m unittest tests.test_pair_compatibility
```

The archive stores eligible calibration counts, limits and proposals for each seed. Each proposal includes its inferred length class, score, annotated area, overlap and predicted area after a PNG round trip.
