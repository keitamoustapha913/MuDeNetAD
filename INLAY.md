# Finding damage on tilted components

A chip can change the angle estimated from the outline of a connector. Comparing the resulting crop with an intact connector can put the wrong features side by side. The [earlier terminal check](BRIDGE_SURFACE.md) also summarized the colour of entire strips, which could hide a small damaged area.

## How we learned the surfaces

We reused the paired supports discovered in good photos. Only splicing connectors qualified in the earlier five-product discovery run. The algorithm takes no product name or component coordinates. It does assume two separated supports with recurring sizes.

1. Estimate each end's angle and size from its coloured area. Mirror the second end so both face the same direction. Use the learned depth, span width and recurring heights to size the crops.
2. Build an average colour mask for each recurring height from every fourth crop in the ordered training set. This samples the first end of alternating pairs. Refine each template twice. For each end, search rotations from −40° to 40° in 5° steps and translations by correlation, then refine the match with OpenCV's ECC alignment. Sample the original image with the composed transform so fine features are interpolated only once.
3. Learn the typical brightness and colour intensity at each aligned location using both ends. Two small convolutional networks compare these references with the observed crop and predict a damage mask. Training uses simulated marks and fragments from good components. Run A uses starts 42 and 7. Run B uses 13 and 31.
4. Calculate the highest single pixel score and the largest sum of positive scores over a connected region. Each has a separate maximum on good validation photos. Use the larger relative exceedance if it clears its normal maximum by more than 25%. Expand the region by one pixel and map it back to the original photograph. Keep existing nonempty predictions.

## How much did alignment help?

The table gives every one of the 85 physically damaged connectors equal weight. The last column counts alarms on 119 good connectors. Each pair shows A / B.

| Method | Mean structural Dice | Complete misses | Good alarms |
|---|---:|---:|---:|
| Previous detector | 57.16% / 58.50% | 23 / 20 | 0 / 0 |
| Local refinement without rotation search, retrained | 57.20% / 63.00% | 22 / 15 | 1 / 1 |
| Rotation search with colour loss alone | 62.17% / 63.51% | 17 / 14 | 3 / 3 |
| Neural connected region score | 62.64% / 62.54% | 16 / 15 | 0 / 0 |
| Neural peak score | 63.01% / 64.02% | 16 / 14 | 0 / 0 |
| Both neural scores, no margin | 65.39% / 65.87% | 12 / 10 | 6 / 9 |
| Both neural scores, 25% margin | **65.12% / 65.08%** | **13 / 12** | **0 / 0** |

Both runs recovered the same eight cases. Run A also recovered photos 013 and 036. On photo 021 the defect covered just 169 pixels. The two masks covered 138 and 137 of those pixels, predicting 168 and 183 in total. Some recovered outlines remain incomplete. On photo 032 both runs covered about a third of the marked area.

Connector pooled structural Dice increased from 87.57% and 86.72% to 88.29% and 87.31%. Each complete five-product replay missed 61 of 432 damaged photos. No logical prediction or good-photo alarm changed. The other four products retained their archived predictions.

Repeated training from the same aligned training data and a fresh fit from the original photos produced byte-identical compressed counts for both search runs. Benchmark failures guided the design and boundary selection. The results need independent evaluation.

## Reproduce

From the repository root with the vision environment active, use the following commands. The last two replay the committed counts without training.

```bash
for run in 42 7; do
    for kind in local search; do
        python -m normal_parts.inlay_check .artifacts/five/splicing_connectors /tmp/inlay "$run" "$kind"
    done
done
python -m normal_parts.inlay_results /tmp/inlay
python -m normal_parts.inlay_results
python -m normal_parts.five_product_audit
```
