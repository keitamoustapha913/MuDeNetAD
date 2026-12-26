# Finding an extra object when all expected parts are present

The earlier [component check](ISLAND_APPEARANCE.md) expected the same number of separated objects as in normal images. It skipped its appearance check when the count changed. In connector photograph 049, the previous detector covered only 22 of 7,795 annotated pixels at seed 42. A third object sat between two ordinary components.

## What changed

We ran the same discovery procedure on all five normal training sets. Only splicing connectors met its stability criteria. The initial foreground threshold comes from brightness statistics. Centers and their variation come from normal images. When more objects appear, a minimum-cost assignment matches expected positions to observed centers, accounting for the usual movement at each position. Unassigned objects are candidates.

We compared three sizes of foreground search. The selected rule checks the original scale, then half the radius if no candidate qualifies. An object must exceed the largest surplus area on the normal training and validation images at that scale. Its short-to-long side ratio must reach the minimum among the expected objects in normal training images. This excluded a long crossing of two wires in logical example 057. To refine the outline, we grow the interior back toward its boundary within the candidate rectangle.

A small convolutional network also learns to segment the expected components. Its training masks come from the normal interior shapes. It sees brightness and local contrast, with no supplied product coordinates. We evaluate connected regions at three network thresholds, match the largest candidates to expected locations and calibrate unmatched area on good validation images.

The spatial check takes precedence. Otherwise we use the wider neural outline if at least 10% of it also passes the strict threshold and the loose area exceeds twice the largest validation limit. We accept it only on an empty prediction or when the previous warning exceeds four times that area. The multipliers, scale selection and decision order were selected using benchmark feedback.

## Development results

Each pair gives seeds 42 / 7. Scores are percentages. Spatial assignment uses the same deterministic predictions at both seeds. The preceding detector and the neural segmenter are trained separately at each seed.

| Connector method | Logical Dice | Structural Dice | Combined Dice | Mean structural Dice per damaged image | Complete misses of 85 | Good images flagged |
|---|---:|---:|---:|---:|---:|---:|
| Previous | 93.93 / 94.01 | 66.94 / 71.69 | 92.47 / 92.82 | 45.01 / 45.88 | 26 / 29 | 4 / 3 |
| Spatial assignment | 93.93 / 94.01 | 73.10 / 76.00 | 92.85 / 93.09 | 49.19 / 48.20 | 25 / 29 | 4 / 3 |
| Loose network replacing prior masks whenever it fires | 93.87 / 93.84 | 70.49 / 75.32 | 92.67 / 92.94 | 46.90 / 46.90 | 24 / 28 | 7 / 5 |
| Spatial then selective neural check | 93.93 / 94.01 | 73.11 / 77.76 | 92.85 / 93.22 | 49.80 / 49.71 | 24 / 27 | 4 / 3 |

Only five and six photographs changed. Spatial assignment covered 7,573 pixels of example 049 in both runs. The network recovered damage in example 043 at both seeds and in example 035 at seed 7. The gain is concentrated in a few examples. On example 048 at seed 7, overlap increased but the outline expanded enough to reduce Dice. Blind evaluation and further work on missed small defects remain necessary.

## Reproduce

Use `SurplusInspector` from `normal_parts.island_surplus` for the spatial comparison and `SegmentInspector` from `normal_parts.island_segment` for the combined detector. Both expose `learn(train, val, seed).predict(image)`. The first pass below identifies the normal layouts that qualify for neural training.

```bash
set -eo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
out=$(mktemp -d)
python -m normal_parts.island_surplus_check "$out" "${roots[@]}"
python -m normal_parts.island_surplus_results "$out" | cmp - <(xz -dc normal_parts_island_surplus_results.json.xz)
for seed in 42 7; do
    python -m normal_parts.island_segment_check "${roots[4]}" "$seed" "$out"
done
python -m normal_parts.island_segment_results "$out" | cmp - <(xz -dc normal_parts_island_segment_results.json.xz)
python -m normal_parts.island_surplus_results
python -m normal_parts.island_segment_results
python -m unittest tests.test_island_surplus
```

The spatial result key is `cascade_shape`. The combined result key is `selected`. Both reports replay the [verified earlier counts](PAIRED_NOVELTY.md#checking-the-five-product-comparison) on unchanged images.

## Integrated checks

Fresh full fits of the spatial inspector matched the route and every predicted, annotated and overlapping pixel count for both seeds on the 312 connector photographs. The other four products abstained during foreground discovery and retain the prior results. Per-image counts can agree even if some pixel locations differ.

To reproduce the integrated spatial run, use `python -m normal_parts.repeated_inspector_check "$seed" .artifacts/five/splicing_connectors "$out" --surplus` for seeds 42 and 7. Use a fresh directory for `--segment` to fit the combined model. The archives map seed strings to records keyed by product name. Run `python -m normal_parts.island_surplus_results --live normal_parts_surplus_live.json.xz` to check the spatial comparison.


## Sensitivity to neural training

We trained just the segmenter again at seed 123 and replayed those proposals against each existing detector. Originally, strong and loose masks only needed to occur in the same image. On flipped connector 062, one strong pixel let a spurious 186-pixel proposal displace the earlier warning. The warning then missed the entire defect. Requiring strong support inside at least 10% of the loose mask prevented this replacement. This rule came from reviewing that failure. It needs independent testing.

| Segmenter and decision | Prior seed 42 structural Dice | Prior seed 7 structural Dice |
|---|---:|---:|
| Seed 123 with image-level agreement | 71.63% | 76.23% |
| Seed 123 with overlapping support | 73.12% | 77.76% |
| Matching segmenter seed with overlapping support | 73.11% | 77.76% |

With the revised decision the third segmenter also recovered 043 in both comparisons and 035 with the seed 7 prior. Retraining all three segmenters reproduced the initial mask counts at the three thresholds. The extra intersection counts allow the stricter decision to be checked. The comparison tests sensitivity to the segmenter seed only.

Run `python -m normal_parts.island_segment_results --alternate normal_parts_island_segment_123.json.xz` and compare `image_agreement` with `selected`. To regenerate the alternate record, run the segmenter check above with seed 123. The compressed archive wraps the raw JSON record under the product name.

Fresh integrated runs with the revised overlap rule matched the expected route and per-image counts on all 624 connector evaluations. Run `python -m normal_parts.island_segment_results --live normal_parts_segment_live.json.xz` to verify these counts alongside the unchanged products. The two main seeds produced the same counts before and after the overlap correction. The sensitivity check above used a third seed for the segmenter alone.
