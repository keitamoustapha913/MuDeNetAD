# Can the detector choose individual connected pieces?

The [shape diagnostic](GROUP_CAPACITY.md) showed that separating disconnected parts of an appearance group could produce much better outlines if the right pieces were selected. We tested a network that learns this selection from healthy images. It uses no test masks during training or inference.

## What the model learns

We fit the [appearance encoder](moving_groups.py) on normal training cells, then connect neighboring cells with the same strongest class. Two cells must share an edge. A piece records its center, spread, area, number of shared edges, mean appearance, variation and class. The graph also records the mean appearance and class frequencies of adjacent pieces, weighting each neighbor by the number of shared cell edges. These are candidate regions. A single physical object can produce many pieces.

A small neural network contrasts genuine pieces with substitutions. A substitution retains the original geometry and neighbors but replaces appearance, variation and class using another training record. Half of donors are sampled from nearby area ranks. The rest can come from the entire collection. The geometry control zeros the neighbor information while retaining appearance and spatial features. At inference each piece is compared with the largest network score on healthy validation photographs.

The [inspector](piece_graph.py) returns only flagged pieces. A second evaluation expands every alarm to disconnected pieces in the same appearance class. Expansion keeps the same photographs flagged, isolating the effect on the outlines.

## Standalone results with unrestricted donor classes

Pooled Dice values are percentages with seed 42 followed by seed 7. The alarm column includes every alerted photograph, healthy or defective. Thresholds are fitted separately for each network.

| Product | Training pieces at 42 | Geometry logical | Neighbor logical | Neighbor structural | Neighbor alarms |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 33,813 | 5.90 / 15.11 | 0.00 / 0.05 | 0.00 / 0.69 | 0 / 14 |
| Breakfast box | 98,580 | 0.00 / 0.68 | 0.01 / 0.00 | 0.02 / 0.15 | 5 / 9 |
| Screw bag | 81,698 | 0.00 / 0.00 | 0.00 / 0.00 | 0.30 / 0.00 | 5 / 0 |
| Pushpins | 100,015 | 0.51 / 1.78 | 0.00 / 0.00 | 0.00 / 6.54 | 0 / 11 |
| Splicing connectors | 279,115 | 0.00 / 0.00 | 0.01 / 0.00 | 1.41 / 0.66 | 9 / 4 |

The scores are poor even when expanded to entire classes. On bottles at seed 7 with the geometry control, expansion improves logical Dice from 15.11% to 25.90% but reduces structural Dice from 7.62% to 6.59%. The main inspector is unchanged.

A synthetic swap can place two identical classes next to each other. In a genuine segmentation, adjacent pieces necessarily have different classes. This creates a shortcut that can help distinguish swaps while saying little about a real defect. The same-class donor control prevents this particular shortcut. The fixed validation maximum can also suppress genuine defects when individual normal fragments have extreme scores.

## Reproduction

Use the five directories in [inventory setup](LIVE_INVENTORY.md). The [records](piece_graph_results.txt) contain per-split scores, thresholds and annotated, overlapping and predicted areas for each nonempty prediction.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m piece_graph_check "$@" > /tmp/graph-rerun.txt
python -B -m unittest tests.test_piece_graph
```
