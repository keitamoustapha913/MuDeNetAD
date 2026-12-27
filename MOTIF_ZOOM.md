# Learning the outline of an unusually large part

A solid warning around a metal part can cover the background visible through its opening. In other cases the warning only covers the brightest surface and leaves the rim unmarked. We tested whether a network could learn the difference using normal images.

## What the network learns

The existing mobile inventory search finds patches that repeat in normal images. We align those patches and average reflections of their median appearance. Thresholding that template gives a first estimate of the object. Each pixel receives a signed distance to its boundary, positive inside and negative outside. Any opening in the learned shape has negative distances too.

We vary the boundary, shift the centre, change the texture and illumination, and paste these synthetic examples onto crops from the 360 good training photographs. A small convolutional network sees brightness, local detail and the original distance map. It predicts the altered shape. We know the training mask because we generated the change.

At inference, we search for enlarged copies of the template and normalize the best matching patch to the training scale. The network predicts which pixels belong to the part. We transfer that prediction back to the original photograph and expand it by two pixels to recover narrow edges.

Only existing warnings can change. A match above the maximum correlation on 60 normal validation images qualifies directly. For a weaker match above the 90th percentile, we require at least twice the template width and a prior warning area between one third and twice the scaled template square. These are engineering choices. The rule only compares sizes and cannot guarantee that both warnings cover the same object.

## What changed on the benchmark

| Method | Screw-bag structural Dice, seed 42 | Seed 7 |
|---|---:|---:|
| Previous detector | 71.87% | 70.82% |
| Fixed template | 72.31% | 70.12% |
| Wider fixed template | 73.04% | 70.90% |
| Neural outline alone | 76.47% | 73.77% |
| Neural outline with expansion, strongest matches only | 74.38% | 73.14% |
| Neural outline with expansion, both match rules | **77.61%** | **75.06%** |

Both runs improved Dice on the same seven photographs out of 341 bags. Across those seven, extra highlighted pixels fell from 19,221 to 2,730 and from 15,150 to 2,807. Missed pixels fell from 5,334 to 2,003 and 2,400. Some individual outlines lost coverage while becoming more precise. The remaining 334 predictions per run were unchanged in the count replay.

Mean structural Dice across 82 damaged bags rose from 56.37% to 58.06% and from 56.49% to 57.98%. Both runs still missed 20 damaged bags entirely. Neither run changed any logical result or raised an alarm on a good bag. A method that only refines existing warnings cannot recover an empty prediction.

Across five products the pooled physical score reached 85.11% and 85.37%. Screw bags still fall short of the individual 85% target. The five-product comparison reuses archived counts for earlier stages. The test examples guided development, so an independent evaluation is still needed.

## Reproduce

Run from the repository root in the vision environment with one CPU thread per process.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
    python -m normal_parts.motif_zoom_check .artifacts/cross/screw_bag /tmp/zoom "$seed"
done
python -m normal_parts.motif_zoom_results /tmp/zoom
python -m unittest tests.test_motif_zoom
```

Fresh fits from the normal photographs reproduced the calibration scores and all four candidate pixel counts for every test image at both seeds. This checks counts, not pixel-by-pixel identity of masks.

Running `python -m normal_parts.motif_zoom_results` without a directory replays the committed counts. The check fits the template and network from normal data before measuring test overlap. The replay uses the same decision function as inference and checks image identities and reference pixel counts against the earlier archive.
