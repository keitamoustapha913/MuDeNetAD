# Is a part missing, or has it lost its color?

The [link detector](SHARED_LINK.md) normally finds two bright parts. Sometimes it finds just one. Inspecting its errors showed why. A loose wire can have a missing partner, and a damaged casing can lose the color that made it easy to find. Both leave one obvious bright part. They need different outlines.

## Learning to see the casing

We train a small neural network on the first 96 healthy images. The [pair detector](SHARED_PAIRSPAN.md) supplies positive examples near the two centers and negative examples far away. The network gets grayscale intensity, local averages of intensity and squared intensity, and the darkest and brightest neighbors. This lets it recognize foreground from brightness and texture even when the expected color disappears.

The model estimates the main direction of the pair from healthy center differences. From the two largest foreground regions it learns median area, length along that direction and fraction of strongly colored pixels. The same eligibility checks run on all five collections. Only connectors qualified. No product names or annotated part coordinates enter training.

When a single colored region remains, the detector looks toward its expected partner.

- A substantial foreground region with less than half the usual colored fraction triggers an outline around its convex hull. If its color looks normal, the earlier prediction stands.
- With no substantial partner, the detector finds the far tip of the colored trace. It measures where the trace leaves the visible part and transfers that offset to the loose tip. The new outline uses the visible part's transverse size and the median length learned from healthy parts.
- Missing trace evidence or an existing whole-image alarm leaves the earlier mask intact.

The network learns foreground membership. The sampling distances, morphology, thresholds and outline construction remain engineered. The method assumes one preferred pair direction and a visible trace. An unrelated bright object could displace the estimated tip. Test failures informed this retrospective design.

## Connector results

Each pair of scores shows seeds 42 and 7. The unconditional control skips the foreground presence check and tries to place a missing part whenever the trace permits. The missing-only control checks for foreground but keeps the prior prediction on discolored parts.

| Method | Logical Dice | Structural Dice | Combined Dice | Structural overlap out of 85 |
|---|---:|---:|---:|---:|
| Previous | 84.477 / 83.210% | 16.695 / 21.104% | 81.281 / 79.165% | 23 / 26 |
| Unconditional transfer | 86.482 / 87.312% | 41.081 / 44.447% | 83.845 / 84.197% | 40 / 41 |
| Missing only | 86.482 / 87.312% | 16.695 / 21.104% | 83.138 / 82.834% | 23 / 26 |
| Complete | 86.482 / 87.312% | 53.250 / 57.161% | 84.899 / 85.260% | 32 / 33 |

Unconditional transfer touched eight more damaged photos in each run, often by covering a large area. The complete model achieved higher structural overlap quality both pooled and averaged by photo. Mean structural Dice per damaged photo reached only 23.772 / 24.124%, compared with 22.587 / 22.912% for unconditional transfer. Healthy alarms stayed at 7 / 0. Logical overlap reached 91 / 90 out of 108. The remaining damage misses warrant a separate check for small local changes within visible parts.

## Reproduction

The report fits the earlier inspector again for connectors and checks its pooled metrics and counts against the archive. The other four products reuse the earlier rows after declining the pair check. Run from the repository root in the project Python environment.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_casing_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_casing_42.txt) · [Seed 7 report](shared_casing_7.txt)
