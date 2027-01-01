# Which component is extra?

After the [connection color study](SHARED_CONDUIT.md), two photos of extra components still accounted for 30,941 / 28,979 wrong pixels. The masks included large sections of the wire and both expected components. A third colored region alone was ambiguous. Two wires together also produced a third region in a logical anomaly photo.

## Match the pair and learn the missing margin

When the color detector finds three candidates, we evaluate all three possible pairs using the [network trained to predict separation](SHARED_PAIRSPAN.md). The closest agreement between expected and observed separation selects the pair. We require a unique match within the existing tolerance.

The remaining candidate must lie inside a foreground region predicted by the [grayscale network](SHARED_CASING.md). That check rejects the doubled wire. We fit a rotated rectangle around the highly colored material at native resolution. On healthy components we compare this rectangle with the extent of the neural foreground along the same axes. The median differences were 36.41 pixels along the pair direction and 16 pixels across it. We add the first margin toward the neural foreground center and split the transverse margin equally.

The method assumes rectangular parts with a colored region offset to one side. The matching rule, morphology and projection are engineered. Both test photos informed development and the two training runs used the same photos.

## Results

Each pair lists seeds 42 and 7. Only damage photos 049 and 050 changed. Neither was a complete miss before this change. Healthy and logical predictions stayed identical.

| Method | Structural Dice | Mean Dice per damaged photo | Combined Dice |
|---|---:|---:|---:|
| Previous | 57.034 / 68.693% | 27.767 / 27.207% | 85.161 / 86.237% |
| Colored rectangle | 58.343 / 70.934% | 28.259 / 27.660% | 85.362 / 86.427% |
| Neural foreground | 59.358 / 72.058% | 28.662 / 28.080% | 85.410 / 86.477% |
| Learned margins | 59.850 / 72.560% | 28.840 / 28.241% | 85.437 / 86.502% |

The final masks covered 7,785 of 7,795 annotated pixels on 049 and 7,781 of 7,784 on 050. The two outlines still included 702 and 691 excess pixels. Overlap remains limited to 35 / 33 of 85 damaged connectors.

## Reproduction

The report fits the earlier inspector again for connectors and checks its pooled metrics and counts against the archive. The other four products reuse the earlier rows after declining the pair check. Run from the repository root in the project Python environment.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_unpaired_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_unpaired_42.txt) · [Seed 7 report](shared_unpaired_7.txt)
