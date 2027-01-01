# Following a discolored connection through paired components

The [earlier paired detector](SHARED_CASING.md) produced very different warnings on the same six damaged connectors when the training seed changed. In photo 067 the annotated wire covered 2,849 pixels. The two runs marked 17,787 and 54,928 pixels. On three pale wires the first run marked nothing. The original search for saturated pixels often selected the background mesh instead of the wire.

## Discover the connection color

For each learned pair we sample a strip around the midpoint along the direction from one component to the other. In each column we look for the brightest minimum over a seven-pixel square. Thin strands of mesh have dark gaps in that square. The median color of the selected points estimates the connection appearance.

We store the estimates from the first 96 healthy training images and find the largest nearest-neighbor distance among healthy validation estimates. A new color must be farther than twice that distance from the training set. A similar color must fill a three-pixel square in more than half the sampled columns. Missing pairs and existing whole-image warnings keep their earlier predictions.

## Learn where that color reappears

Each healthy pair supplies two samples. At either end we align a patch to the component center and the nearest visible trace. At each position we use linear regression to predict the three color channels from the connection color. The fraction of variation explained by the regression reveals two regions. The exposed region provides a width estimate. A separate region inside the casing supplies a rectangle for the visible end. The fit uses no defect masks or coordinates for the wire ends.

We compare three masks. The raw color check takes the largest connected region of similar pixels after removing small specks. The exposed check fits a fourth-degree curve to these pixels, rejects distant points and draws the path with the estimated width. The complete check also aligns a median healthy patch to each housing and transfers the interior rectangle.

## Results and limitations

Only six connector predictions changed in each run, all on damage photos 067 through 072. The complete check reduced the error on 067 to 621 pixels in both runs. Transferring the interior rectangle helped on four photos and hurt on 070 and 072 where the alignment could select a neighboring slot. On photo 071 even the complete check left 792 wrong pixels, slightly worse than the earlier 769 / 772. The two seeds still differ substantially on other defects.

The color model and the size and position of the two regions were fitted from healthy examples. The sampling distances, regression threshold, smoothing and decision rules are engineered. Test failures informed development. The result remains retrospective.

Each pair lists seeds 42 and 7. Healthy warnings stayed at 7 / 0 out of 119 and logical Dice stayed at 86.482 / 87.312%.

| Method | Structural Dice | Mean Dice per damaged photo | Damage overlap out of 85 | Combined Dice |
|---|---:|---:|---:|---:|
| Previous | 53.250 / 57.161% | 23.772 / 24.124% | 32 / 33 | 84.899 / 85.260% |
| Raw color | 56.313 / 67.976% | 27.241 / 26.681% | 35 / 33 | 85.133 / 86.210% |
| Exposed | 56.784 / 68.459% | 27.617 / 27.057% | 35 / 33 | 85.154 / 86.230% |
| Complete | 57.034 / 68.693% | 27.767 / 27.207% | 35 / 33 | 85.161 / 86.237% |

## Reproduction

The report fits the earlier inspector again for connectors and checks its pooled metrics and counts against the archive. The other four products reuse the earlier rows after declining the pair check. Run from the repository root in the project Python environment.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_conduit_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_conduit_42.txt) · [Seed 7 report](shared_conduit_7.txt)
