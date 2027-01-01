# Finding a foreign part from its opening

The [earlier size check](SHARED_OUTSIZE.md) searched for large, compact outlines. It missed a large dark part and several irregular metal rings. Shadows and nearby objects interrupted the outside edge, but the opening inside each part still had a clear outline.

## How the detector learns

The [opening detector](normal_parts/shared_aperture.py) uses the region discovered from moving parts. It searches at several brightness thresholds for dark, nearly circular openings. It measures the radius of a circle of equal area. The alarm cutoff is the largest radius seen on healthy training and validation photos plus a one-pixel margin. Only blank predictions are eligible.

An opening tells us where to start looking. It does not tell us how far the surrounding material extends. For the first 96 healthy training photos, we match the largest opening to a previously discovered part and use that part's estimated silhouette as a training label. We sample brightness along 256 directions from the center. A small neural network sees seven brightness measurements and their locally standardized values. It learns to recognize the outer edge along each direction.

At inspection time we average the network's evidence across angles to estimate a typical radius. Each direction can then move toward a stronger nearby edge. The final outline follows those individual radii and excludes the opening. The controls use a single radius from the network or replace the network with brightness differences.

## Results

Both seeds obtained labels from 95 healthy training photos. The cutoff radius was 17.79 pixels. The three new methods all recovered photos 069, 075, 079 and 080. The differences between these methods come from outline quality. Each pair shows seeds 42 and 7.

| Method | Structural Dice | Mean per damaged photo | Combined Dice |
|---|---:|---:|---:|
| Previous | 50.186 / 49.767% | 25.758 / 25.381% | 91.506 / 90.583% |
| Learned circular outline | 58.874 / 58.508% | 29.542 / 29.164% | 91.591 / 90.670% |
| Brightness differences | 53.692 / 53.296% | 28.649 / 28.271% | 91.537 / 90.615% |
| Learned outline by direction | 59.901 / 59.540% | 29.931 / 29.551% | 91.605 / 90.684% |

The largest gain came from photo 075. Seed 42 recovered 9,344 of its 9,439 annotated pixels, with 500 incorrect pixels. Both runs now overlap 33 of 82 damaged photos and still miss 49. Logical Dice stayed at 92.079 / 91.153%, with one healthy warning in each run.

The photographs that motivated the design were inspected during development. This is a retrospective result. The opening search, scale limits, margin and angular smoothing are engineered. The network learns the outside boundary from approximate healthy silhouettes. Objects without a clear opening still need a different source of evidence.

## Reproduction

The [report](normal_parts/shared_aperture_report.py) checks for recurring moving parts on all five products. Only screw bags qualify. It fits the preceding inspector again, checks its pooled metrics and counts against the [previous archive](SHARED_OVERRUN.md) and evaluates all 341 bag photos. Other products retain their archived scores. Column four of active rows counts training photos that supplied usable boundary labels.

```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_aperture_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_aperture_42.txt) · [Seed 7 report](shared_aperture_7.txt)
