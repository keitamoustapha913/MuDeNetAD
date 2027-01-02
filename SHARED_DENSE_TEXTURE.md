# What if the threads are too faint to see?

The [line detector](SHARED_DENSE_LINES.md) missed faint objects in bags 067 and 077. In bag 076 it highlighted 6,443 pixels away from the actual defect. The dark object had a repeating surface, but the pattern was too faint to pass the usual texture check.

## Two ways to recognize a repeating surface

The [spacing check](normal_parts/shared_rhythm.py) looks for neighboring patches with stripes pointing in the same direction. It measures how many stripes fit in a 32-pixel window. For each spacing, we compare the strength of the pattern with the strongest examples from 96 healthy training photos and 60 validation photos. This recovered bags 067 and 077. Lowering the strength requirement also exposed ordinary packaging texture.

The [dimming network](normal_parts/shared_dense_texture.py) considers weaker patterns when at least eight patches agree closely on direction. It samples brightness across the pattern and learns from three measurements.

- How closely spaced are the stripes?
- How bright is the surface on average?
- How much does brightness vary across it?

We made examples of dim surfaces by multiplying brightness and contrast by the same random factor, leaving the spacing unchanged. A small neural network learned to distinguish the original measurements from their dimmed copies. It received no annotated defects.

## Why the first result was fragile

With 96 training photos, the two usual seeds picked out bag 076. In an exploratory check across ten seeds only five picked it out. Using only common spacings to set the threshold caused four more healthy alarms per run. Training on all 360 healthy bags and keeping one threshold for every spacing missed 076 in all ten runs.

We therefore compared patterns at the same spacing. For each spacing, we measured the highest network score on the 360 healthy training photos and 60 healthy validation photos, then repeated the measurement with brightness and contrast reduced by 25%. The midpoint between those scores became the warning threshold. We skip spacings absent from the healthy reference.

We also checked whether contrast itself fell below the healthy minimum for that spacing. This protects existing predictions from replacement when a surface looks dark but has ordinary contrast. For a confirmed warning we use the existing texture outline code to follow the repeating surface and estimate the ends.

## Results on 341 bags

Pairs give seeds 42 and 7 from the [full report](shared_dense_texture.txt). A hit requires one overlapping pixel. The mean includes zero for a complete miss.

| Method | Physical hits out of 82 | Mean structural Dice | Pooled structural Dice |
|---|---:|---:|---:|
| Previous | 55 / 52 | 47.185 / 44.625% | 65.996 / 60.419% |
| Spacing alone | 57 / 54 | 49.241 / 46.680% | 68.273 / 62.632% |
| Spacing plus dimming by frequency | 57 / 54 | 49.066 / 46.504% | 68.324 / 62.676% |
| With contrast confirmation | 58 / 55 | 49.906 / 47.346% | 69.995 / 64.138% |

Comparing like spacings found 076 in all ten dimming runs. In five of them it also replaced a correct warning on 079 with a patch elsewhere. Contrast confirmation prevented that replacement every time. The eight extra seeds retrained only the dimming network. They used the same photographs and do not test generalization.

Logical hits stayed at 130 / 117 of 137. Healthy alarms stayed at 1 / 2 of 122. Combined pooled Dice reached 92.723 / 92.249%. The experimental inspector still missed 24 / 27 damaged bags. The dimming improvement comes from one photo. It replaced a completely misplaced warning with a mask covering 914 of 1,552 defect pixels. The result does not establish that a neural model is necessary.

The frequency ranges, simulation strength, contrast confirmation and outline rules are engineered. Test errors informed development. This study applies to the inventory route, which selected only screw bags. The main five-product inspector is unchanged.

## Reproduce

The report starts from the committed rim masks and refits the line check. In the output, `frequent` and `all` use the smaller training set. The three full training comparisons are `global`, `per_band` and `confirmed`. The extra `dim_only` lines give test indices in sorted path order. Indices 335 and 338 correspond to structural photos 076 and 079.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .artifacts/vision/bin/python -B \
  -m normal_parts.shared_dense_texture_report .artifacts/cross/screw_bag \
  42 shared_dense_rim_42.txt.xz 7 shared_dense_rim_7.txt.xz
```

To save the confirmed predictions, insert `--save-to /tmp` after the product directory. The destination directory must exist and both output paths must be new. The committed archives for [seed 42](shared_dense_texture_42.txt.xz) and [seed 7](shared_dense_texture_7.txt.xz) contain the 341 test masks each.
