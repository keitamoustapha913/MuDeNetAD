# A faint extra part behind the visible inventory

On screw bag 067, the [previous detector](SITE_ARC_TEXTURE.md) found the expected inventory and returned an empty mask. The extra part had a repeating surface texture but was much dimmer than ordinary hardware. Its 4,957 annotated pixels made this the largest complete structural miss in both runs.

## Learning to review a texture warning

The existing frequency comparison looks for nearby patches with a strong repetition in the same direction. It works inside the area inferred from compact parts and excludes bright regions. The new review uses the 98th percentile of training brightness sampled at four-pixel intervals inside that area as the upper limit.

We collected aligned pairs from 166 normal training images. We overlaid one randomly rotated part on each of 360 normal bags using a random opacity between 15% and 55%. For each original and modified image the network sees a proposed region's size, brightness and local detail, along with measurements from the surrounding area. Its target is the fraction of the proposal covered by the synthetic part. Original photos have a zero target.

The new score multiplies the frequency response by the network's predicted fraction. We require more evidence than on any of 60 unmodified validation photos. A previous warning takes precedence. The frequency comparison draws the outline. The network decides how much confidence to give it. The frequency range, simulation, proposal method and decision rule are engineered.

## Real-photo replay

Each pair shows seeds 42 and 7 on the same 341 bags. The direct controls use the same proposals and preserve prior warnings.

| Review | Structural Dice | Mean per damaged photo | Healthy alarms out of 122 |
|---|---:|---:|---:|
| Previous | 68.516 / 67.492% | 60.313 / 59.249% | 4 / 2 |
| Frequency above validation maximum | 69.531 / 64.495% | 61.103 / 60.048% | 4 / 3 |
| Frequency above 1.5 times maximum | 69.531 / 68.517% | 61.103 / 60.048% | 4 / 2 |
| Learned review | 69.531 / 68.517% | 61.103 / 60.048% | 4 / 2 |

The learned review changed only 067, covering 2,840 and 2,858 correct pixels in warnings of 3,806 and 3,768 pixels. Both runs now miss 11 of 82 damaged bags. The stricter direct control produced the same real-photo masks. We cannot attribute that gain exclusively to neural learning.

## Synthetic check

For a separate stress test we used 29 aligned validation pairs to add one faint part to each of the 60 validation photos at 30% opacity. Both models saw the same additions, generated with the first run's templates and seed 42. We evaluated the new stage alone so prior predictions could not hide its failures. The backgrounds were also used for calibration. This is a development check, not an independent test.

| Review | Photos with any correct pixel | Mean Dice over all 60 |
|---|---:|---:|
| Frequency above validation maximum | 1 / 11 | 0.865 / 8.507% |
| Frequency above 1.5 times maximum | 0 / 0 | 0 / 0% |
| Learned review | 5 / 10 | 3.889 / 8.151% |

Most synthetic additions were still missed. In the exploratory fit, some normal training scores also exceeded the validation limit. We explored multiple features, neural models and thresholds using the same benchmark. The observed improvement rests on a single real example.

## Verification

The new review was refitted from normal photos using the existing fitted mobile models. Both replays reproduced every output mask from the exploratory comparison. The other four products retain their preceding results. To reproduce, compare the [inventory command](SITE_INVENTORY_TOTALS.md#reproduction) on screw bags omitting `--smooth-span learned`, with and without `--dim-span`. Run the synthetic comparison separately.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m normal_parts.site_dim_span_check .artifacts/cross/screw_bag
```

All 1,185 site tests passed after correcting interpolation at the edges of simulated parts. Refitting with the corrected simulator left all real-photo masks unchanged.
