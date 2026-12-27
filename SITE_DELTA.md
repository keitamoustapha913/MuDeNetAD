# Finding small defects from local color changes

After [resizing existing warnings](SITE_SHADE.md), 147 / 140 of the 163 / 160 complete physical misses had no predicted pixels. A change to an existing outline cannot fix these. The median missed defect on bottles had only 307 / 306 pixels at the working resolution. We tested whether keeping the 640-pixel long edge and measuring differences from nearby colors could recover small marks.

## Same procedure on all five products

Subtract the average BGR color in an 11 or 41 pixel square from that in a 3 pixel square. This cancels a uniform brightness offset where colors do not clip. For each scale count normal training observations in bins four intensity levels wide per channel, clipping each difference to the range from −128 to 127. Score each bin by Euclidean distance in bin units to the nearest bin with at least five observations plus the reciprocal square root of one plus its count.

Average squared scores in 7 by 7 windows. Divide each map by its own highest response across good validation photos. Combine the two maps by geometric mean at the same pixel. Only review empty predictions. If the combined peak exceeds one, consider pixels exceeding 10% of that peak.

Some good bottle photos produced strong responses on sharp edges. We compared the grayscale standard deviation in an 11 pixel square at the peak with the highest corresponding deviation within ten pixels along each axis on each normal validation image. Keep the warning if at least 10% of the validation photos have comparable or greater contrast nearby. The intent is to flag unusual color changes at a familiar level of brightness contrast. This can suppress genuine high-contrast damage.

## Results across 1,568 photos

Pairs are upstream seeds 42 and 7. Both use the same deterministic contrast measurements. All variants retain previous nonempty predictions.

| Check | Structural Dice (%) | Mean per damaged photo (%) | Physical misses of 432 | Good alarms of 575 |
|---|---:|---:|---:|---:|
| Previous | 77.11 / 76.91 | 41.52 / 41.90 | 163 / 160 | 21 / 25 |
| Small neighborhood only | 77.06 / 76.86 | 43.18 / 43.80 | 145 / 140 | 43 / 47 |
| Large neighborhood only | 76.86 / 76.66 | 43.79 / 44.23 | 140 / 137 | 54 / 57 |
| Both scales | 77.14 / 76.94 | 43.08 / 43.74 | 150 / 145 | 28 / 32 |
| Both and contrast above normal median | 77.14 / 76.93 | 42.36 / 42.74 | 156 / 153 | 26 / 30 |
| Both and familiar contrast | 77.15 / 76.95 | 43.08 / 43.74 | 150 / 145 | 23 / 27 |

The familiar contrast check removed five additional false alarms in each run without losing any of the newly overlapping predictions. Each run recovered eight damaged bottles and one damaged pushpin tray. Connectors accounted for four / six recovered physical defects and two / one recovered logical defects. No previously missed bags or boxes were recovered. One good bottle and one good tray triggered new alarms. Pushpin pooled structural Dice rose from 57.81 / 53.38% to 58.16 / 53.74%.

Logical Dice reached 86.33 / 86.27%, combined Dice 85.54 / 85.49%. Both runs still pass 11 of 15 pooled targets. The small change in pooled scores reflects the small size of recovered defects. The normal distributions are learned, while the decision rule is hand-designed and informed by benchmark errors. This is a retrospective experiment.

## Reproduction

Run the check with the five dataset directories as arguments to regenerate the archive. Replay uses saved scores and pixel counts. The live entry point is `normal_parts.site_delta.inspect`.

```bash
python -m normal_parts.site_delta_check "${roots[@]}"
python -m normal_parts.site_delta_results
python -m unittest tests.test_site_delta
```

A second fit evaluated the 731 photos blank in at least one upstream run. All 26 above-threshold joint candidates matched the archive on peak, local contrast measurements, predicted area and overlap at the selected cutoff. Earlier predictions were replayed.
