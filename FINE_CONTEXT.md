# Can finer decisions recover small defects?

The [resolution study](ZONE_CAPACITY.md) showed why a detector that paints entire zones cannot reach the structural goals. Here we trained a small convolutional network that makes a decision every three pixels in the 640-pixel-long evaluation image. We applied the same procedure separately to each product without naming its parts or supplying coordinates.

The input includes the local color, its deviation from the healthy training average at that location and the healthy variation. During training we take 24 by 24 tile crops and either change their color or blend in part of another crop. A soft ellipse controls the affected area. The training mask requires a visible change as well as being inside the ellipse. The network learns to predict those masks over 500 steps. The model sees only local neighborhoods and a location-specific reference. It has no explicit inventory or long-distance relationship mechanism.

An alarm requires exceeding the largest response in healthy validation. We grow it over connected positive scores, capped at the alarm threshold if the threshold is negative. To isolate the effect of output resolution, we use the same predicted mask at all three scales. We combine groups of two by two or four by four decisions with at least half the votes required. This tests the loss from coarsening an existing prediction. It does not compare networks trained at different resolutions.

## Structural pooled Dice

Percentages are seed 42 followed by seed 7. These are standalone development results.

| Product | 12 pixels | 6 pixels | 3 pixels |
|---|---:|---:|---:|
| Juice bottle | 6.13 / 11.04 | 6.65 / 11.32 | 6.40 / 10.94 |
| Breakfast box | 2.17 / 0.53 | 2.29 / 0.55 | 2.25 / 0.53 |
| Screw bag | 7.79 / 13.56 | 8.10 / 13.62 | 8.42 / 13.87 |
| Pushpins | 17.32 / 13.49 | 20.84 / 15.96 | 22.30 / 16.96 |
| Splicing connectors | 0.00 / 0.21 | 0.00 / 0.24 | 0.00 / 0.24 |

Mean structural Dice across 432 damaged photographs rose from 5.08 / 3.37% with 12-pixel output to 5.78 / 3.68% with three-pixel output. All three resolutions touched damage on only 39 / 27 photographs. Finer boundaries cannot recover an absent alarm.

The [audit](fine_context_audit.py) reconstructed the scores from nonempty alerts. When we applied the three-pixel output only to empty baseline predictions, it added 18 / 7 healthy alarms and no warnings on additional defective images. The baseline uses the fresh seed 42 counts and the base column of the paired seed 7 run. The integrated inspector remains unchanged.

## Reproduction

In the vision environment, supply the five product directories in the Bash array `roots`. The two runs print uncompressed JSON lines. The audit accepts both plain and compressed reports.

```bash
for seed in 42 7
do
    python -B -m fine_context_check "$seed" "${roots[@]}"
done
python -B -m fine_context_audit five_fresh_42.txt paired_fresh_7.txt fine_context_42.txt.xz fine_context_7.txt.xz
python -B -m unittest tests.test_fine_context tests.test_zone_capacity
```

The [healthy patch and ranking study](FINE_RANKING.md) examines why most damaged photos still have no alarm.
