# Which physical errors cost the most per photograph?

The [integrated inspector](PAIRED_LIVE.md) averaged 74.92% and 74.79% Dice across 432 damaged photographs. Even perfect recovery of every zero-overlap case would raise those means only to 79.09% and 79.18%. Most lost accuracy comes from imprecise outlines on photos where the detector already found some damage.

The [diagnostic](physical_headroom.py) uses the annotations to calculate three hypothetical changes. For photos with overlap, **grow** adds every missed defect pixel and keeps every false positive. **Trim** removes every false positive while preserving all omissions. **Recover** replaces only zero-overlap predictions with perfect masks. These are idealized limits for those operations. They cannot be applied by an inspector without knowing the answer.

For each photo and each operation, we take the smaller gain across the two seeds before averaging. This measures the opportunity common to both runs, in percentage points of mean per-photo Dice. Gains are separate and should not be added.

| Collection | Photos | Grow | Trim | Recover |
|---|---:|---:|---:|---:|
| Juice bottles | 94 | 10.07 | 8.45 | 3.19 |
| Breakfast boxes | 90 | 14.32 | 8.99 | 7.78 |
| Screw bags | 82 | 9.01 | 7.58 | 4.88 |
| Pushpins | 81 | 8.57 | 10.03 | 0.00 |
| Splicing connectors | 85 | 13.04 | 6.88 | 4.71 |
| All | 432 | 11.06 | 8.39 | 4.17 |

Breakfast boxes and connectors are the strongest candidates for learning to complete partial warnings. Pushpins have more scope for trimming. Uniformly widening every mask could cause harm. A useful experiment should learn which neighboring pixels share the suspected defect's appearance, compare against plain dilation, and measure regressions on logical and healthy photos too. These measurements establish the error pattern, leaving the visual cause to be tested.

Run `python3 -B physical_headroom.py` from the repository root with both paired exports. The two lists per collection give the mean baseline and the three possible gains at seeds 42 and 7, followed by the shared gains. Run `python3 -B -m unittest tests.test_physical_headroom` for arithmetic and pairing checks.
