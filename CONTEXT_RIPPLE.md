# Finding weak repeating texture among familiar parts

After [learning to recognize truncated parts](CONTEXT_TRUNCATION.md), the three largest structural pixel errors in the reference run were 075 (7,189 extra or missing pixels), 068 (4,985) and 067 (4,957). The first already had a partial outline. The two complete misses were extra objects. We studied 067 because a faint spring produces a repeating pattern even where brightness alone gives little evidence of a separate object. Healthy screws also have a repeating surface.

## Learning when repetition is unusual

[Ripple](context_ripple.py) samples 160 patches per normal training photo. We add sinusoidal stripes at random angles, scales, phases, offsets and strengths to make 57,600 artificial positives paired with their originals. Two small neural networks learn from intensity, contrast, local differences and the strength, concentration and frequency of the strongest spectral peak. The synthetic pattern, 48-pixel window and frequency band are design choices. No object coordinates, part names or real damage masks enter training.

Each fit scans a grid with ten pixels between patch centers. We compare individual scores and their average. The printed edge of the bag produced recurring high scores. We subtract the positive part of the median healthy validation score near each location, allowing one grid step of displacement. Each map is averaged over neighborhoods of one, three or five grid points per side. The maximum over all 60 validation photos for each method sets its threshold, with zero as a lower limit.

The averaged three-by-three vote without spatial correction raised two healthy alarms. The corrected five-by-five vote fired on 067 alone. Its score of 1.915 was only slightly higher than the validation maximum of 1.872. Seed 42 alone also fired there, while seed 7 alone missed it. The result is sensitive to training variation.

## Drawing an outline

We compare covering the positive cluster with squares against following the texture itself. The latter estimates the strongest frequency and direction near the peak. It measures how strongly nearby pixels follow that wave relative to local contrast, then keeps the connected area above one third of the response at the selected center. These are engineered choices informed by inspecting this development photo.

| Outline on 067 | Correct pixels | Extra pixels | Pooled structural Dice on all bags |
|---|---:|---:|---:|
| Previous empty prediction | 0 | 0 | 59.248% |
| Squares with 10-pixel margin | 1,789 | 3,311 | 59.462% |
| Squares with 20-pixel margin | 2,451 | 6,649 | 59.063% |
| Follow the local frequency | 3,042 | 622 | 60.757% |

For practice assignment 31 and earlier seeds 7 and 7, physical overlap rose from 50 to 51 of 82 and mean physical Dice from 39.717% to 40.577%. Logical Dice stayed at 93.176%, combined Dice rose from 92.567% to 92.586% and all 122 healthy masks stayed empty. The sole change in all eight earlier configurations was 067. Their shared gain is evidence about one photo. This is a retrospective, optional check on empty masks. It has no demonstrated benefit on the other four products. Structural Dice remains below 85%.

## Reproduction

From the repository root with the vision environment active, refit both networks and compare their output with the archived proposal counts. The report holds all earlier stages fixed. It lists logical and structural overlap counts, healthy alarms, pooled and mean logical Dice, pooled and mean structural Dice, then combined Dice. The method key 2_5_trace selects the averaged classifiers, corrected five-by-five neighborhood and frequency outline. Omitted methods produced no proposals. Equal counts cannot prove pixel identity.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m context_ripple_check .artifacts/cross/screw_bag | cmp - context_ripple.txt
python -B -m context_ripple_report
python -B -m unittest tests.test_context_ripple tests.test_context_truncation
```
