# Which end broke off?

After [separating foreign objects from familiar components](SITE_EXTRA_SHAPE.md), the detector missed 16 and 18 of 81 damaged trays. Some broken parts still had enough material to pass the count check. The earlier fragment model needed an existing warning and assumed the narrow extension remained attached. Both assumptions failed on broken grips.

## Finding a break

We first trained a small network on healthy silhouettes and artificially clipped examples. At seed 42 it recognized the fragment in 002 but scored 004, 019, 021, 022 and 028 below the strongest healthy validation response. It also responded to solid foreign objects. We kept the learned material representation and compared the retained shape to the complete healthy template.

The layout model supplies the expected number of objects. Among that many largest material regions, we inspect the three smallest for partial loss. Center the template on each and measure the best fraction covered across rotations in three-degree steps. We use the weakest match per photo and flag scores below 80% of the healthy validation median. One unusually poor match lowered the seed 42 validation minimum to 0.481. The median was 0.855, giving a limit of 0.684. Seed 7 gave a limit of 0.720.

## Reconstructing the missing end

The aligned median gray image from healthy training photos shows a narrow bright continuation past the material template. We estimate its outline from contrast with the surrounding background. We decline to fit if there is no reliable extension or the validation views do not yield components.

We test two explanations for the observed fragment. Either end can be missing. Each candidate keeps a portion of the template and rotates it around the observed material center. Evidence for a remaining extension comes from brightness along its predicted path relative to two nearby paths after subtracting the median background. The best fit determines which missing pixels to highlight. The detector can revise a prior fragment estimate or check a tray before the existing bent-tip detector. Unrelated inventory and color warnings retain priority.

We explored retained area factors of 1, 0.9 and 0.8, contrast weights of 0.15, 0.3 and 0.5, raw and background-subtracted intensities, and margins from zero to two pixels. With an approximate straight extension, the original area, background subtraction, weight 0.3 and one pixel of margin gave 64.249% and 64.281% pooled structural Dice. We retained the 0.8 factor, weight 0.3 and one-pixel margin and estimated the extension from healthy photos. The factors, search and decision rules are engineered. Test feedback informed these choices.

## Pushpin results

Each pair lists seeds 42 and 7 on the same 310 photos.

| Metric | Before | After |
|---|---:|---:|
| Pooled structural Dice | 60.093 / 60.471% | 66.657 / 67.236% |
| Mean structural Dice per damaged photo | 49.768 / 50.398% | 61.288 / 61.980% |
| Structural misses out of 81 | 16 / 18 | 4 / 6 |
| Healthy alarms out of 138 | 1 / 2 | 1 / 2 |
| Logical Dice | 91.390 / 91.620% | 91.390 / 91.620% |
| Combined Dice | 90.874 / 91.112% | 90.959 / 91.201% |

The replay changed 16 damaged photos in each run, recovering 12 complete misses. Small chips and faint foreign objects remain difficult. This is a retrospective benchmark, and both structural scores remain below 85%.

Run the [shared inventory command](SITE_INVENTORY_TOTALS.md#reproduction) on the pushpins directory without `--surface-patch`, then compare with and without `--break-check`. This option only runs on the fixed layout route.

Two fresh fits reproduced the aggregate area, overlap, Dice, misses and false alarms from the paired replay. A synthetic test exposed an ambiguity when multiple rows of an extension have equal length. Taking the median row fixed that case and left every replay mask unchanged at both seeds. The four other product rows retain their prior counts.
