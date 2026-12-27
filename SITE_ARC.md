# Keeping the outline of a thin bend

The earlier [bend network](SITE_BEND.md) compressed a 48 by 48 crop to a 12 by 12 prediction. On photo 076, the first run highlighted just 77 of 257 damaged pixels. We now combine early image details with the broader context and predict a 24 by 24 outline. A soft Dice loss on the simulated defects rewards covering the whole bend. This experiment changed resolution, architecture and loss together.

Two networks see the same healthy components. One practices on simulated bends, the other also sees shortened ends. Each must exceed its own highest healthy validation score on the photograph. The models can choose different views, so this is agreement on the alarm only. We use the bend specialist's mask when the inventory and dividers check passes. With no existing warning, both proposed areas must exceed one quarter of a typical component. The earlier [cut check](SITE_FRACTURE.md) still takes precedence for substantial losses.

| Pushpin structural localization | Seed 42 | Seed 7 | False alarms out of 138 |
|---|---:|---:|---:|
| Previous | 82.47% | 80.93% | 1 / 1 |
| Mixed practice alone | 83.07% | 80.41% | 4 / 6 |
| Bends alone | 83.11% | 81.24% | 2 / 3 |
| Both alarms and area check | 83.34% | 81.54% | 1 / 1 |

Mean structural Dice per damaged photo rose from 75.08% / 73.22% to 77.34% / 75.21%. Both runs missed one out of 81 damaged trays. Logical Dice stayed at 91.99%. The other products were unchanged. The experimental pipeline still passes 12 of 15 pooled targets. The decision rules were selected using development results and need blind testing.

## Reproduction

Run from the repository root with the five product paths in the roots array.

```bash
python -m normal_parts.site_bend_check "${roots[@]}" --fine
python -m normal_parts.site_bend_check "${roots[@]}" --fine --bend-only
python -m normal_parts.site_arc_results
python -m unittest tests.test_site_bend tests.test_site_arc
```

Both fresh neural refits matched the replay on 310 photos per seed. The check supplied prior mask areas, verified unchanged decisions and recounted overlap and area for replacements before the cut stage.
