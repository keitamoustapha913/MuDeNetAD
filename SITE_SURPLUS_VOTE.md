# When does a false extra component hide a length mismatch?

At seed 7 the [previous experiment](SITE_FRAME_CHOICE.md) had one logical case below 50% Dice. In screw bag 028 the detector flagged five compact parts where it expected four. This blocked the length comparison, even though the two elongated objects suggested a repeated length. The fifth candidate scored 1.07 against a cutoff of −0.135. Its three quarter turns scored approximately −0.7, −1.0 and −0.4. At seed 42 the detector already rejected the fifth candidate.

## Decision and control

The [optional review](normal_parts/site_surplus_vote.py) uses the existing neural patch detector, trained on healthy examples with rotations, and the [length exchange network](SITE_EXCHANGE_EXTENT.md). The detector learns its expected count and cutoff from normal photos. We keep a compact warning unless exactly one surplus candidate and an independent length exchange compete. We also skip rows whose marked area has changed since the compact prediction. Equal areas cannot guarantee equal masks.

Each expected candidate must pass the cutoff in at least three of four orientations. The weakest candidate must pass only in the original view. In that case we use the exchange outline. This voting rule was designed after inspecting a test error. The control chooses the exchange in any such conflict without checking rotated views.

## Evidence

Among the top four candidates on each of 60 healthy validation bags, 239 of 240 passed in all four views in each run. The remaining candidate passed three times at seed 42 and zero times at seed 7. A false fifth candidate on one healthy validation bag at seed 42 passed in every orientation. Rotations cannot resolve that error.

Across 341 test bags, 13 fifth candidates per seed passed in all four views. Only one originally accepted fifth candidate failed all three rotations, the disputed detection at seed 7. Both the control and the voting rule changed only this photo. There is no evidence here that voting beats simply giving the exchange priority.

| Logical bag 028 at seed 7 | Predicted pixels | Overlap with 2,633 annotated pixels | Dice |
|---|---:|---:|---:|
| Compact warning | 2,751 | 451 | 16.75% |
| Length exchange | 2,557 | 1,648 | 63.51% |

Mean logical Dice across 137 bags rose from 82.866% to 83.207% at seed 7. Seed 42 remained at 84.092%. All 561 logical cases now reach at least 50% Dice in each run. This does not imply perfect outlines. Structural misses and healthy alarms were unchanged.

We refitted the paired templates and exchange networks from disk and reproduced the upstream exchange and final review rows exactly for both seeds. We checked order, truth areas and overlap bounds for all three variants over 1,568 photos per seed, reusing upstream predictions. All 15 pooled targets passed in both runs. These are retrospective results.

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
python -m normal_parts.site_set_route "${roots[@]}" --surplus-vote
python -m unittest discover -s tests -p test_site_surplus_vote.py
```
