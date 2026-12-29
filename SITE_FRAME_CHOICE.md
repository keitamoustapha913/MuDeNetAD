# Did the picture move or did the entire label move?

A fruit icon can shift inside a label. The whole label can also move with the fruit still centered. The first case needs a small warning and the second needs a much larger one.

## Training and decision

The [optional review](normal_parts/site_frame_choice.py) reuses [FrameRank](normal_parts/frame_rank.py). For each of 335 aligned healthy bottles, we compare the estimated label position with 12 random offsets from the learned search range. We hide the interior in each crop and shrink it to 24 by 24 pixels. Over 400 training steps the network learns to give a higher score to the aligned border. Comparing positions in the same photo keeps the juice variety constant.

When the detector suspects internal movement, the network compares the border at the position suggested by the icon with the border at the independently matched frame. If the icon position better explains the border, we let the ordinary whole-part check run. We only substitute a changed prediction carrying a whole-part movement alarm. The control always lets that check run. We keep later edits if the predicted area changed. Equal areas cannot guarantee identical masks.

## Paired replay

We refit the border networks and replayed all 330 bottle test photos at seeds 42 and 7 using existing motion detectors. We reused the previous results for the other four products. Only bottles reached this review. The case that prompted the experiment came from inspecting benchmark errors, so this is a retrospective check.

| Bottle logical Dice | Seed 42 | Seed 7 |
|---|---:|---:|
| Previous | 86.872% | 87.011% |
| Always try whole movement first | 85.962% | 86.500% |
| Learned border comparison | 86.872% | 87.293% |

Only logical bottle 053 changed at seed 7. The small prediction overlapped 1,759 of 18,346 annotated pixels. The replacement covered 17,449 of them with 17,914 predicted pixels. Dice rose from 17.50% to 96.24%. Seed 42 already identified the whole label. Four other photos kept their small warnings in both runs. Always favoring whole movement overmarked those photos.

We verified the original swap results against the previous replay and checked image order, annotated areas and overlap bounds for each method across all 1,568 photos per run. One logical case across all products remains below 50% Dice at seed 7, a screw bag. None do at seed 42.

Set the [five dataset roots](SITE_SWAP_INVENTORY.md#reproduction) and run

```bash
python -m normal_parts.site_set_route "${roots[@]}" --frame-choice
python -m unittest discover -s tests -p test_site_frame_choice.py
```
