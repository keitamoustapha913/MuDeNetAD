# When the part is present but its color is unusual

The [recount](SHARED_DENSE_RECOUNT.md) mistook an area away from the stained part in bag 041 for the missing item. Its new patch contained none of the 928 annotated stain pixels. The two color checks each recovered 916 of them in a 1,212-pixel outline.

The [experiment](normal_parts/shared_dense_repair.py) refits the earlier [shade detector](SHARED_SHADE.md) with the enclosure and part scale learned by the mobile inspector. No main-inspector masks are used.

1. Learn which colors occur at each brightness in the first 96 healthy training photos.
2. Fit a small neural network on healthy regions and artificial tints. It uses measurements of the size, intensity and shape of each unusual color region to decide how much weight to give it.
3. Compare the strongest raw and neural warnings against separate maxima from healthy photos. A preliminary check using just the 96 fit images and 60 validation photos raised an alarm on healthy test bag 081. We added the other 264 healthy training photos to calibration and retested the same benchmark. The extra photos change the cutoffs, not the network weights. This decision used test feedback.
4. Use the neural outline when available and otherwise the raw outline. A qualifying color warning replaces an inventory warning while preserving the regional coverage mask. The rule assumes one explanation is enough and may miss simultaneous faults.

## Results

The [full report](shared_dense_repair.txt) shows both seeds, 42 and 7. Only screw bags qualified. The first four rows retained 51 / 50 logical hits out of 137 and 80.192 / 80.043% pooled logical Dice. All rows raised zero / two alarms on 122 healthy test bags.

| Review | Physical hits / 82 | Mean structural Dice per photo | Pooled structural Dice | Pooled combined Dice |
|---|---:|---:|---:|---:|
| Recount alone | 12 / 12 | 5.723 / 5.570% | 4.410 / 7.587% | 76.667 / 76.927% |
| Raw color distance | 24 / 22 | 17.720 / 16.177% | 12.319 / 13.546% | 76.898 / 77.087% |
| Neural color score | 25 / 23 | 19.696 / 18.152% | 15.961 / 17.956% | 77.731 / 77.925% |
| Neural with raw fallback | 26 / 24 | 20.670 / 19.127% | 16.141 / 18.152% | 77.735 / 77.928% |
| Same fallback after joint substitution review | 25 / 23 | 21.156 / 19.124% | 37.009 / 26.014% | 78.205 / 76.202% |

The joint substitution review reduces pooled logical Dice to 78.927 / 77.452%. It also loses a physical hit. The large change in pooled structural Dice comes partly from removing broad false warnings. The neural score recovers one more photo per run than the raw score alone. Most physical defects are still missed.

In the report, `limit` on complete rows records the neural threshold. The raw fallback uses the threshold on the corresponding raw row. Replacement indices refer to sorted test paths. This standalone study leaves the main inspector unchanged.

## Reproduce

```bash
python -m normal_parts.shared_dense_repair ~/Downloads/juice_bottle \
  .artifacts/cross/{breakfast_box,screw_bag} \
  .artifacts/five/{pushpins,splicing_connectors}
python -m unittest tests.test_shared_dense_repair
```
