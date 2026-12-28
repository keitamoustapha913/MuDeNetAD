# When the same random seed selects a different part

The [layout experiment](SITE_REBASE.md) had a control score that differed from the [earlier center experiment](SITE_BEACON.md) by 0.32 percentage points. The discrepancy entered before the network started training.

## Replaying the difference

The detector ranks candidate centers by the amount of edge evidence supporting each one. The training code sometimes chooses a random rank and cuts a small patch around that center. If two candidates switch ranks, the same random number selects a different object.

We compared two saved sets of provisional positions on the same 372 healthy trays. Six photos had a pair of centers in reversed order. In one other photo a center moved two pixels. The two sets of bag positions matched. The compressed file normal_parts_site_votes.xz stores the derived positions for replay. It contains no test annotations.

We changed only the provisional tray positions used to create training crops and their target maps. We held the bag examples, initialization, input positions for alignment, test photos and evaluation procedure fixed. The following scores measure only the counting stage on 91 logical and 138 healthy tray photos.

| Training start | Changed crops out of 2,000 | Changed maps out of 2,000 | Earlier logical Dice | Later logical Dice |
|---|---:|---:|---:|---:|
| 42 | 3 | 4 | 92.6594% | 92.3380% |
| 7 | 1 | 2 | 92.3737% | 92.3536% |

These small changes were enough to reproduce the score difference. We cannot identify the original environmental cause of all seven changes from the saved coordinates alone.

## A more repeatable way to generate training examples

We compared the same training photos with OpenCV optimizations enabled and disabled. This separate experiment reproduced the same kinds of changes on two trays. It did not reproduce all seven historical differences.

The revised procedure compares squared lengths of integer image gradients before normalizing their directions. Equal edge strengths stay tied during selection. It orders the selected centers by vertical and then horizontal position before drawing a random crop. The network still learns from healthy examples.

| Tray training inputs | Photos with different centers or order | Changed crops, seeds 42 / 7 | Changed target maps, seeds 42 / 7 |
|---|---:|---:|---:|
| Original | 2 | 2 / 0 | 3 / 1 |
| Order by position only | 1 | 0 / 0 | 1 / 1 |
| Integer comparison and position order | 0 | 0 / 0 | 0 / 0 |

All three methods agreed across the two settings on the 360 bags. Only the center generation step ran under both settings. The training crops and maps were then generated under the same settings to isolate the effect of those centers. This comparison does not establish portability of the entire detector across machines.

## What happened to accuracy?

| Full pipeline on pushpins | Seed 42 | Seed 7 |
|---|---:|---:|
| Current logical Dice | 93.18% | 93.54% |
| Revised supervision | 92.96% | 93.36% |
| Before relearning the reference layout | 92.69% | 92.72% |

The five-product audit of the optional variant passed all 15 pooled thresholds at both starts. The revised tray results still exceed the earlier scores, with less improvement than the current version. The current benchmark remains unchanged. The new method is available through the stable option in normal_parts.site_rebase.groups. It only changes the training targets for the shared network. The original candidate generator still supplies the proposals at inference.

## Reproduction

Use the five collection directories in the order juice_bottle, breakfast_box, screw_bag, pushpins and splicing_connectors. The first two commands use the two collections selected for shared center training. The last audit combines fresh tray counts with the earlier results on all five products.

```bash
python -m normal_parts.site_votes "${roots[2]}" "${roots[3]}"
python -m normal_parts.site_stable_check "${roots[2]}" "${roots[3]}"
python -m normal_parts.site_stable_results "${roots[@]}"
python -m unittest tests.test_site_stable
```
