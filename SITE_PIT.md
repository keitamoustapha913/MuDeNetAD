# When does a dark center indicate damage?

Several [remaining misses](FIVE_PRODUCT_PROGRESS.md) looked like small holes in fruit. A normal stem can also appear very dark. On healthy box 064, two groups of networks agreed that the center looked damaged. Rejecting uncertain component locations suppressed that warning but also lost damaged box 071.

## Learning from healthy components

We reused the [landmark selection](SITE_MANIFOLD.md) based on normal confidence scores. Only breakfast boxes qualified. The following steps use the same normalized 96 by 96 crops for any qualifying collection.

1. Find local brightness minima. Measure color and texture in seven rings around each minimum.
2. Train four small neural classifiers on healthy examples and artificial dark patches at random positions. Train another four with a higher chance of changing an existing dark spot. This second group also uses smaller patches, a wider color range, more training steps and stronger feature noise.
3. For each group, average the four raw predictions. Require both averages to exceed their respective maximum on healthy training and validation examples at the same candidate. Normally the component must be at least as confidently located as the weakest accepted validation component.
4. Check for two separated dark regions. For each region measure the surrounding brightness difference relative to its own brightness. Learn the highest second contrast on healthy components that score above the strongest spare landmark. If a pair exceeds that limit and overlaps a joint neural warning, allow the pair even when the stricter confidence check fails.
5. Outline connected dark pixels relative to the surrounding brightness. Only fill a previously empty prediction.

The highest second contrast was about 0.65 on healthy training and validation crops. It reached 0.80 on damaged box 071 and 0.26 on healthy box 064. The closer the two minima are, the more likely they represent a single dark region. We impose a minimum separation of 16 crop pixels. That choice, search radii and outline rules are hand-designed. Test errors informed this development.

## Where did the gains come from?

| Box | Marked pixels | Predicted pixels | Overlap | Dice |
|---|---:|---:|---:|---:|
| 060 | 506 | 501 | 369 | 73.29% |
| 071 | 550 | 799 | 468 | 69.38% |

The first run previously missed both photos. The second already had a prediction on 060 and kept it. Both recovered 071. Agreement without the location check flagged healthy 064 and found only 113 of the 550 pixels on 071. The pair check alone produced the same outline on 071, so this example does not establish an advantage for neural confirmation. It missed 060.

Both runs share the landmark model. Seeds 42 and 7 change the simulated damage and classifier fits. These gains depend on two benchmark photographs. A blind test is still needed.

## Reproduction

Run in the vision environment with the extracted product directories. The first command fits the new stage on healthy photos and checks all six sets of saved counts. The second replays previous stages from counts and checks the marked areas against the source masks.

```bash
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
python -m normal_parts.site_pit_check "${roots[@]}"
python -m normal_parts.site_pit_results "${roots[@]}"
python -m unittest tests.test_site_pit
```

For live inference call `SpotReview.learn(train, val, seed)` in [site_pit.py](normal_parts/site_pit.py). If discovery succeeds, call `refine(image, prior)` after the [tray review](SITE_POSE.md).
