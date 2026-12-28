# Which healthy photos are useful comparisons?

Consider a label that is normal on one bottle and wrong on another. Finding a healthy bottle with the same label can be misleading. First look for bottles with similar contents, then check whether the label matches those bottles.

We use this idea at every cell in the [shared grid experiment](SITE_AGREEMENT.md), without identifying bottles, labels or liquid. We keep the original visual distance scale. We tested the same procedure on all five products.

1. **Unrestricted** uses the average distance to the four best patch matches in the entire healthy reference collection.
2. **Nearby** first selects 16 photos that best match the surrounding five by five window, excluding the tested cell. It averages the four best patch matches within those references.
3. **Distant** selects the 16 photos by everything outside that window. This avoids letting an adjacent part of a large defect choose the references.
4. **Combined** ranks cells separately by visual distance and the mixed neural score, then averages the ranks. We tested both unrestricted and distant comparisons with the same neural network. This tests whether the scores complement one another without assuming compatible units.

The network is trained on the other four products in each rotation. The three distance methods need only the local healthy reference collection and no neural training. We repeat the evaluation after shifting the selected reference indices by half the bank. This disrupts the link between the patch and its surroundings while preserving the number of references.

## Reproduction

Use the same five roots in the same order as [the camera experiment](SITE_FIXTURE.md).

```bash
python -m normal_parts.site_rerank_check "${roots[@]}"
python -m unittest tests.test_site_rerank
```

The two rows per collection use matching and shifted reference indices. Columns give unrestricted, nearby, distant, neural alone, unrestricted plus neural, and distant plus neural. Each neural option uses seeds 42 and 7. We select the top 26 of 256 cells and measure the percentage of marked pixels found, averaging over individual logical photos. This fixed-area recall is a diagnostic. It does not measure precision, healthy alarms or the Dice of the full detector.

## Results

| Product | Unrestricted | Nearby | Distant | Unrestricted plus neural | Distant plus neural |
|---|---:|---:|---:|---:|---:|
| Juice bottle | 63.02 | 64.54 | 65.76 | 62.07 / 61.91 | 61.83 / 61.72 |
| Breakfast box | 30.08 | 30.19 | 33.88 | 28.03 / 28.77 | 29.01 / 29.77 |
| Screw bag | 18.63 | 19.47 | 17.24 | 24.48 / 25.09 | 22.22 / 22.64 |
| Pushpins | 26.47 | 31.77 | 30.58 | 30.35 / 29.05 | 31.64 / 30.97 |
| Splicing connectors | 33.53 | 28.29 | 33.59 | 27.14 / 25.25 | 25.84 / 23.11 |
| All 561 photos | 35.70 | 36.16 | 37.29 | 35.99 / 35.63 | 35.47 / 35.03 |

Choosing references by distant appearance improved average recall by 1.59 percentage points over unrestricted matching. Shifting the reference indices reduced it to 32.55%. The gain was strongest on trays and boxes. It was tiny on connectors and reversed on bags, where the layout of other components changes freely.

The neural score helped most on bags. Averaging it with unrestricted ranks improved recall by 5.85 and 6.46 points over unrestricted distance alone. On trays the neural score alone reached 34.68% and 33.77%, better than either combination. The simple distant comparison won overall.

These comparisons used the same benchmark that suggested the changes. Different products favor different context, and selecting a method from the outcomes on each test collection would overstate performance. A useful next test is to learn how much context matters from healthy examples alone. The main detector is unchanged.
