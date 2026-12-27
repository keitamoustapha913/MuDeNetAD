# A covered patch or a missing component?

A missing component can expose a smooth surface. Highlighting only the
smoothest part of that surface can erase much of a correct warning. The
[texture experiment](QUIET_PATCH.md) showed this on real photographs.

## How we tested the distinction

For each random location on a normal photo we created three observations in
the brightness and contrast maps. We kept the original, simulated a broad
removal using a low-contrast sample from the same photo, and simulated a
darker local cover. These are approximate simulations. A disk need not match
the shape of any real component.

The classifier sees statistics inside an outline and in a surrounding band of
similar width to the radius of that outline. It sees measured values, learned
normal values and standardized differences. Training uses normal training
photos only. Validation uses separate normal photos with the same simulations.
Real candidates come from the earlier texture network's weighted area check.

A shared neural classifier recognized 912 and 914 of 915 simulated validation
covers. However, it rejected the covered food in breakfast box 004 in both
runs. With a cutoff above all unchanged and erased validation examples, it
changed zero real warnings in A and six in B. Combined Dice in B fell to
89.77%. Excluding each evaluated product from classifier training led to zero
changes in both runs. The upstream texture networks and calibration still use
normal images of that product.

## Which correction entered the audit?

We compared each candidate with its five closest synthetic covers and its
five closest unchanged or erased examples across the five products. Features
are scaled by training standard deviation. We require both of these checks.

* The ratio of mean negative distance to mean cover distance exceeds one
  and every negative validation ratio for the product.
* Mean cover distance stays within the maximum for simulated validation covers.

Both seeds must pass both checks before a smaller outline can replace a
warning. Each seed then uses its own outline. The choice to require agreement
and check distances followed benchmark review. This makes the result
exploratory. The runs share this decision, so their agreement cannot establish
independent reproducibility. The final selector uses nearest neighbors.
The neural classifier remains an experimental comparison.

Only breakfast box 024 changed. Its marked area covers 28,275 pixels.

| Outline | Correct pixels | Extra pixels | Image Dice |
|---|---:|---:|---:|
| Original in both runs | 24,448 | 57,424 | 44.39% |
| A | 13,129 | 4,563 | 57.12% |
| B | 23,388 | 4,992 | 82.56% |

The gain comes from reducing excess area. Run A loses 11,319 correct pixels.
The change leaves every other prediction intact, including all logical
anomalies. With three neighbors the correction disappears. Seven and nine
neighbors select the same photo as five. The experiment provides limited
evidence for transfer because one photo drives the entire gain.

| Across five products | A before | A after | B before | B after |
|---|---:|---:|---:|---:|
| Pooled structural Dice | 86.25% | 86.93% | 86.62% | 87.55% |
| Mean structural Dice | 69.41% | 69.44% | 68.83% | 68.92% |
| Pooled combined Dice | 91.65% | 91.72% | 91.61% | 91.70% |

## Reproduce

Run `python -m normal_parts.occlusion_results` to replay the saved decisions
and `python -m normal_parts.five_product_audit` for the full metrics. To
retrain, pass all five product roots as shell arguments. The last command
replaces the compressed score archive.

```bash
work=$(mktemp -d)
for root in "$@"; do
    python -m normal_parts.occlusion_pair "$root" "$work"
done
python -m normal_parts.occlusion_results "$work"
```

The feature generator checks each new texture proposal against the saved
area and statistics. The replay uses saved intersections to score selected
outlines. It cannot reconstruct pixel masks from those counts.
