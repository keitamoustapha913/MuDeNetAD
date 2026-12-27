# What can one network learn across all five products?

The existing [composition inspector](SHARED_COMPOSITION.md) selects different models from normal photos. We tested a different question. Can one set of neural weights learn where patches belong and which patches belong together across all five collections? Each model in this experiment stands alone. No earlier warnings enter its predictions.

## The training exercise

The model sees a patch and tries to tell which of three things happened.

1. The patch belongs to this photograph at this position.
2. We moved it from another position in the same photograph.
3. We took it from the same position in a different normal photograph from this collection.

We resize to 128 by 128 and measure color, variation and texture on a grid of 32 by 32 patches. A small encoder learns a 16-dimensional representation per patch. The classifier receives its position and normal statistics at this location. The context version also receives a learned summary of the rest of the photo. We hide the entire 8 by 8 block containing the query from the context encoder. This prevents the encoder from simply reading the answer. The local control keeps the same architecture and zeros this input.

Each training step draws one collection uniformly. The five collections contribute 1,778 normal training photos altogether. We train one network per experimental condition and seed. All products use that network unchanged. Each collection supplies its own normal means, standard deviations and calibration thresholds. The network receives no product names, hand-drawn regions or defect examples. Training still needs photos grouped by collection. The patch grid has no explicit notion of an individual object.

## Does the network use the rest of the photograph?

On 305 normal validation photos we shifted the context by one photo within each collection and held the query patches fixed. We measured the mean change in the logit for a foreign patch relative to the original class. Positive values mean mismatched context raised suspicion on average. The local control gave exactly zero throughout.

| Collection | Seed 42 | Seed 7 | Photos with a positive change, 42 / 7 |
|---|---:|---:|---:|
| Juice bottle | 0.13847 | 0.11718 | 45 / 47 of 54 |
| Breakfast box | 0.02642 | 0.02032 | 34 / 33 of 62 |
| Screw bag | 0.04183 | 0.05585 | 41 / 39 of 60 |
| Pushpins | 0.00767 | 0.00763 | 37 / 34 of 69 |
| Splicing connectors | 0.04636 | 0.03307 | 29 / 43 of 60 |

The largest response was on bottles. Changes in lighting or other global properties could also explain some of the effect. This check alone cannot establish that the model understands component identities or counts.

## Localization on the real benchmark

We compare the two alternative class logits with the original class. We average each score over a 3 by 3 neighborhood and use the largest response on normal validation images as the warning threshold. Once the image clears the threshold, we outline positive regions above half the threshold. We take the union of location and relation warnings. All scores below include the 575 clean photographs. The evaluator checks the keys and target areas of all 1,568 photographs against the earlier archive.

| Network | Seed | Logical Dice | Structural Dice | Combined Dice | Logical misses | Good photos flagged |
|---|---:|---:|---:|---:|---:|---:|
| Local | 42 | 20.371% | 4.306% | 18.591% | 422 | 37 |
| Context | 42 | 10.007% | 5.217% | 9.570% | 425 | 40 |
| Local | 7 | 11.929% | 3.888% | 11.046% | 453 | 27 |
| Context | 7 | 6.381% | 5.919% | 6.356% | 485 | 19 |

The model learned a measurable response to mismatches. Giving the model more context reduced pooled logical Dice at both starts. In particular, even the better context run localized less than 1% pooled logical Dice on screw bags. The same-location substitution objective admits visually valid replacements, and coarse spatial averages discard information about individual moving objects.

## Do broad regions lose to isolated peaks?

We refit both models with each seed and required exact reproduction of all original counts, thresholds and shuffle effects. We then summed positive responses over each connected region. A region must exceed the strongest normal validation region for that channel. A second version first subtracts the mean score for each location and divides by its typical variation, with a floor at the median standard deviation or 0.0001, whichever is larger. It accumulates excess above two standard deviations. The same normal validation set estimates variation and thresholds. Reusing these photos can underestimate the frequency of false alarms.

| Network | Scoring | Logical Dice 42 / 7 | Structural Dice 42 / 7 | Combined Dice 42 / 7 | False alarms 42 / 7 |
|---|---|---:|---:|---:|---:|
| Local | Connected | 31.60 / 28.33 | 3.59 / 1.47 | 26.65 / 20.76 | 48 / 51 |
| Context | Connected | 29.51 / 27.00 | 3.98 / 6.88 | 26.93 / 24.28 | 37 / 43 |
| Local | Standardized | 31.82 / 30.15 | 10.53 / 11.68 | 28.39 / 27.27 | 106 / 84 |
| Context | Standardized | 26.46 / 30.54 | 13.56 / 12.71 | 25.38 / 28.14 | 56 / 69 |

Connected scoring recovered a substantial amount of logical overlap for the shared network at both seeds. The local control still had higher logical Dice with raw connected scoring. Standardization helped structural Dice at the cost of more false alarms. Both changes leave large gaps to the hybrid inspector. The shared model remains experimental.

The context network with raw connected scoring missed 130 and 131 of 137 logical screw-bag cases. Scoring alone cannot resolve the loss of information from pooling. A stronger test would isolate individual moving components and learn how their identities and counts co-vary, then compare against these spatial controls.

## Reproduction

Run in the project environment. Collection order affects training batches. These commands regenerate the archives in place. The two results commands alone read the committed archives.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
roots=(.artifacts/cross/breakfast_box .artifacts/five/splicing_connectors .artifacts/five/pushpins .artifacts/cross/screw_bag ~/Downloads/juice_bottle)
for seed in 42 7
do
  python -m normal_parts.masked_mosaic_check "normal_parts_masked_mosaic_$seed.xz" "$seed" "${roots[@]}"
  python -m normal_parts.mosaic_mass_check "normal_parts_mosaic_mass_$seed.xz" "$seed" "${roots[@]}"
done
python -m normal_parts.masked_mosaic_results
python -m normal_parts.mosaic_mass_results
python -m unittest tests.test_masked_mosaic tests.test_mosaic_mass
```
