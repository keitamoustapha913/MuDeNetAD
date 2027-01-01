# Is a second elongated part present?

The [length detector](SHARED_LENGTHS.md) recognized substitutions when it could measure two separate outlines. A single visible outline was ambiguous. Two touching parts can merge, and a reflection or a broken surface can split one part into fragments.

## Training a texture detector

The earlier experiment found healthy bags with a clear example of each of two lengths. We used the aligned spans of those parts as approximate pixel labels. Only healthy training photos contributed to the network weights. No one traced the parts by hand.

A small neural network receives 12 measurements at each sampled location. These describe local contrast at four scales and whether edges tend to point in a common direction. It learns to assign a probability to elongated material. This allows different portions of the same item to contribute even when they do not form one connected outline.

## Checking for a second part

1. Ignore the neighborhoods of compact parts already explained by the inventory detector. Their edges sometimes look like elongated material.
2. Square the remaining probabilities to give confident predictions more influence.
3. Search 18 orientations for the rectangle that explains the most evidence. Its dimensions come from the longer observed length and the normal width, with a small sampling margin.
4. Subtract the best rectangle's evidence from the total. Very little left over suggests that a second part is absent.
5. On an alarm, add the earlier enclosure mask. All previous predictions remain in place.

We calibrate against the smallest remainder in the healthy training and validation photos. The safety margin is a manual choice. We examined test failures while comparing thresholds, so these results are retrospective. The search assumes a pair of components and a regular sampling grid. It abstains if the earlier discovery steps fail or the grid cannot be mapped to the input at a common integer scale.

## Controls

* Total compares the total predicted material with its healthy minimum without fitting a rectangle.
* Unmasked fits one rectangle without removing compact parts and uses one third of its own healthy minimum.
* Minimum, half and third remove compact parts and vary the alarm threshold as a fraction of the healthy minimum.

## Results on screw bags

Pairs give seeds 42 and 7. A hit means at least one defective pixel was covered.

| Check | Logical hits / 137 | Mean logical Dice per photo | Pooled logical Dice | Structural Dice | Combined Dice |
|---|---:|---:|---:|---:|---:|
| Previous | 77 / 78 | 46.579 / 46.972% | 79.638 / 78.457% | 9.674 / 10.328% | 74.773 / 74.829% |
| Total | 97 / 102 | 52.294 / 51.042% | 78.560 / 72.399% | 8.850 / 9.157% | 74.346 / 69.597% |
| Unmasked | 78 / 80 | 47.266 / 48.352% | 80.810 / 80.901% | 9.674 / 10.328% | 75.918 / 77.227% |
| Minimum | 96 / 95 | 53.044 / 53.871% | 81.047 / 83.178% | 7.677 / 10.328% | 76.469 / 80.009% |
| Half | 89 / 90 | 54.191 / 54.584% | 90.521 / 89.600% | 9.674 / 10.328% | 85.558 / 85.887% |
| Third | 88 / 89 | 54.149 / 54.543% | 91.411 / 90.490% | 9.674 / 10.328% | 86.345 / 86.698% |

The one-third threshold gave the strongest pooled logical and combined scores, our primary criteria. The half threshold gave one more hit per run and slightly better mean logical Dice. The broader alarms can cover a small defect by accident while marking most of the bag. For example, the half threshold also covered a case with two short pieces. The one-third check withheld that enclosure alarm.

Both runs exceeded the pooled logical and combined targets. They still missed 49 and 48 logical photos, respectively. Structural hits stayed at 24 and 23 of 82, far below the performance needed for reliable inspection. All methods flagged one of 122 healthy photos. The other four products did not qualify and carried forward their earlier scores after refitting eligibility.

This normal-only adaptation study remains separate from the older hybrid inspector. Its fitted texture network relies on automatically generated geometric labels. The evidence supports a useful learned texture signal in this setting. It does not establish a general solution for arbitrary component counts or products.

## Reproduction

Run from the repository root. Replace verify with write to generate the archives.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for seed in 42 7; do
  python -B -m normal_parts.shared_secondspan_report verify "$seed" /data/juice_bottle /data/breakfast_box /data/screw_bag /data/pushpins /data/splicing_connectors
done
python -B -m unittest tests.test_shared_secondspan
```

The floors row gives healthy minima for total evidence, the unmasked remainder and the remainder after compact exclusion. Performance rows give seed, product, method, compact inventory size, logical Dice and hits, structural Dice and hits, combined Dice and healthy alarms. Recomputed rows append mean logical and structural Dice per defective photo. Prior scores and counts must match the length archive.
