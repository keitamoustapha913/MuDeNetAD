# Distinguishing an absent part from a damaged one

The [dense length experiment](EXTENT_DENSE.md) reduced complete misses but still scored about 67% pooled logical Dice. On twelve logical photos, each with more than 137,000 marked pixels, the older three-way vote overlapped at most 1,500 pixels per photo. Reviewing the benchmark showed that when a long part is missing, a small length correction cannot cover its possible locations.

## Two measurements from normal bags

The detector checks the second strongest predicted part center. A score below every normal validation example is evidence that a part may be absent. Damage can also weaken a center. Used alone, this rule triggered broad warnings on nine and six physically damaged bags in the two runs.

We trained another AreaNet on the same 166 automatically selected normal bags. For each elongated outline, we used a strip along its center line as an approximate training mask. Its half-width is one tenth of the typical shorter length. The sum of the predicted pixel probabilities estimates the total amount of elongated material. Requiring both measurements to fall below their respective normal validation minima reduced the broad warnings on physical defects to zero and two. The joint rule triggered on ten logical photos per run and no healthy photos.

For missing components we compared two area estimates from the earlier round-part study. The original convex hull encloses the usual compact part positions. The rectangle covers their observed horizontal and vertical ranges with a radius of padding. Both estimates use only normal training photos. The rectangle contains 127,145 pixels. Its size makes a false alarm costly. We tested the same rectangle for both round and elongated inventory deficits.

## Results across all 341 bag photos

Each cell gives seeds 42 and 7. Dice is in percent. All variants retain the learned reliability check. The last three rows use the same rectangle for both inventories.

| Missing-part check | Logical pooled | Mean logical | Logical misses | Healthy alarms | Structural pooled | Combined pooled |
|---|---:|---:|---:|---:|---:|---:|
| Previous reliability model | 67.94 / 67.25 | 57.41 / 57.56 | 10 / 8 | 7 / 11 | 2.81 / 2.52 | 62.19 / 61.59 |
| Joint check with earlier round hull | 79.09 / 78.37 | 63.60 / 63.73 | 7 / 6 | 7 / 11 | 2.81 / 2.36 | 72.97 / 71.09 |
| Rectangle for round parts alone | 71.03 / 70.28 | 58.31 / 58.46 | 10 / 8 | 7 / 11 | 2.73 / 2.45 | 64.81 / 64.17 |
| Weak center | 81.98 / 81.18 | 64.87 / 65.45 | 6 / 6 | 7 / 12 | 2.63 / 2.19 | 70.40 / 71.41 |
| Low material | 75.36 / 75.41 | 60.54 / 61.75 | 7 / 5 | 7 / 11 | 2.73 / 2.31 | 69.77 / 68.69 |
| Both measurements | 81.61 / 80.82 | 64.50 / 64.64 | 7 / 6 | 7 / 11 | 2.73 / 2.31 | 75.05 / 73.12 |

The second network improved combined localization over the center-only rule at a small cost to pooled logical Dice. The joint check passes the pooled logical target on bags. The results are sensitive to mask size and include decisions made after benchmark review. There is no dedicated physical damage detector here. The combined and structural targets remain unmet. This separate experiment only runs where the earlier five-product scan found a pair of recurring lengths. It still assumes a pair, uses rules for interpreting neural outputs and relies on saved results from earlier stages. The main detector remains unchanged.

## Reproduction

Repeating training at both seeds reproduced the complete material archive exactly, including all validation scores, test scores and per-image overlap counts.

Use the saved dense and round-part archives and the five dataset directories.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m normal_parts.extent_mass_check "$JUICE" "$BOX" "$BAG" "$PINS" "$CONNECTORS"
python -m normal_parts.extent_mass_results
python -m unittest tests.test_extent_mass
```

The check regenerates normal_parts_extent_mass.xz. The replay fits the reliability network on normal measurements and uses the saved mask areas and overlaps for evaluation. It also reports a sensitivity check that substitutes 80% of the median material score for the minimum.
