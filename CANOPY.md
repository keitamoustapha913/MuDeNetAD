# Can the same network scan every surface?

The [five-candidate audit](SIEVE.md) showed that a model restricted to one learned surface could not reach any of the 21 remaining physical misses outside breakfast boxes. This experiment separates two questions. Does looking across the full photograph expose more damaged areas? Does telling a network what normally appears at each position help it decide which areas matter?

## Matched experiment

Sample every fourth good training photo and extract measurements on a four-pixel grid across the whole image. Each position has the same 30 color, texture and edge measurements from [three separate bands](ANNULUS.md). Draw 1,024 random locations per image. All locations are eligible, including borders.

Both networks see the same training samples. The plain network learns whether the two inner bands agree with the outer one. The spatial network also receives 20 values describing the mean and standard deviation of the innermost features at that position across normal photographs. To prevent a patch from influencing its own reference, subtract its contribution from both running sums during training. At inference use all sampled training photos as the reference. No product names or supplied coordinates enter the model.

Each network practices distinguishing original samples from samples with the inner two bands shuffled together. This gives it a way to learn expected relationships without annotated defects. Use 1,500 batches at each of two initializations, 42 and 7. These are individual networks. The older restricted search used pairs of networks and 512 locations per training photo, so the matched comparison here is between the two whole-image models.

Keep up to five connected positive regions with the highest summed response. Use the same projection and four-pixel expansion as in the restricted search. First measure how well an ideal selector could do on the missed defects using annotations only after generating all candidates. Then evaluate actual decisions calibrated on good validation photos. A new prediction may only fill an empty mask.

## Reproduce

Run from the repository root in the vision environment. The first two commands use the saved results. The remaining commands refit the networks and replace the saved comparison.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m normal_parts.canopy_results
python -m unittest tests.test_canopy
roots=("$HOME/Downloads/juice_bottle" .artifacts/cross/{breakfast_box,screw_bag} .artifacts/five/{pushpins,splicing_connectors})
folder=$(mktemp -d)
python -m normal_parts.canopy_check "$folder" "${roots[@]}"
python -m normal_parts.canopy_results "$folder"
```

## Results on previously missed structural defects

Each pair shows A and B. These are counts of photos where at least one proposal reaches the specified overlap. They are upper bounds for choosing one of the proposed outlines. They include previously misplaced predictions which the alarm cannot replace.

| Up to five regions | Any overlap | At least 25% Dice | At least 50% Dice |
|---|---:|---:|---:|
| Original focused search | 17 / 16 | 7 / 9 | 1 / 2 |
| Whole image, plain | 12 / 13 | 9 / 9 | 5 / 6 |
| Whole image, spatial | 17 / 13 | 10 / 9 | 5 / 7 |
| Three focused and two plain | 19 / 16 | 10 / 7 | 4 / 2 |
| Three focused and two spatial | 21 / 19 | 11 / 10 | 4 / 5 |
| One focused and four spatial | 20 / 17 | 11 / 11 | 6 / 8 |

The spatial search reached six of the 21 misses outside breakfast boxes in both runs. The earlier focused search reached zero. The two searches complement each other. With three focused and two spatial slots, the number of missed photos with a candidate touching the marked region rose by four and three. More slots for spatial proposals gave better results at 50% Dice. No allocation wins on every measure.

The mixed search borrows empty slots from the other source, preserves each source's ranking and allows duplicate regions. Even a budget of five focused slots can therefore differ from the original focused search if fewer than five focused regions exist. The budget counts masks. It still costs two scans. The callable `canopy.candidate_masks` reuses the same image features for both scans.

## Did actual alarms improve?

For each of the five highest-mass components, measure its total positive response, peak, highest three-by-three average, area and total divided by its own peak. Normalize each feature by its maximum over the top five regions of all good validation photos for the product. For the spread rule use the smaller of the normalized total and the normalized total-to-peak ratio. For confirmation use the smaller of the normalized total and the stronger of the normalized peak and local average.

At a margin of 1.4 the spread rule found no new real defects. The spatial model added one false alarm in A. At the normal maximum alone, the spatial peak rule reached a missed connector at 35.6% Dice in A but increased total good-photo alarms from 2 to 21. The spatial local average rule reached a missed bag at 78.1% Dice in B but increased alarms from 2 to 30. Neither recovery repeated in both runs. The current detector remains unchanged.

The improvement concerns candidate quality. The challenge is selecting a real defect over higher-scoring normal edges. Benchmark feedback informed this investigation and the choice of candidate budgets to highlight. The stored replay reports every allocation and the tested alarm rules.

## Repeating the normal fit

Two extractions on the same good bottle photographs differed by up to 0.00000763 in training features. The differences occurred in edge magnitude and coherence statistics and their position references. Retraining twice on either fixed feature bank gave identical weights within the pair, but rebuilding the bank changed the weights.

The optional stable path computes the gradient norm with separate squares, addition and square root. It avoids variation observed with OpenCV's magnitude kernel. Two fresh extractions on the same bottle images gave identical training features, position references and seed-42 spatial network weights on this CPU. The earlier experiment keeps its original calculation for comparison. This result does not establish exact reproducibility across hardware.

Run `python -m normal_parts.canopy_stability "$HOME/Downloads/juice_bottle"` in the vision environment. Add `--original` for the older calculation. Its differences can depend on the execution environment and may not appear in every pair.
