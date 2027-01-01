# Finding a narrow extension when either end could be damaged

The [color study](SHARED_BLEED.md) left ten damaged pushpin photos with no overlap. On photo 003 the earlier model looked at the wrong end of a component. On 016 and 025 the remaining metal shared the crop with a bright compartment edge. On bent examples the network could see part of the damage, but its confidence sometimes fell below the alarm threshold.

## Learn the appearance of an intact line

For each strongly matched component we return to the original photograph and sample both ends at native resolution. The [earlier extension model](SHARED_ENDS.md) determines the usual end across healthy components. On training images we compare a central strip there with strips on either side. A linear discriminant learns how to combine the three color channels to distinguish them. Its mean response is one on the center strip and zero on the side strips.

For each end we measure the fraction of a straight path with response above 0.3. We try small offsets and slopes and keep the best path. The stronger end supplies the score for the component. We require that even this better end scores below 90% of the weakest healthy example across training and validation. The measured cutoff was 0.838. We examine the weakest component in the photo.

## Recover the outline

For a cut we follow connected material outward and mark the remaining expected length. For a bend we combine the observed path with the straight path and retain pixels supported by the neural decoder trained with simulated damage. The decoder and shape controls use the same candidate and eligibility checks. Predictions covering at least half a typical body stay unchanged. For predictions covering at least a tenth of a body, the earlier prediction must already match the neural decoder before refinement.

Color weights, body dimensions and normal support come from healthy photos. The path search, response threshold, width and merge rules remain engineered. Development used benchmark errors, so these results are retrospective.

## Results

Both runs recovered overlap on photos 003, 016, 025, 068, 069 and 071. Four damage photos still have no overlap (005, 011, 024 and 067). On 026 the new outline added six errors in each run. On 006 it removed three errors in the first run and added four in the second. All healthy and logical predictions stayed unchanged.

Each pair lists seeds 42 and 7. Both single-method controls recovered all six photos too. The full method gave the highest pooled structural Dice. Shape alone gave the highest mean per photo.

| Method | Structural Dice | Mean Dice per damaged photo | Combined Dice |
|---|---:|---:|---:|
| Previous | 82.356 / 82.593% | 69.983 / 70.151% | 86.669 / 86.766% |
| Neural decoder | 82.537 / 82.671% | 74.226 / 74.313% | 86.670 / 86.766% |
| Shape | 83.142 / 83.329% | 75.702 / 75.797% | 86.679 / 86.776% |
| Both | 83.279 / 83.485% | 75.444 / 75.617% | 86.682 / 86.779% |

## Reproduction

The report refits the layout on each collection. Only pushpins qualified. For pushpins the report refits the earlier detector stages and verifies the previous pooled scores and counts before evaluating the new masks. The other four products reuse archived results. Run in the project Python environment from the repository root.


```sh
for seed in 42 7; do
  OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m normal_parts.shared_ridge_report verify "$seed" \
    ~/Downloads/juice_bottle .artifacts/cross/breakfast_box .artifacts/cross/screw_bag \
    .artifacts/five/pushpins .artifacts/five/splicing_connectors
done
```

[Seed 42 report](shared_ridge_42.txt) · [Seed 7 report](shared_ridge_7.txt)
